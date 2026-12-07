"""WAM-RL weak N4 intervention for the nine-frame, two-view Optional-IDM video stage."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch.nn import functional as F


def weak_bias(uv, positions, context_size, device, spatial=3.0, amp=2.0):
    u, v = uv
    if not (0 <= u < 224 and 0 <= v < 224):
        raise ValueError("Expected agentview pixel coordinates in the 224x224 model input.")
    row, col = int(v // 32), int(u // 32)
    bias = torch.zeros(3, 7, 14, context_size, device=device)
    region = (slice(max(0, row - 1), min(7, row + 2)),
              slice(max(0, col - 1), min(7, col + 2)))
    for index in positions:
        bias[..., index] += amp
        bias[:, region[0], region[1], index] += spatial
    return bias.flatten(0, 2)[None, None]


def run_measured(model, inference, bias, capture):
    """Apply the original mask plus bias to forward AND measure precisely that mask."""
    layers = {block.cross_attn: i for i, block in enumerate(model.video_expert.blocks)}
    counts = [0] * len(layers)

    def apply_bias(module, args, kwargs):
        if not capture.active:
            return
        x, ctx = args[:2]
        if x.shape[1] != bias.shape[-2] or ctx.shape[1] != bias.shape[-1]:
            raise ValueError("Native Q/K sequence geometry differs from the N4 bias.")
        mask = kwargs.get("ctx_mask", args[2] if len(args) > 2 else None)
        adjusted = bias.to(dtype=x.dtype)
        if mask is not None:
            if mask.dtype == torch.bool:
                adjusted = adjusted.masked_fill(~mask, float("-inf"))
            else:
                adjusted = adjusted + mask
        counts[layers[module]] += 1
        if len(args) > 2:
            return (*args[:2], adjusted, *args[3:]), kwargs
        return args, {**kwargs, "ctx_mask": adjusted}

    # Register this hook first: capture.observe and the real forward receive the
    # modified arguments. Bias is active only within model._denoise_video.
    handles = [module.register_forward_pre_hook(apply_bias, with_kwargs=True) for module in layers]
    try:
        output, prob = capture.run(model, **inference)
    finally:
        for handle in handles:
            handle.remove()
    if counts != [inference["num_inference_steps"]] * len(layers):
        raise ValueError(f"Incomplete denoising passes: {counts}")
    return output, prob, counts


def native_reference(model, inference, bias):
    """Independent implementation of imag_server.py's Q/K/V + biased SDPA forward.

    The upstream server discards ctx_mask under injection. For the published
    observation all slots are visible; assert that assumption before comparing.
    """
    active = False
    denoise = model._denoise_video

    def run_denoise(**kwargs):
        nonlocal active
        active = True
        try:
            return denoise(**kwargs)
        finally:
            active = False

    def replace_forward(mod):
        original = mod.forward

        def forward(x, ctx, ctx_mask=None):
            if not active:
                return original(x, ctx, ctx_mask=ctx_mask)
            if ctx_mask is not None and (ctx_mask.dtype != torch.bool or not ctx_mask.all()):
                raise ValueError("Original N4 forward assumes all text/proprio slots are visible.")
            heads = mod.num_heads
            q = mod.norm_q(mod.q(x)).unflatten(2, (heads, -1)).transpose(1, 2)
            k = mod.norm_k(mod.k(ctx)).unflatten(2, (heads, -1)).transpose(1, 2)
            v = mod.v(ctx).unflatten(2, (heads, -1)).transpose(1, 2)
            value = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
            return mod.o(value.transpose(1, 2).flatten(2))
        return forward

    with ExitStack() as stack, torch.inference_mode():
        for block in model.video_expert.blocks:
            mod = block.cross_attn
            stack.enter_context(patch.object(mod, "forward", replace_forward(mod)))
        stack.enter_context(patch.object(model, "_denoise_video", run_denoise))
        return model.infer_action(**inference)
