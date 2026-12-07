"""Closed-loop rollouts, model side (fastwam env): one Optional-IDM FastWAM model shared by several sim clients.

Request  (dict): rgb (224, 448, 3) uint8 [agentview | wrist, already rotated + resized], state (8,) float32,
                 text (instruction), mode "idm" | "first_frame", want_video bool,
                 optional seed (default --seed), cfg (text CFG scale s on the video stage: v = v_neg + s (v_text - v_neg), default 1 =
                 release behaviour) and neg_text (instruction of the negative branch, default empty)
Reply    (dict): action (32, 7) executable LIBERO actions (same post-processing as eval_libero_single.py),
                 video (9, 224, 448, 3) uint8 when mode == "idm" and want_video
Official config sim_libero + task=libero_optional_idm_2cam224_1e-4, 10 steps, seed 42 for every call (as the
official eval does), text_cfg_scale 1.0. torch.compile is not used (same computation, slower).
"""
import argparse
from functools import lru_cache
import os
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party" / "FastWAM"
sys.path.insert(0, str(FW / "src"))
sys.path.insert(0, str(FW))
LOCK = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ckpt", default=str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--xattn", default=None, help="video cross-attention weights from rwr_train.py")
    args = ap.parse_args()
    os.chdir(FW)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("max", lambda x: max(x), replace=True)
    OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)], replace=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(FW / "configs")):
        cfg = compose(config_name="sim_libero.yaml", overrides=["task=libero_optional_idm_2cam224_1e-4"])
    dev = "cuda"
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=dev)
    model.load_checkpoint(args.ckpt)
    model = model.to(dev).eval()
    if args.xattn:
        sd = torch.load(args.xattn, map_location="cpu")
        k = 0
        for i, blk in enumerate(model.video_expert.blocks):
            for n, p in blk.cross_attn.named_parameters():
                p.data.copy_(sd[f"{i}.{n}"].to(device=p.device, dtype=p.dtype))
                k += 1
        print("loaded video cross-attention:", args.xattn, k, "tensors", flush=True)
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(args.ckpt[:-3] + "_dataset_stats.json"))
    state_key = processor.shape_meta["state"][0]["key"]
    action_key = processor.shape_meta["action"][0]["key"]
    n_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
    horizon = int(cfg.data.train.num_frames) - 1
    steps = int(cfg.eval_num_inference_steps)

    # ---- N4 attention injection (video stage only) ------------------------------------------------------------
    # req["inject"] = dict(words="cream cheese", uv=[u, v] in the 224-px agentview, amp=a, spatial=b, radius=r)
    #   amp     : + a on the cross-attention logits of ALL video tokens towards the object-word tokens
    #   spatial : + b on the logits of the video tokens within `radius` cells of the object's cell (every frame)
    INJ = {"bias": None, "on": False}
    import torch.nn.functional as Fn

    def make_xattn(mod):
        def fwd(x, ctx, ctx_mask=None):
            if not INJ["on"] or INJ["bias"] is None or x.shape[1] != INJ["bias"].shape[0]:
                return type(mod).forward(mod, x, ctx, ctx_mask=ctx_mask)
            h = mod.num_heads
            q = mod.norm_q(mod.q(x)).unflatten(2, (h, -1)).transpose(1, 2)
            k = mod.norm_k(mod.k(ctx)).unflatten(2, (h, -1)).transpose(1, 2)
            v = mod.v(ctx).unflatten(2, (h, -1)).transpose(1, 2)
            o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=INJ["bias"].to(q.dtype)[None, None])
            return mod.o(o.transpose(1, 2).flatten(2))
        return fwd
    for blk in model.video_expert.blocks:
        blk.cross_attn.forward = make_xattn(blk.cross_attn)

    def word_tokens(prompt, words):
        ids, mask = model.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids[0][: int(mask[0].sum())].tolist()
        w, wm = model.tokenizer(words, return_mask=True, add_special_tokens=True)
        w = w[0][: int(wm[0].sum()) - 1].tolist()                       # drop </s>
        for i in range(len(ids) - len(w) + 1):
            if ids[i:i + len(w)] == w:
                return list(range(i, i + len(w)))
        raise ValueError(f"object words {words!r} not found in the prompt tokens")

    def build_bias(prompt, inj, n_ctx, lat_t, th, tw):
        tok = word_tokens(prompt, inj["words"])
        b = torch.zeros(lat_t, th, tw, n_ctx, device=dev)
        if inj.get("amp"):
            b[..., tok] += float(inj["amp"])
        if inj.get("spatial"):
            cx, cy, r = int(inj["uv"][0] // 32), int(inj["uv"][1] // 32), int(inj.get("radius", 1))
            reg = torch.zeros(th, tw, dtype=torch.bool, device=dev)
            reg[max(cy - r, 0):cy + r + 1, max(cx - r, 0):min(cx + r + 1, 7)] = True     # agentview half = columns 0-6
            for t_ in tok:
                b[:, :, :, t_] += float(inj["spatial"]) * reg
        return b.flatten(0, 2), tok

    # The task text is fixed across replans; proprioception is appended afresh.
    @lru_cache(maxsize=4)
    def cached_text(prompt):
        with torch.no_grad():
            return model.encode_prompt(prompt)

    def executable_action(raw):
        a = raw.unsqueeze(0) if raw.ndim == 2 else raw
        a = processor.normalizer.normalizers["action"][action_key].backward(a.to(dtype=torch.float32, device="cpu")).numpy()[0]
        a[..., -1] = a[..., -1] * 2 - 1
        a[..., -1] = a[..., -1] * -1.0
        continuous = a[..., -1].copy()  # Native + means closing before the official binarization.
        a[..., -1] = np.sign(a[..., -1])
        return a, continuous

    def infer(req):
        x = torch.tensor(req["rgb"]).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        sb = {"state": {state_key: torch.as_tensor(req["state"], dtype=torch.float32).unsqueeze(0)}}
        proprio = processor.normalizer.forward(processor.action_state_transform(sb))["state"][state_key]
        cfg_scale = float(req.get("cfg", 1.0))
        inj = req.get("inject")
        if inj:
            prompt = DEFAULT_PROMPT.format(task=req["text"])
            n_ctx = cached_text(prompt)[0].shape[1] + 1
            shape = ((n_frames - 1) // 4 + 1, x.shape[2] // 32, x.shape[3] // 32)
            if "terms" in inj:
                from local_guidance import make_local_bias
                tok = {term["word"]: word_tokens(prompt, term["word"]) for term in inj["terms"]}
                INJ["bias"] = make_local_bias(inj["terms"], tok, n_ctx, *shape, device=dev)
            else:
                INJ["bias"], tok = build_bias(prompt, inj, n_ctx, *shape)
            if req.get("debug"):
                print("inject", inj, "tokens", tok, "bias", tuple(INJ["bias"].shape), flush=True)
            base_dv = model._denoise_video

            def dv(**k):
                INJ["on"] = True
                try:
                    return base_dv(**k)
                finally:
                    INJ["on"] = False
            model._denoise_video = dv
        with torch.no_grad():
            if cfg_scale != 1.0:
                # text CFG on the VIDEO stage only (the release code ignores text_cfg_scale): the unconditional branch
                # uses the empty instruction in the same prompt template, + the same proprio token
                nctx, nmask = model.encode_prompt(DEFAULT_PROMPT.format(task=req.get("neg_text", "")))
                nctx, nmask = model._append_proprio_to_context(context=nctx, context_mask=nmask,
                                                               proprio=proprio.to(device=model.device, dtype=model.torch_dtype))
                orig = model._denoise_video

                def guided(**k):
                    c, u = orig(**k), orig(**{**k, "context": nctx, "context_mask": nmask})
                    return u + cfg_scale * (c - u)
                model._denoise_video = guided
            try:
                text_input = dict(prompt=DEFAULT_PROMPT.format(task=req["text"]))
                if inj and "terms" in inj:
                    context, mask = cached_text(text_input["prompt"])
                    text_input = dict(prompt=None, context=context, context_mask=mask)
                from action_video_guidance import action_video_mask
                optimization = req.get("attention_optimization")
                if optimization is not None:
                    normalizer = processor.normalizer.normalizers["action"][action_key]
                    optimization = dict(optimization, scale=normalizer.scale, offset=normalizer.offset)
                with action_video_mask(model, req.get("action_video_field"), steps,
                                       req.get("action_video_bank"), optimization) as action_mask_audit:
                    out = model.infer_action(
                        **text_input, input_image=x, action_horizon=horizon,
                        num_video_frames=n_frames, proprio=proprio, negative_prompt="", text_cfg_scale=1.0,
                        num_inference_steps=steps, sigma_shift=None, seed=int(req.get("seed", args.seed)),
                        rand_device="cpu", tiled=False, action_infer_mode=req["mode"],
                    )
            finally:
                if cfg_scale != 1.0 or inj:
                    del model._denoise_video
                INJ["bias"] = None
            rep = {}
            raw_bank = action_mask_audit.pop("raw_action_bank", None)
            if raw_bank is not None:
                rep["action_bank"] = {}
                for name, raw in raw_bank.items():
                    action, margin = executable_action(raw)
                    rep["action_bank"][name] = {"action": action, "continuous_grip": margin}
            if req.get("action_video_audit"):
                import hashlib

                latent_bytes = out["video_latents"].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                rep["video_latents_sha256"] = hashlib.sha256(latent_bytes).hexdigest()
                rep["action_video_audit"] = action_mask_audit
            if req["mode"] == "idm" and req.get("want_video"):
                rep["video"] = np.stack([np.asarray(f) for f in model._decode_latents(out["video_latents"], tiled=False)]).astype(np.uint8)
        rep["action"], margin = executable_action(out["action"])
        if req.get("action_video_audit"):
            rep["continuous_grip"] = margin
        return rep

    def serve(conn):
        try:
            while True:
                req = conn.recv()
                try:
                    with LOCK:
                        if req.get("local_guidance") is None:
                            rep = infer(req)
                        else:
                            from local_guidance import guided_inference
                            rep = guided_inference(req, infer)
                except Exception as exc:
                    if req.get("attention_optimization") is None:
                        raise
                    import traceback
                    traceback.print_exc()
                    rep = {"error": f"Native attention optimization failed: {type(exc).__name__}: {exc}"}
                conn.send(rep)
        except (EOFError, ConnectionResetError):
            pass

    lis = Listener(("127.0.0.1", args.port), authkey=b"imag")
    print("ready", lis.address[1], time.strftime("%H:%M:%S"), flush=True)
    while True:
        threading.Thread(target=serve, args=(lis.accept(),), daemon=True).start()


if __name__ == "__main__":
    main()
