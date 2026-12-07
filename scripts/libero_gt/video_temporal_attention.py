"""Instance-aware, early future-query to observed-key attention in the two-camera Wan video DiT."""

import numpy as np
import torch
import torch.nn.functional as F


def translated_roi(mask, dx, dy):
    y, x = np.nonzero(mask)
    yy, xx = y + int(round(dy)), x + int(round(dx))
    keep = (xx >= 0) & (xx < mask.shape[1]) & (yy >= 0) & (yy < mask.shape[0])
    out = np.zeros_like(mask, dtype=bool)
    out[yy[keep], xx[keep]] = True
    return out


def temporal_attention_field(spec, native, dtype):
    if tuple(native.shape) != (294, 294) or native.dtype != torch.bool:
        raise ValueError("Expected the released three-frame 7x14 video self-attention layout.")
    gain = float(spec["gain"])
    if gain == 0.:
        return native, dict(gain=0., changed_edges=0)
    if gain != 2.:
        raise ValueError("The registered development intervention uses a fixed additive gain of 2.")
    def grid(mask):
        x = torch.as_tensor(mask, dtype=torch.float32, device=native.device)
        if x.shape != (224, 224):
            raise ValueError("Instance masks must be in model-aligned agentview.")
        frac = F.avg_pool2d(x[None, None], 32, 32)[0, 0].div(0.20).clamp_max(1.)
        # The entire visible left image occupies columns 0..6 in the unfolded joint grid.
        return F.pad(frac, (0, 7)).flatten()
    target, hand, wrong = [np.asarray(spec[n], bool) for n in ("target_mask","hand_mask","distractor_mask")]
    obj_keys, hand_keys, wrong_keys = map(grid, (target, hand, wrong))
    # Do not penalize shared coarse cells if source instances overlap in projection.
    wrong_keys = wrong_keys * (1. - torch.maximum(obj_keys, hand_keys))
    bias = torch.zeros_like(native, dtype=torch.float32)
    for index, (dx,dy) in enumerate(spec["requested_offsets_px"], start=1):
        held = spec["acquired"]
        object_queries = grid(translated_roi(target, dx,dy) if held else target)
        hand_queries = grid(translated_roi(hand, dx,dy))
        # Retain both appearances. Reaching gripper queries also receive a smaller
        # positional cue from the intended object while observing their own hand keys.
        positive = (object_queries[:,None] * obj_keys
                    + hand_queries[:,None] * hand_keys
                    + 0.35 * hand_queries[:,None] * obj_keys).clamp_max(1.)
        negative = torch.maximum(object_queries, hand_queries)[:,None] * wrong_keys
        bias[98*index:98*(index+1), :98] = gain * (positive - negative)
    changed = (bias != 0) & native
    if not changed.any():
        return native, dict(gain=gain, changed_edges=0)
    effective = bias.to(dtype).masked_fill(~native, -torch.inf)
    return effective, dict(gain=gain, changed_edges=int(changed.sum()), positive_edges=int(((bias>0)&native).sum()),
                           negative_edges=int(((bias<0)&native).sum()), queries="external future only",
                           keys="external observed frame only", native_forbidden_count=int((~native).sum()))


def make_temporal_spec(target, hand, distractor, target_uv, goal_uv, acquired, gain):
    from video_trajectory_noise import make_trajectory_spec
    geometry = make_trajectory_spec(target, hand, target_uv, goal_uv, acquired)
    return dict(profile="temporal_roi", gain=float(gain), target_mask=target, hand_mask=hand,
                distractor_mask=distractor, acquired=bool(acquired), requested_offsets_px=geometry["requested_offsets_px"])
