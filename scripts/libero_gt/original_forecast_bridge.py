"""Two-pass extension for causal FastWAM using motion in its own generated forecast."""

from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


def evidence_from_video(video, target_mask, hand_mask):
    """Map motion originating at observed object/hand pixels to observed external-camera keys."""
    import cv2

    frames = np.asarray(video)
    obj = np.asarray(target_mask, dtype=bool)
    hand = np.asarray(hand_mask, dtype=bool)
    if frames.shape != (9, 224, 448, 3) or obj.shape != (224, 224) or hand.shape != obj.shape:
        raise ValueError("Expected native camera-pair forecast and current 224x224 masks.")
    ref = cv2.cvtColor(frames[0, :, :224], cv2.COLOR_RGB2GRAY)
    # Flow starts on the observed frame (slot zero VAE reconstruction), so each vector
    # directly indexes a source-frame key. Pool signed displacement before clipping.
    yy, xx = np.mgrid[:224, :224].astype(np.float32)
    evidence, consistency = [], []
    for index in (2, 4, 6, 8):
        nxt = cv2.cvtColor(frames[index, :, :224], cv2.COLOR_RGB2GRAY)
        def flow(a, b):
            return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 19, 3, 5, 1.1, 0)
        forward, backward = flow(ref, nxt), flow(nxt, ref)
        x2, y2 = xx + forward[..., 0], yy + forward[..., 1]
        back = cv2.remap(backward, x2, y2, cv2.INTER_LINEAR)
        valid = ((x2 >= 0) & (x2 < 223) & (y2 >= 0) & (y2 < 223)
                 & (np.linalg.norm(forward + back, axis=2) < 1.5))
        evidence.append(np.where(valid, np.linalg.norm(forward, axis=2), 0.))
        consistency.append(float(np.mean(valid[obj])) if obj.any() else 0.)
    px = np.mean(evidence, axis=0)
    # Real object membership identifies the task region. Every nonzero coefficient
    # still depends on motion measured in the generated video (0 px maps to 0 bias).
    target_motion = np.clip(px / 8., 0, 1.) * obj
    hand_motion = np.clip(px / 8., 0, 1.) * hand
    field = np.zeros((7, 14), dtype=np.float32)
    pooled = []
    for motion, roi in ((target_motion, obj), (hand_motion, hand)):
        mean = motion.reshape(7, 32, 7, 32).mean(axis=(1, 3))
        area = roi.reshape(7, 32, 7, 32).mean(axis=(1, 3))
        pooled.append(mean / np.maximum(area, 0.10))
    field[:, :7] = 2.5 * np.maximum(pooled[0], 0.5 * pooled[1])
    return field, dict(flow_target_valid_fraction=consistency, target_pixels=int(obj.sum()),
                       gripper_pixels=int(hand.sum()), target_motion_mean_px=float(px[obj].mean()) if obj.any() else 0.,
                       field_max=float(field.max()), signed_logit_grid=field.tolist())


def apply_bridge(model, params, video, spec):
    raw = np.stack([np.asarray(f) for f in video])
    field, metrics = evidence_from_video(raw, spec["target_mask"], spec["hand_mask"])
    if spec.get("zero", False):
        field = np.zeros_like(field)
    source = model._denoise_action_with_video_cache
    observations = []
    def condition(**kwargs):
        native = kwargs["action_attention_mask"]
        if tuple(native.shape) != (32, 130) or native.dtype != torch.bool:
            raise ValueError("Bridge requires exactly 98 observed-image keys plus 32 native action keys.")
        observations.append(int(native[:, :98].sum().item()))
        if np.any(field):
            bias = torch.as_tensor(field, device=native.device, dtype=kwargs["latents_action"].dtype)
            bias = F.pad(bias.flatten().expand(32, -1), (0, 32)).masked_fill(~native, -torch.inf)
            kwargs["action_attention_mask"] = bias
        return source(**kwargs)
    with patch.object(model, "_denoise_action_with_video_cache", condition):
        result = model.infer_action(**params)
    metrics.update(observed_key_count=98, untouched_action_keys=32, actor_calls=len(observations),
                   zero_control=bool(spec.get("zero", False)), applied_field_max=float(np.max(field)))
    return result["action"], metrics
