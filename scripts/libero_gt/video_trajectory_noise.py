"""FreeTraj-inspired foreground initial noise transport for two future FastWAM video latents."""

import numpy as np
import torch
import torch.nn.functional as F


def current_gripper_mask(env):
    """Visible gripper geometry, excluding the arm and object; returned in model image coordinates."""
    import mujoco
    from lp_common import RENDER_RES, raw_to_model_labels
    sim = env.env.sim
    seg = sim.render(camera_name="agentview", width=RENDER_RES, height=RENDER_RES, segmentation=True)
    ids = [i for i in range(sim.model.ngeom)
           if (sim.model.body_id2name(sim.model.geom_bodyid[i]) or "").startswith("gripper0_")]
    visible = (seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 1], ids)
    return raw_to_model_labels(visible.astype(np.uint8)).astype(bool)


def make_trajectory_spec(target_mask, hand_mask, target_uv, destination_uv, acquired):
    obj, hand = (np.asarray(m, dtype=bool) for m in (target_mask, hand_mask))
    if obj.shape != (224, 224) or hand.shape != obj.shape:
        raise ValueError("Expected current 224x224 model-aligned external-camera masks.")
    roi = obj | hand if acquired else hand
    y, x = np.where(roi)
    source = np.array([float(x.mean()), float(y.mean())]) if len(x) else np.zeros(2)
    look = np.asarray(destination_uv if acquired else target_uv, dtype=float)
    origin = np.asarray(target_uv, dtype=float) if acquired else source
    valid = look.shape == (2,) and origin.shape == (2,) and np.isfinite(look).all() and np.isfinite(origin).all()
    if not valid:
        roi = np.zeros_like(roi)
    desired = look - origin if valid else np.zeros(2)
    # Waypoints are a desired small step from the CURRENT view and task, never future observations.
    desired *= min(1., 32. / max(np.linalg.norm(desired), 1.e-8))
    return dict(profile="trajectory_noise", source_mask=roi,
                requested_offsets_px=[(0.45 * desired).tolist(), desired.tolist()],
                moving_part="held_object_and_gripper" if acquired else "approaching_gripper",
                current_anchor_uv=source.tolist())


def transport_noise(latents, spec):
    if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[2] != 3:
        raise ValueError("FreeTraj transfer expects one observed and two independent future noise slots.")
    x = latents[:, :, 1:, :, :latents.shape[-1] // 2].float()
    _, _, T, h, w = x.shape
    mask = torch.as_tensor(spec["source_mask"], device=x.device, dtype=torch.float32)
    mask = F.adaptive_max_pool2d(mask[None, None], (h, w))[0, 0].bool()
    # Reuse the first FUTURE frame's existing Gaussian pattern, not the encoded observation.
    reference = x[:, :, 0]
    shuffled = x.clone()
    keep = torch.zeros((T, h, w), device=x.device, dtype=torch.bool)
    offsets = []
    for j, delta in enumerate(spec["requested_offsets_px"]):
        dx, dy = np.rint(np.asarray(delta) * [w / 224., h / 224.]).astype(int)
        dx, dy = int(dx), int(dy)
        offsets.append([dx, dy])
        yy, xx = torch.where(mask)
        to_y, to_x = yy + dy, xx + dx
        valid = (to_y >= 0) & (to_y < h) & (to_x >= 0) & (to_x < w)
        yy, xx, to_y, to_x = (a[valid] for a in (yy, xx, to_y, to_x))
        shuffled[:, :, j, to_y, to_x] = reference[:, :, yy, xx]
        keep[j, to_y, to_x] = True
    # Eq.7+8: use translated shared low-frequency noise and original independent
    # high frequencies. Clip the filtered difference to the foreground in this two-view I2V adaptation.
    t, y, xx = [torch.fft.fftfreq(n, device=x.device) / .5 for n in (T, h, w)]
    lp = (t[:, None, None] ** 2 + (y[None, :, None] / .58) ** 2 + (xx[None, None, :] / .58) ** 2 <= 1)
    low_delta = torch.fft.ifftn(torch.fft.fftn(shuffled - x, dim=(2, 3, 4)) * lp, dim=(2, 3, 4)).real
    new = latents.clone()
    edited = torch.where(keep[None, None], x + low_delta, x)
    new[:, :, 1:, :, :w] = edited.to(latents.dtype)
    return new, dict(moving_part=spec["moving_part"], requested_offsets_px=spec["requested_offsets_px"],
                     applied_offsets_latent_cells=offsets, selected_cells_per_future=keep.sum((1, 2)).tolist(),
                     changed_rms=float((new.float()-latents.float()).square().mean().sqrt()),
                     extra_video_nfe=0, temporal_bins=2, source="first future Gaussian",
                     first_slot_identical=torch.equal(new[:, :, 0], latents[:, :, 0]),
                     wrist_identical=torch.equal(new[..., w:], latents[..., w:]))
