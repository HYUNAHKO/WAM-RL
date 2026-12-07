"""Training-free Predict-and-Perturb inside FastWAM's video flow, following Jang et al. (2026)."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from unittest.mock import patch

import torch


def tensor_digest(value):
    return sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def plan_for(profile, steps):
    if steps != 10:
        raise ValueError("P&P main comparisons use precisely the released 10 video steps.")
    if profile in ("identity", "dense_ode", "trajectory_noise", "temporal_roi"):
        return {}, 0.
    if profile in ("paper_i2v", "uncertainty", "object_motion"):
        # Map the author's 40-step 3--6:3,7--14:1 I2V plan to five extra NFEs.
        # These are one-based indices into the native decreasing-sigma Euler schedule.
        return {2: 3, 3: 1, 4: 1}, (0.25 if profile == "uncertainty" else 0.)
    raise ValueError(f"Unknown self-refinement profile {profile!r}.")


def _target_mask(spec, coarse, current):
    """Track current object pixels with generated (never environmental-future) RGB."""
    import numpy as np
    from local_guidance import track_plate

    raw = np.asarray(spec["target_mask"], dtype=bool)
    position = np.asarray(spec.get("target_uv"), dtype=float)
    if raw.shape != (224, 224):
        raise ValueError("Expected 224x224 target instance mask in observed agentview coordinates.")
    if not raw.any() or position.shape != (2,) or not np.isfinite(position).all():
        return torch.zeros_like(current[:, :1], dtype=torch.bool), {"fallback": True, "reason": "target is not visible"}
    trace = track_plate(np.asarray(spec["input_rgb"]), raw, spec["target_uv"], coarse)
    h, w = current.shape[-2:]
    left_w = w // 2
    motion = trace["centers"]
    masks = torch.zeros_like(current[:, :1], dtype=torch.bool)
    base = torch.as_tensor(raw.astype(np.float32), device=current.device)[None, None]
    base = torch.nn.functional.adaptive_max_pool2d(base, (h, left_w)) > 0
    anchor = np.asarray(spec["target_uv"])
    for j, center in enumerate(motion):
        dx, dy = np.rint((np.asarray(center) - anchor) * np.array([left_w / 224, h / 224])).astype(int)
        # Translate without wrapping across camera or image boundaries.
        x0, x1 = max(0, dx), min(left_w, left_w + dx)
        y0, y1 = max(0, dy), min(h, h + dy)
        if x1 > x0 and y1 > y0:
            masks[:, :, j, y0:y1, x0:x1] = base[:, :, y0-dy:y1-dy, x0-dx:x1-dx]
    return masks, trace


@contextmanager
def video_refiner(model, spec, steps, joint=False):
    """Repeat the native video expert at the same sigma, then update only eligible future cells."""
    if spec is None:
        yield {}
        return
    plan, threshold = plan_for(spec["profile"], steps)
    sched = model.infer_video_scheduler
    dense = spec["profile"] == "dense_ode"
    if dense and joint:
        raise ValueError("The original joint native loop pairs video and action times. Use the sequential IDM for a video-only NFE control.")
    video_steps = 15 if dense else steps
    hook_name = "_joint_denoise_core" if joint else "_denoise_video"
    forward = getattr(model, hook_name)
    step_fn = sched.step
    source, stats = {}, dict(profile=spec["profile"], threshold=threshold, one_based_plan=plan,
                             auxiliary_seed=7391, original_steps=0, extra_video_nfe=0, steps=[])
    gen = torch.Generator(device="cpu").manual_seed(7391)
    region = None
    def observed(**kwargs):
        iteration = stats["original_steps"] + 1
        if spec["profile"] == "temporal_roi" and iteration in (2, 3, 4):
            from video_temporal_attention import temporal_attention_field
            if joint:
                raise ValueError("The registered temporal ROI intervention is for the sequential Optional-IDM video expert.")
            revised, info = temporal_attention_field(spec, kwargs["video_self_attn_mask"], kwargs["latents_video"].dtype)
            kwargs = {**kwargs, "video_self_attn_mask": revised}
            stats.setdefault("temporal_self_attention", []).append(dict(step=iteration, **info))
        if stats["original_steps"] == 0:
            stats["initial_video_noise_with_condition_sha256"] = tensor_digest(kwargs["latents_video"])
            stats["observed_latent_sha256"] = tensor_digest(kwargs["latents_video"][:, :, :1])
            if joint:
                stats["initial_action_noise_sha256"] = tensor_digest(kwargs["latents_action"])
            if spec["profile"] == "trajectory_noise":
                from video_trajectory_noise import transport_noise
                modified, stats["initial_trajectory_noise"] = transport_noise(kwargs["latents_video"], spec)
                kwargs = {**kwargs, "latents_video": modified}
        source.clear()
        source.update(kwargs)
        return forward(**kwargs)
    def update(velocity, delta, sample):
        nonlocal region
        number = stats["original_steps"] + 1
        stats["original_steps"] = number
        if number == 1 and spec["profile"] == "trajectory_noise":
            sample = source["latents_video"]
        nxt = step_fn(velocity, delta, sample)
        if number in plan:
            sigma = float(source["timestep_video"].item()) / sched.num_train_timesteps
            clean = sample - sigma * velocity
            condition = sample[:, :, :1].clone()
            certain = torch.zeros_like(sample[:, :1], dtype=torch.bool)
            certain[:, :, :1] = True
            if spec["profile"] == "object_motion" and region is None:
                import numpy as np
                clean_conditioned = clean.clone()
                clean_conditioned[:, :, :1] = condition
                coarse = np.stack([np.asarray(f) for f in model._decode_latents(clean_conditioned, tiled=False)])
                region, stats["coarse_model_track"] = _target_mask(spec, coarse, sample)
            if region is not None:
                certain |= ~region
            for k in range(plan[number]):
                noise = torch.randn(sample.shape, generator=gen, dtype=torch.float32).to(sample)
                trial = (1 - sigma) * clean + sigma * noise
                trial[:, :, :1] = condition
                flow = forward(**{**source, "latents_video": trial})
                if joint:
                    flow = flow[0]  # Inner passes never supply a new action velocity to the solver.
                clean_next = trial - sigma * flow
                disagreement = (clean_next.float() - clean.float()).abs().mean(1, keepdim=True)
                # Author code accumulates certain cells, preventing them from re-entering the loop.
                certain |= disagreement < threshold
                active = ~certain
                trial_next = step_fn(flow, delta, trial)
                nxt = torch.where(active, trial_next, nxt)
                clean = torch.where(active, clean_next, clean)
                light = torch.nn.functional.adaptive_avg_pool2d(disagreement[0, 0, 1:], (7, 14))
                stats["steps"].append(dict(step=number, inner=k+1, sigma=sigma,
                    future_fraction=active[:, :, 1:].float().mean(dim=(0, 1, 3, 4)).tolist(),
                    uncertainty_future_7x14=light.cpu().tolist()))
                stats["extra_video_nfe"] += 1
        if number == video_steps:
            # FastWAM clamps the first slot again immediately after every native update.
            result = nxt.clone()
            result[:, :, :1] = sample[:, :, :1]
            stats["final_video_latents_sha256"] = tensor_digest(result)
            stats["final_observed_sha256"] = tensor_digest(result[:, :, :1])
        return nxt

    actor_name = "_denoise_action_with_video_cache"
    original_actor = getattr(model, actor_name)
    def actor(**kwargs):
        if "initial_action_noise_sha256" not in stats:
            stats["initial_action_noise_sha256"] = tensor_digest(kwargs["latents_action"])
            stats["native_actor_mask_shape"] = list(kwargs["action_attention_mask"].shape)
            stats["native_video_k0_sha256"] = tensor_digest(kwargs["video_cache_k"][0])
        return original_actor(**kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, hook_name, observed))
        stack.enter_context(patch.object(sched, "step", update))
        stack.enter_context(patch.object(model, actor_name, actor))
        if dense:
            build = sched.build_inference_schedule
            def dense_schedule(**kwargs):
                return build(**{**kwargs, "num_inference_steps": video_steps})
            stack.enter_context(patch.object(sched, "build_inference_schedule", dense_schedule))
        yield stats
    if stats["original_steps"] != video_steps or stats["extra_video_nfe"] != sum(plan.values()):
        raise RuntimeError("Unexpected native video NFE count.")
    if stats["observed_latent_sha256"] != stats["final_observed_sha256"]:
        raise RuntimeError("The first observed video latent was altered.")
