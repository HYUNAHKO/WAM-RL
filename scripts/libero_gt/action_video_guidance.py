"""J: action queries attend more strongly to native generated-video keys near the rim and pads."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


def additive_action_mask(native, field, dtype):
    import torch

    weights = torch.as_tensor(field, dtype=dtype, device=native.device)
    if (
        tuple(weights.shape) != (3, 7, 14)
        or tuple(native.shape) != (32, 326)
        or native.dtype != torch.bool
    ):
        raise ValueError(
            "J expects Optional-IDM 32 queries and 294 two-view video keys followed by 32 action keys."
        )
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite action-to-video bias.")
    out = torch.zeros_like(native, dtype=dtype)
    out[:, :294] += weights.reshape(1, -1)
    return out.masked_fill(~native, float("-inf"))


@contextmanager
def action_video_mask(model, field, steps, bank=None, optimization=None):
    stats = {"steps": 0}
    if field is None:
        yield stats
        return
    base = model._denoise_action_with_video_cache
    recorded = {}
    observed_timesteps = []
    save_inputs = bank is not None or optimization is not None

    def guided(**kwargs):
        native = kwargs["action_attention_mask"]
        if not stats["steps"]:
            stats["original_all_video_keys_visible"] = bool(native[:, :294].all().item())
            stats["original_all_action_keys_visible"] = bool(native[:, 294:].all().item())
            stats["mask_shape"] = list(native.shape)
            if not stats["original_all_video_keys_visible"]:
                raise ValueError(
                    "The IDM probe requires native full-video conditioning; first-frame-only mode is unsupported."
                )
            if save_inputs:
                recorded.update(kwargs)
                recorded["latents_action"] = kwargs["latents_action"].clone()
        if save_inputs:
            observed_timesteps.append(kwargs["timestep_action"].clone())
        stats["steps"] += 1
        kwargs["action_attention_mask"] = additive_action_mask(
            native, field, kwargs["latents_action"].dtype
        )
        return base(**kwargs)

    with patch.object(model, "_denoise_action_with_video_cache", guided):
        yield stats
    if stats["steps"] != steps:
        raise ValueError(
            f"The action-only hook observed {stats['steps']} denoising steps, expected {steps}."
        )

    if save_inputs:
        import torch

        initial = recorded["latents_action"]
        scheduler = model.infer_action_scheduler
        times, deltas = scheduler.build_inference_schedule(
            num_inference_steps=steps, device=initial.device, dtype=initial.dtype, shift_override=None
        )
        if not torch.equal(torch.cat(observed_timesteps), times):
            raise ValueError("Action scheduler timesteps differ from the original forward.")
        alternatives = {}
        for name, other in (bank or {}).items():
            latents = initial.clone()
            mask = additive_action_mask(recorded["action_attention_mask"], other, latents.dtype)
            for timestep, delta in zip(observed_timesteps, deltas):
                noise = base(
                    **{
                        **recorded,
                        "action_attention_mask": mask,
                        "latents_action": latents,
                        "timestep_action": timestep,
                    }
                )
                latents = scheduler.step(noise, delta, latents)
            alternatives[name] = latents[0].detach().to(device="cpu", dtype=torch.float32)
        if optimization is not None:
            from query_attention_search import optimize_actor

            anchor, chosen, audit = optimize_actor(
                model, base, recorded, observed_timesteps, deltas, field, optimization
            )
            alternatives.update(gradient_anchor=anchor, gradient_optimized=chosen)
            stats["optimization"] = audit
        stats["raw_action_bank"] = alternatives
        stats["bank_cache_layers"] = len(recorded["video_cache_k"])
        stats["bank_video_key_count"] = int(recorded["video_cache_k"][0].shape[1])


def make_j_request(request, env, data, names, step, plate_uv, stove_uv):
    from adaptive_plate_pickup import verb_field
    from adaptive_plate_guidance import make_simulator_guidance
    from adaptive_plate_selector import current_geometry
    from lp_common import camera_params, project_world_to_model

    req = dict(request)
    if not (any(data["left_contact"]) or any(data["right_contact"])):
        req["inject"] = dict(words="plate", amp=2, spatial=3, uv=plate_uv, radius=1)
        return req, dict(phase="prefix_W", arm="J", plate_uv=plate_uv, stove_uv=stove_uv, model_passes=1)
    spec = make_simulator_guidance(env, data, names, "R", step, plate_uv, stove_uv, None)
    pads = current_geometry(env)["pads"]
    projected = {}
    for cam, key in (("agentview", "external"), ("robot0_eye_in_hand", "wrist")):
        u, v, _, inside = project_world_to_model(camera_params(env.env.sim, camera=cam), pads)
        projected[key] = [[float(x), float(y)] if live else None for x, y, live in zip(u, v, inside)]
    # The same 2.5-logit map in all latent time bins, rebuilt from the current
    # observation. Zero effect on action-key attention logits and context cross-attention.
    req.update(local_guidance=spec, action_video_field=verb_field(spec, projected))
    return req, dict(
        phase="action_video_" + spec["phase"],
        arm="J",
        plate_uv=plate_uv,
        stove_uv=stove_uv,
        action_video_gain=2.5,
        action_video_pad_uv=projected,
    )


def run_j(request, conn, first_probe):
    def run(req):
        conn.send(req)
        result = conn.recv()
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    if not first_probe:
        return run(request)
    req = dict(request, want_video=True, action_video_audit=True)
    neutral = run(dict(req, action_video_field=None))
    zero = run(dict(req, action_video_field=np.zeros_like(req["action_video_field"])))
    active = run(req)
    audit = dict(
        zero_action_exact=bool(np.array_equal(neutral["action"], zero["action"])),
        zero_video_exact=bool(np.array_equal(neutral["video"], zero["video"])),
        active_video_exact=bool(np.array_equal(neutral["video"], active["video"])),
        zero_latents_exact=neutral["video_latents_sha256"] == zero["video_latents_sha256"],
        active_latents_exact=neutral["video_latents_sha256"] == active["video_latents_sha256"],
        baseline_latents_sha256=neutral["video_latents_sha256"],
        active_action_max_abs=float(np.abs(active["action"] - neutral["action"]).max()),
        baseline_positive_grip_10=int((neutral["action"][:10, -1] > 0).sum()),
        active_positive_grip_10=int((active["action"][:10, -1] > 0).sum()),
        zero_mask=zero["action_video_audit"],
        active_mask=active["action_video_audit"],
    )
    if not all(
        audit[k]
        for k in (
            "zero_action_exact",
            "zero_video_exact",
            "active_video_exact",
            "zero_latents_exact",
            "active_latents_exact",
        )
    ):
        raise RuntimeError(f"J neutral or generated-video identity test failed: {audit}")
    active["guidance"]["action_video_identity_audit"] = audit
    return active
