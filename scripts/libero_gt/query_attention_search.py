"""Optimize a small spatial basis of action-query→video-key biases, with the IDM fixed."""

from contextlib import contextmanager

import numpy as np


def spatial_basis(env, data, names, info):
    from adaptive_plate_guidance import _site_weight
    from lp_common import camera_params, project_world_to_model

    plate = np.asarray(data["obj_pos"][-1][names.index("plate_1")])
    bowl = np.asarray(data["obj_pos"][-1][names.index("akita_black_bowl_1")])
    stove = np.asarray(data["stove_site_xyz"][-1])
    targets = np.asarray(info["target_pair_world_m"])
    current = np.asarray(info["current_pair_world_m"])
    points = np.vstack((targets, current, plate, bowl, stove))
    maps = np.zeros((2, 7, 7, 14), np.float32)
    for cam, name in enumerate(("agentview", "robot0_eye_in_hand")):
        u, v, _, valid = project_world_to_model(camera_params(env.env.sim, camera=name), points)
        for index, (x, y, ok) in enumerate(zip(u, v, valid)):
            if ok:
                maps[cam, index, :, cam * 7 : (cam + 1) * 7] = _site_weight((x, y))
    # Left/right paired targets, actual hand, measured plate/bowl and destination.
    # Separating the two cameras and video times avoids assuming the wrist is static.
    compact = np.stack(
        [
            maps[:, 0].sum(0),
            maps[:, 1].sum(0),
            maps[0, 2:4].max(0),
            maps[1, 2:4].max(0),
            maps[:, 4].sum(0),
            maps[:, 5].sum(0),
            maps[:, 6].sum(0),
        ]
    )
    basis = []
    for weight in compact:
        for bins in ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0)):
            basis.append(np.asarray(bins, np.float32)[:, None, None] * weight)
    return np.stack(basis)


def objective_parameters(data, names, info):
    plate = np.asarray(data["obj_pos"][-1][names.index("plate_1")])
    goal = np.asarray(data["stove_site_xyz"][-1])
    pads = np.asarray(info["current_pair_world_m"])
    target = np.asarray(info["target_pair_world_m"])
    phase = info["phase"]
    if phase in ("carry", "place"):
        xy = goal[:2] - plate[:2]
        xy *= min(0.05 / max(np.linalg.norm(xy), 1e-8), 1.0)
        allowed_z = 0.09 if phase == "carry" else 0.035
        offset = np.r_[xy, np.clip(allowed_z - info["current_height_m"], -0.015, 0.015)]
    else:
        offset = target.mean(0) - pads.mean(0)
        offset *= min(0.055 / max(np.linalg.norm(offset), 1e-8), 1.0)
    closing = phase in ("secure", "carry") or (phase == "place" and info["current_height_m"] > 0.055)
    return dict(
        desired_displacement_m=offset.tolist(), desired_closing=bool(closing), phase=phase, horizon=10
    )


def interest(raw, normalization, physical):
    import torch
    import torch.nn.functional as F

    scale, offset = normalization
    a = (raw.float() - offset) / scale
    n = physical["horizon"]
    translation = 0.012 * a[:n, :3].clamp(-1, 1).sum(0)
    target = torch.as_tensor(physical["desired_displacement_m"], device=raw.device, dtype=torch.float32)
    margin = 1.0 - 2.0 * a[:n, -1]
    signed = margin * (1 if physical["desired_closing"] else -1)
    # Costs in meters. Smooth native margin retains a derivative on both sides
    # of the release's zero threshold. Simulator states after this plan are unknown.
    displacement = torch.sqrt(((translation - target) ** 2).sum() + 1e-7)
    grip = 0.042 * F.softplus(2.0 * (0.25 - signed)).mean()
    angular_cost = 0.0
    if "desired_rotation_rad" in physical:
        target_rotation = torch.as_tensor(physical["desired_rotation_rad"], device=raw.device)
        # Coarse OSC rotation proxy for ranking. No simulator joint is moved here.
        rotation = 0.10 * a[:n, 3:6].clamp(-1, 1).sum(0)
        angular_cost = 0.014 * torch.linalg.vector_norm(rotation - target_rotation)
    return displacement + grip + angular_cost


def query_bias(native, basis, coefficient, baseline, dtype):
    import torch

    # Rows 0–3,4–9,10–19 and 20–31 attend to different combinations.
    rows = torch.tensor([0] * 4 + [1] * 6 + [2] * 10 + [3] * 12, device=basis.device)
    video = (coefficient @ basis.flatten(1)).index_select(0, rows)
    video = (video + baseline.reshape(1, -1)).clamp(-18.0, 18.0)
    full = torch.nn.functional.pad(video, (0, 32)).to(dtype)
    return full.masked_fill(~native, float("-inf"))


@contextmanager
def frozen_parameters(model):
    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        for p in trainable:
            p.requires_grad_(False)
        yield
    finally:
        for p in trainable:
            p.requires_grad_(True)


def optimize_actor(model, denoise, saved, times, deltas, baseline, spec):
    """Differentiate only the logit coefficients; rerun the full native schedule for the winner."""
    import torch
    from torch.utils.checkpoint import checkpoint

    x = saved["latents_action"]
    dev = x.device
    basis = torch.as_tensor(spec["basis"], device=dev, dtype=torch.float32)
    if basis.ndim != 4 or tuple(basis.shape[1:]) != (3, 7, 14) or not 1 <= len(basis) <= 32:
        raise ValueError("Expected finite local two-camera basis [K,3,7,14].")
    baseline = torch.as_tensor(baseline, device=dev, dtype=torch.float32)
    if not torch.isfinite(basis).all() or not torch.isfinite(baseline).all():
        raise ValueError("Nonfinite optimization field.")
    norm = tuple(
        torch.as_tensor(spec[k], device=dev, dtype=torch.float32).reshape(7) for k in ("scale", "offset")
    )
    cost = lambda raw: interest(raw[0], norm, spec["physical"])
    initial = torch.zeros((4, len(basis)), device=dev, dtype=torch.float32)
    fixed = {
        k: v
        for k, v in saved.items()
        if k not in ("latents_action", "timestep_action", "action_attention_mask")
    }
    native = saved["action_attention_mask"]

    def rollout(coeff, use_grad):
        mask = query_bias(native, basis, coeff, baseline, x.dtype)
        z = x.clone()
        for t, dt in zip(times, deltas):

            def one(loc, bias, this_t=t):
                return denoise(
                    **fixed, latents_action=loc, timestep_action=this_t, action_attention_mask=bias
                )

            dz = checkpoint(one, z, mask, use_reentrant=False) if use_grad else one(z, mask)
            z = model.infer_action_scheduler.step(dz, dt, z)
        return z

    with torch.no_grad():
        base = rollout(initial, False)
        baseline_cost = float(cost(base))
    best_cost = baseline_cost
    best = initial
    initializations = {"unchanged": baseline_cost}
    if len(basis) == 14:
        # Actual current pads and the measured right pad target crossed the
        # native grip threshold on development. Try them as optional starts to
        # avoid depending on a flat derivative in the current grasp mode.
        with torch.no_grad():
            for name, start in (("current_external_pads", 4), ("right_target", 2)):
                seed = torch.zeros_like(initial)
                seed[:, start:start+2] = 6
                score = float(cost(rollout(seed, False)))
                initializations[name] = score
                if score < best_cost:
                    best, best_cost = seed, score
    history = []
    gradient_calls = 0
    line_search_calls = 0
    coeff = best
    rounds = min(5, max(1, int(spec.get("rounds", 2))))
    with frozen_parameters(model), torch.enable_grad():
        for iteration in range(rounds):
            gradient_calls += 1
            coeff = coeff.detach().requires_grad_(True)
            # The CUDA fused kernels selected for the released inference path do
            # not all implement derivatives with respect to a dense additive mask.
            # Restrict only the derivative calculation to the math kernel. Every
            # candidate below is scored again with the ordinary inference kernel.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                value = cost(rollout(coeff, True))
                grad = torch.autograd.grad(value, coeff)[0].float()
            if not torch.isfinite(grad).all():
                raise ValueError("Nonfinite attention gradient.")
            norm_grad = grad.square().mean().sqrt()
            if float(norm_grad) < 1e-12:
                break
            # Adam-like normalized step with bounded coefficients. Compare
            # actual complete forward candidates before accepting a line-search step.
            direction = (grad / norm_grad).clamp(-3.0, 3.0).detach()
            options = []
            with torch.no_grad():
                for rate in (4.0, 1.0):
                    line_search_calls += 1
                    point = (coeff.detach() - rate * direction).clamp(-12.0, 12.0)
                    pred = rollout(point, False)
                    loss = float(cost(pred))
                    options.append((loss, point, rate))
                loss, trial, rate = min(options, key=lambda pair: pair[0])
            history.append(
                dict(base=float(value.detach()), trial=loss, step=rate, gradient_rms=float(norm_grad))
            )
            if loss >= best_cost:
                break
            coeff = trial
            best_cost = loss
            best = trial
    with torch.no_grad():
        final = rollout(best, False)
    return (
        base[0].float().cpu(),
        final[0].float().cpu(),
        dict(
            objective_before=baseline_cost,
            objective_after=float(cost(final)),
        initialization_costs=initializations,
            history=history,
            optimized_coefficients=best.tolist(),
            query_groups=[4, 6, 10, 12],
            basis_count=len(basis),
            untouched_action_key_count=32,
            full_native_schedule_steps=len(times),
        ordinary_full_schedule_calls=1 + len(initializations) + line_search_calls,
            differentiable_full_schedule_calls=gradient_calls,
        ),
    )


def finite_candidates(request, env, data, names, step):
    """Preserve original J video and action noise; vary two measured pad-specific contexts."""
    from dual_pad_guidance import make_dual_pad_request

    spec = request["local_guidance"]
    _, info = make_dual_pad_request(request, env, data, names, step, spec["plate_uv"], spec["stove_uv"])
    basis = spatial_basis(env, data, names, info)
    original = request["action_video_field"]
    return info, {
        "anchor": original,
        "external_current_pads_plus6": original + 6 * (basis[4] + basis[5]),
        "right_target_plus6": original + 6 * (basis[2] + basis[3]),
    }


def run_basis_control(
    request, conn, env, data, names, step, first_probe=False, contact_diagnostic=False
):
    from action_video_guidance import run_j
    from adaptive_transport_bank import evaluate_action

    source = names.index("plate_1")
    plate = np.asarray(data["obj_pos"][-1][source])
    rise = plate[2] - data["obj_pos"][0][source][2]
    finger = data["left_contact"][-1] or data["right_contact"][-1]
    if not contact_diagnostic:
        if not finger or rise < 0.03:
            return run_j(request, conn, first_probe)
        sim = env.env.sim
        table = sim.model.geom_name2id("table_collision")
        geoms = {sim.model.geom_name2id(g) for g in env.env.objects_dict["plate_1"].contact_geoms}
        attached = lambda a, b: (a == table and b in geoms) or (b == table and a in geoms)
        if any(attached(c.geom1, c.geom2) for c in sim.data.contact[: sim.data.ncon]):
            return run_j(request, conn, first_probe)
    if first_probe:
        run_j(request, conn, True)
    info, bank = finite_candidates(request, env, data, names, step)
    conn.send(dict(request, action_video_bank=bank, action_video_audit=True))
    reply = conn.recv()
    if "error" in reply:
        raise RuntimeError(reply["error"])
    acts = reply.pop("action_bank")
    anchor = acts["anchor"]["action"]
    if not np.array_equal(anchor, reply["action"]):
        raise ValueError("Finite native action bank baseline is different.")
    stove = np.asarray(data["stove_site_xyz"][-1])
    rows = {
        name: evaluate_action(a["action"], plate, stove, a["continuous_grip"])
        for name, a in acts.items()
    }
    usable = [
        k for k, row in rows.items() if row["close_count"] >= 8 and row["predicted_progress_m"] > 0
    ]
    chosen = max(usable, key=lambda k: rows[k]["predicted_progress_m"]) if usable else "anchor"
    # The separate R2 observational probe isolates the same fixed external pad
    # field even before an airborne carry exists. It is never used as held-out Q.
    if contact_diagnostic:
        chosen = "external_current_pads_plus6"
    reply["action"] = acts[chosen]["action"]
    reply["guidance"].update(
        query_basis_selected=chosen,
        query_basis_candidates=rows,
        query_basis_same_video_sha256=reply["video_latents_sha256"],
        diagnostic_current_contact=bool(finger),
        bilateral_target_world_m=info["target_pair_world_m"],
    )
    return reply
