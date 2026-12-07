"""Rank native IDM samples near the plate rim without modifying any sampled action."""

import numpy as np

from local_guidance import track_plate


SEEDS = (42, 7, 97)
# W/S short development traces: 10-action normalized XYZ sums times 0.012 m
# approximate measured OSC hand displacement. No held-out trace is used.
METERS_PER_ACTION_UNIT = 0.012


def current_geometry(env):
    e = env.env
    sim = e.sim
    geom = lambda n: np.asarray(sim.data.geom_xpos[sim.model.geom_name2id(n)])
    plate = np.asarray(sim.data.body_xpos[e.obj_body_id["plate_1"]])
    bowl = np.asarray(sim.data.body_xpos[e.obj_body_id["akita_black_bowl_1"]])
    hand = np.asarray(sim.data.site_xpos[e.robots[0].eef_site_id])
    source = e.objects_dict["plate_1"].contact_geoms
    centers = np.stack([geom(n) for n in source])
    radial = np.linalg.norm(centers[:, :2] - plate[:2], axis=1)
    # Use an actual peripheral plate collision shape rather than a fixed ring
    # radius. Multi-mesh geoms at the plate origin are excluded.
    edge = centers[radial >= 0.75 * radial.max()]
    fingers = e.robots[0].gripper.important_geoms
    pads = np.stack([geom(fingers[side][0]) for side in ("left_fingerpad", "right_fingerpad")])
    midpoint = pads.mean(axis=0)
    rim = edge[np.argmin(np.linalg.norm(edge - midpoint, axis=1))]
    return dict(hand=hand.copy(), plate=plate.copy(), bowl=bowl.copy(), rim=rim.copy(), pads=pads.copy())


def selection_mode(geometry, data, step):
    xyz = np.asarray(data["obj_pos"])
    left = np.asarray(data["left_pad_contact"], bool)
    right = np.asarray(data["right_pad_contact"], bool)
    both = left & right
    if step > 100 or step < 30:
        return None
    # A stable lift ends the selector. Compare physical height to the original
    # first observation, using only values already measured by this replan.
    plate_index = geometry["plate_index"]
    lifted = xyz[:, plate_index, 2] - xyz[0, plate_index, 2] >= 0.03
    if (
        len(both) >= 5
        and (np.convolve((both & lifted).astype(int), np.ones(5, int), mode="valid") >= 5).any()
    ):
        return None
    touched = np.asarray(data["left_contact"], bool) | np.asarray(data["right_contact"], bool)
    if touched[-15:].any():
        return "secure"
    h = geometry["pads"].mean(0)
    near = np.linalg.norm(h - geometry["rim"]) < 0.08
    wrong = np.linalg.norm(h - geometry["bowl"]) + 0.035 < np.linalg.norm(h - geometry["plate"])
    return "reach" if near or wrong else None


def generated_motion(rgb, mask, video, center=None):
    yy, xx = np.where(mask)
    if len(xx) < 30:
        return None
    if center is None:
        center = [float(xx.mean()), float(yy.mean())]
    trace = track_plate(rgb, mask, center, video)
    if sum(trace["accepted"][1:5]) < 3:
        return None
    # First future latent bin covers actions 4 to 16, centered on the ten
    # executable controls. Preserve the signed image-plane displacement.
    return np.asarray(trace["centers"][1]) - center


def candidate_score(action, geometry, mode, plate_shift, bowl_shift, current_one_pad):
    action = np.asarray(action, float)
    if action.shape != (32, 7) or not np.isfinite(action).all():
        raise ValueError("Expected a released IDM action chunk.")
    delta = METERS_PER_ACTION_UNIT * np.cumsum(np.clip(action[:, :3], -1, 1), axis=0)
    pads = geometry["pads"]
    midpoint = pads.mean(0)
    jaw = pads[1] - pads[0]
    span = float(np.linalg.norm(jaw))
    axis = jaw / max(span, 1e-6)
    path = midpoint + delta
    err = path - geometry["rim"]
    to_rim = np.linalg.norm(err, axis=1)
    toward_bowl = np.linalg.norm(path - geometry["bowl"], axis=1)
    axial = err @ axis
    off_axis = np.linalg.norm(err - axial[:, None] * axis, axis=1)
    closed = action[:10, -1] > 0  # PandaGripper.format_action: +1 closes
    close_frac = float(np.mean(closed))
    # All terms are expressed as meter-equivalent costs. The forecast cue
    # compares both independently tracked visible objects; missing tracks
    # exclude the cue entirely. Image motion is supporting evidence only.
    flow_cost = 0.0
    if plate_shift is not None and bowl_shift is not None:
        p = float(np.linalg.norm(plate_shift))
        b = float(np.linalg.norm(bowl_shift))
        flow_cost = 0.0015 * float(np.clip(b - p, -12, 12))
    wrong_side_penalty = 0.45 * max(0.0, float(to_rim[9] - toward_bowl[9]))
    if mode == "secure":
        # Reward closing and maintaining alignment before lifting; upward
        # movement from an open gripper cannot receive the lift reward.
        lower = float(np.clip(-delta[9, 2], 0, 0.06))
        lift = float(np.clip(delta[9, 2], 0, 0.06)) * close_frac
        bracket = float(np.mean(off_axis[:10] + np.maximum(np.abs(axial[:10]) - 0.5 * span, 0.0)))
        cost = 0.35 * to_rim[9] + 0.45 * bracket + 0.035 * (1 - close_frac) + 0.55 * lower - 0.70 * lift
        if current_one_pad:
            cost += 0.25 * float(np.mean(np.abs(axial[:6])))
    else:
        cost = 0.6 * to_rim[9] + 0.25 * float(to_rim[:16].min()) + 0.15 * to_rim[15]
        premature_closing = closed & (to_rim[:10] > 0.045)
        cost += 0.016 * float(np.mean(premature_closing))
    cost += wrong_side_penalty + flow_cost
    return dict(
        cost=float(cost),
        mode=mode,
        forecast_rim_distance_10_m=float(to_rim[9]),
        forecast_10_xyz_delta_m=delta[9].tolist(),
        close_fraction_first_10=close_frac,
        projected_bowl_distance_10_m=float(toward_bowl[9]),
        distal_pad_gap_m=span,
        generated_plate_shift_px=plate_shift.tolist() if plate_shift is not None else None,
        generated_bowl_shift_px=bowl_shift.tolist() if bowl_shift is not None else None,
        generated_motion_cost_m=flow_cost,
    )


def select_idm_candidate(request, conn, env, data, names, step):
    # Query the same running model as R. Each request uses an unmodified
    # original R guidance spec; the verified server performs real IDM decoding.
    spec = request["local_guidance"]
    if spec["profile"] != "rim":
        raise ValueError("H requires the R visible-rim intervention.")
    geom = current_geometry(env)
    geom["plate_index"] = names.index("plate_1")
    mode = selection_mode(geom, data, step)
    seeds = SEEDS if mode else SEEDS[:1]
    best = None
    ranks = []
    seen = []
    passes = 0
    for seed in seeds:
        conn.send(dict(request, seed=seed, want_video=bool(mode) or request["want_video"]))
        r = conn.recv()
        if "error" in r:
            raise RuntimeError(r["error"])
        passes += r["guidance"]["model_passes"]
        a = r["action"]
        if mode:
            vid = r["video"]
            p = generated_motion(request["rgb"], spec["plate_mask"], vid, spec["plate_uv"])
            b = generated_motion(request["rgb"], spec["bowl_mask"], vid)
            score = candidate_score(
                a,
                geom,
                mode,
                p,
                b,
                bool(data["left_pad_contact"][-1]) != bool(data["right_pad_contact"][-1]),
            )
        else:
            score = dict(cost=0.0, mode="single_R")
        ranks.append(dict(seed=seed, **score))
        seen.append(a.copy())
        if best is None or score["cost"] < best[0]:
            best = (score["cost"], seed, r)
    reply = best[2]
    reply["guidance"].update(
        selector_mode=mode or "single_R",
        selector_seed=best[1],
        candidates=ranks,
        selector_distinct_chunks=len({x.tobytes() for x in seen}),
        selector_passes=passes,
        selector_rim_xyz=geom["rim"].tolist(),
        selector_pad_xyz=geom["pads"].tolist(),
        selector_version="H1",
        selector_used_future_simulator_state=False,
    )
    if not request["want_video"]:
        reply.pop("video", None)
        reply.pop("guidance_fields", None)
    return reply
