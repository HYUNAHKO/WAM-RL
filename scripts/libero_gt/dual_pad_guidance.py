"""Goal-conditioned native-IDM search using an observed bilateral plate-grasp pose."""

import cv2
import numpy as np

from adaptive_plate_guidance import _site_weight, fields, make_simulator_guidance
from adaptive_plate_selector import METERS_PER_ACTION_UNIT, current_geometry

# Mean ordered pad centers, meters, in the plate body frame from historical
# development J/init03 states 294–318. Those 25 states had both pad contacts.
REFERENCE_PADS = np.array([[-0.03221914, 0.07373680, 0.01304208], [0.02842285, 0.06802166, 0.02658623]])
ROLE_PROMPT = "Put the bowl on the stove"


def target_pads(plate, orientation, pads, bowl):
    """Use the nearest accessible rotation of the measured rim grasp on the circular plate."""
    angles = np.arange(48) * (2 * np.pi / 48)
    c, s = np.cos(angles), np.sin(angles)
    rotated = np.broadcast_to(REFERENCE_PADS, (len(angles), 2, 3)).copy()
    rotated[:, :, 0] = c[:, None] * REFERENCE_PADS[:, 0] - s[:, None] * REFERENCE_PADS[:, 1]
    rotated[:, :, 1] = s[:, None] * REFERENCE_PADS[:, 0] + c[:, None] * REFERENCE_PADS[:, 1]
    options = rotated @ orientation.T + plate
    fit = np.linalg.norm(options - pads, axis=2).mean(1)
    clearance = np.linalg.norm(options.mean(1)[:, :2] - bowl[:2], axis=1)
    idx = np.argmin(fit + 1.5 * np.maximum(0.075 - clearance, 0))
    return options[idx], float(angles[idx])


def make_dual_pad_request(request, env, data, names, step, plate_uv, stove_uv):
    g = current_geometry(env)
    core = env.env
    orientation = core.sim.data.body_xmat[core.obj_body_id["plate_1"]].reshape(3, 3)
    target, rotation = target_pads(g["plate"], orientation, g["pads"], g["bowl"])
    height = g["plate"][2] - data["obj_pos"][0][names.index("plate_1")][2]
    current_contact = bool(data["left_contact"][-1] or data["right_contact"][-1])
    target_distance = np.linalg.norm(g["pads"].mean(0) - target.mean(0))
    goal_distance = np.linalg.norm(g["plate"][:2] - data["stove_site_xyz"][-1][:2])
    stage = "reach"
    if current_contact or target_distance < 0.06:
        stage = "secure"
    if current_contact and height >= 0.03:
        stage = "place" if goal_distance < 0.07 else "carry"
    spec = make_simulator_guidance(env, data, names, "R", step, plate_uv, stove_uv, None)
    spec.update(
        phase={"reach": "acquire", "secure": "secure", "carry": "carry", "place": "place"}[stage]
    )
    info = dict(
        arm="D",
        phase=stage,
        plate_uv=plate_uv,
        stove_uv=stove_uv,
        current_pad_contact=[bool(data["left_pad_contact"][-1]), bool(data["right_pad_contact"][-1])],
        target_pair_world_m=target.tolist(),
        current_pair_world_m=g["pads"].tolist(),
        reference_rotation_deg=float(np.degrees(rotation)),
        current_height_m=float(height),
        current_target_error_m=float(target_distance),
        current_goal_distance_m=float(goal_distance),
    )
    return dict(request, _dual_spec=spec, _dual_geometry=g, _dual_info=info), info


def geometry_fields(env, spec, geometry, info, stove):
    from lp_common import camera_params, project_world_to_model

    base, _ = fields(spec)
    pair = np.asarray(info["target_pair_world_m"])
    pads = geometry["pads"]
    plate = geometry["plate"]
    xy = stove[:2] - plate[:2]
    waypoint = np.r_[xy * min(0.05 / max(1e-6, np.linalg.norm(xy)), 1.0), 0.0]
    carrying = info["phase"] in ("carry", "place")
    actor = np.zeros((3, 7, 14), np.float32)
    pair_field = np.zeros_like(actor)
    sites = []
    for v, camera in enumerate(("agentview", "robot0_eye_in_hand")):
        cam = camera_params(env.env.sim, camera=camera)

        def project(points):
            u, y, _, valid = project_world_to_model(cam, points)
            uv = np.stack([u, y], 1)
            weights = [_site_weight(p) for p, ok in zip(uv, valid) if ok]
            return np.maximum.reduce(weights) if weights else np.zeros((7, 7), np.float32)

        sl = slice(7 * v, 7 * (v + 1))
        hand = project(pads)
        for t, blend in enumerate((0, 0.5, 1)):
            target = project(pair + (blend * waypoint if carrying else 0))
            pair_field[t, :, sl] = target
            actor[t, :, sl] = 2 * hand + 3 * target
        u, y, _, valid = project_world_to_model(cam, pair)
        sites.append([[float(x), float(y)] if ok else None for x, y, ok in zip(u, y, valid)])
    pad_field = base["plate"] + 4 * pair_field
    return base, pad_field, actor, sites


def score_native(action, geometry, info, stove):
    cmd = np.asarray(action, float)
    if cmd.shape != (32, 7) or not np.isfinite(cmd).all():
        raise ValueError("Expected a full finite native IDM action chunk.")
    target = np.asarray(info["target_pair_world_m"])
    pads = geometry["pads"]
    midpoint = pads.mean(0)
    offsets = pads - midpoint
    translation = METERS_PER_ACTION_UNIT * np.cumsum(np.clip(cmd[:, :3], -1, 1), axis=0)
    close = cmd[:, -1] > 0
    stage = info["phase"]
    n = 10
    if (
        stage == "secure"
        and info["current_target_error_m"] < 0.06
        and close[:10].sum() < 3
        and close[10:20].sum() >= 7
    ):
        n = 20
    use = np.arange(n)
    # Orientation is a coarse OSC command proxy; only state after execution is a measurement.
    rot = 0.10 * np.cumsum(np.clip(cmd[use, 3:6], -1, 1), axis=0)
    rotated = np.stack([offsets @ cv2.Rodrigues(r)[0].T for r in rot])
    predicted = midpoint + translation[use, None] + rotated
    error = np.linalg.norm(predicted - target, axis=2).mean(1)
    closed = close[:n]
    plate = geometry["plate"]
    dp = translation[n - 1]
    progress = info["current_goal_distance_m"] - np.linalg.norm(plate[:2] + dp[:2] - stove[:2])
    if stage in ("reach", "secure"):
        cost = 0.65 * error[-1] + 0.35 * error.mean()
        if stage == "reach":
            cost += 0.022 * (closed & (error > 0.07)).mean()
        else:
            finger_near = error < 0.065
            cost += 0.14 * ((~closed) & finger_near).mean()
            cost += 0.075 * max(0.0, error[-1] - 0.035)
    else:
        height = info["current_height_m"] + translation[use, 2]
        cost = -progress + 0.70 * max(0.0, height.max() - 0.13) + 0.5 * max(0.0, 0.055 - height.min())
        cost += 0.015 * np.linalg.norm(rot[-1])
        if stage == "carry":
            cost += 0.30 * (~closed).mean()
        else:
            cost += 0.35 * max(0.0, height[-1] - 0.045)
            if info["current_goal_distance_m"] < 0.045 and height[-1] < 0.055:
                cost += 0.06 * closed[-3:].mean()
    return dict(
        cost=float(cost),
        prefix=n,
        closed_in_prefix=int(closed.sum()),
        predicted_pad_pair_error_cm=float(100 * error[-1]),
        predicted_hand_goal_progress_cm=float(100 * progress),
        first10_closed=int(close[:10].sum()),
        next10_closed=int(close[10:20].sum()),
    )


def run_dual_pad(request, conn, env, data, names, step):
    spec = request["_dual_spec"]
    geom = request["_dual_geometry"]
    info = dict(request["_dual_info"])
    stove = np.asarray(data["stove_site_xyz"][-1])
    base, pair, actor, sites = geometry_fields(env, spec, geom, info, stove)
    native = {k: v for k, v in request.items() if not k.startswith("_dual_")}
    options = (
        ("original_rim", native["text"], "plate", base["plate"], 0.5 * actor),
        ("bilateral_plate", native["text"], "plate", pair, actor),
        ("bilateral_bowl_role", ROLE_PROMPT, "bowl", pair, actor),
    )
    costs = {}
    replies = {}
    for label, prompt, word, field, action_field in options:
        terms = [dict(word=word, field=field)]
        if np.any(base["stove"]):
            terms.append(dict(word="stove", field=base["stove"]))
        req = dict(native, text=prompt, inject=dict(terms=terms), action_video_field=action_field)
        conn.send(req)
        rep = conn.recv()
        if "error" in rep:
            raise RuntimeError(rep["error"])
        costs[label] = score_native(rep["action"], geom, info, stove)
        replies[label] = rep
    chosen = min(costs, key=lambda k: costs[k]["cost"])
    chosen_option = next(x for x in options if x[0] == chosen)
    _, prompt, word, field, unused = chosen_option
    reply = replies[chosen]
    reply["guidance"] = dict(
        info,
        chosen=chosen,
        candidates=costs,
        execution_prefix=costs[chosen]["prefix"],
        model_passes=len(options),
        model_prompt=prompt,
        physical_plate_field_word=word,
        reference_pair_uv=sites,
        evaluation_task=native["text"],
    )
    if native["want_video"]:
        reply["guidance_fields"] = {"plate": field, "stove": base["stove"]}
    return reply
