"""U: goal-conditioned search over native action-to-video attention fields with fixed noise."""

import numpy as np

from action_video_guidance import run_j
from adaptive_plate_guidance import _site_weight
from adaptive_plate_selector import METERS_PER_ACTION_UNIT


def attention_candidates(request, env, data):
    from lp_common import camera_params, project_world_to_model

    spec = request["local_guidance"]
    base = np.asarray(request["action_video_field"], np.float32)
    hand = base / 2.5
    stove = np.zeros_like(base)
    path = np.zeros_like(base)
    site = data["stove_site_xyz"][-1]
    for view, (camera, prefix) in enumerate((("agentview", ""), ("robot0_eye_in_hand", "wrist_"))):
        u, v, _, valid = project_world_to_model(camera_params(env.env.sim, camera=camera), site)
        if not valid[0]:
            continue
        goal = np.array([u[0], v[0]], float)
        ys, xs = np.where(spec[prefix + "plate_mask"])
        plate = spec["plate_uv"] if view == 0 else ([xs.mean(), ys.mean()] if len(xs) >= 30 else None)
        if plate is None:
            continue
        plate = np.asarray(plate)
        for t, ratio in enumerate((0.0, 0.33, 0.67)):
            col = slice(view * 7, (view + 1) * 7)
            stove[t, :, col] = _site_weight(goal)
            path[t, :, col] = _site_weight((1 - ratio) * plate + ratio * goal)
    later = np.array([0.0, 0.7, 1.0], np.float32)[:, None, None]
    return {
        "J_current": base,
        "zero": np.zeros_like(base),
        "hold_plus6": 6.0 * hand,
        "hold_minus5": -5.0 * hand,
        "stove_plus6": 6.0 * stove,
        "stove_minus5": -5.0 * stove,
        "future_corridor": (1 - later) * base + later * (4.0 * path + 3.0 * stove - 2.0 * hand),
        "future_stove_contrast": (1 - later) * base + later * (6.0 * stove - 4.0 * hand),
        "early_grip_late_release": (1 - later) * 6.0 * hand - later * 4.0 * hand,
    }


def evaluate_action(action, plate, stove, continuous=None):
    cmd = np.asarray(action)
    translation = METERS_PER_ACTION_UNIT * np.clip(cmd[:10, :3], -1, 1).sum(0)
    end = plate[:2] + translation[:2]
    distance = float(np.linalg.norm(plate[:2] - stove[:2]))
    progress = float(distance - np.linalg.norm(end - stove[:2]))
    close = cmd[:10, -1] > 0
    # Current distant grasp rewards retaining a model-generated closure.
    # Release is allowed within seven centimeters of the actual cook site.
    cost = -progress
    if distance > 0.07:
        cost += (
            0.20 * (1.0 - close.mean())
            + 0.04 * (1.0 - close[:3].mean())
            + max(0.0, -0.005 - float(translation[2]))
        )
    row = dict(
        cost=float(cost),
        close_count=int(close.sum()),
        close_first_10=close.astype(int).tolist(),
        predicted_hand_delta_m=translation.tolist(),
        predicted_progress_m=progress,
        current_goal_distance_m=distance,
        closed_all_32=int((cmd[:, -1] > 0).sum()),
    )
    if continuous is not None:
        margins = np.asarray(continuous)
        row.update(
            continuous_close_margin_first10=margins[:10].tolist(),
            continuous_close_margin_min=float(margins.min()),
            continuous_close_margin_max=float(margins.max()),
        )
    return row


def imaging_candidates(request):
    from adaptive_plate_guidance import fields, _site_weight

    spec = dict(request["local_guidance"], phase="secure")
    grip, _ = fields(spec)
    uv = np.asarray(spec["plate_uv"])
    goal = np.asarray(spec["stove_uv"])
    direction = goal - uv
    distance = np.linalg.norm(direction)
    unit = direction / max(1e-6, distance)
    shifts = {
        "external": [
            [0.0, 0.0],
            (unit * min(0.18 * distance, 12.0)).tolist(),
            (unit * min(0.36 * distance, 24.0)).tolist(),
        ],
        "wrist": [[0.0, 0.0]] * 3,
    }
    route, _ = fields(spec, shifts)
    route["stove"][:, :, :7] = np.array([0.0, 1.5, 3.5])[:, None, None] * _site_weight(goal)
    out = {}
    for name, maps in (("video_secure", grip), ("video_secure_route", route)):
        req = dict(request, action_video_audit=True, want_video=True)
        req.pop("local_guidance")
        req["inject"] = {"terms": [dict(word=w, field=f) for w, f in maps.items() if np.any(f)]}
        out[name] = req
    return out


def level_route_candidate(request, env, plate, stove):
    """Project a short, horizontal world-space route into the current two camera views."""
    from adaptive_plate_guidance import fields
    from lp_common import camera_params, project_world_to_model

    xy = stove[:2] - plate[:2]
    length = np.linalg.norm(xy)
    delta = np.r_[xy * min(0.04 / max(length, 1e-8), 1.0), 0.0]
    points = np.stack([plate, plate + 0.5 * delta, plate + delta])
    shifts = {}
    for camera, key in (("agentview", "external"), ("robot0_eye_in_hand", "wrist")):
        u, v, _, inside = project_world_to_model(camera_params(env.env.sim, camera=camera), points)
        uv = np.stack([u, v], axis=1)
        shifts[key] = (uv - uv[0]).tolist() if np.all(inside) else [[0.0, 0.0]] * 3
    spec = dict(request["local_guidance"], phase="secure" if length > 0.07 else "carry")
    maps, _ = fields(spec, shifts)
    req = dict(request, want_video=True, action_video_audit=True)
    req.pop("local_guidance")
    req["inject"] = {"terms": [dict(word=w, field=f) for w, f in maps.items() if np.any(f)]}
    return req


def imaging_screen(request, conn, env, data, names, extra=None):
    plate = np.asarray(data["obj_pos"][-1][names.index("plate_1")])
    stove = np.asarray(data["stove_site_xyz"][-1])
    replies = {}
    rows = {}
    options = imaging_candidates(request)
    options.update(extra or {})
    for name, req in options.items():
        conn.send(req)
        rep = conn.recv()
        if "error" in rep:
            raise RuntimeError(rep["error"])
        replies[name] = rep
        rows[name] = evaluate_action(rep["action"], plate, stove, rep.get("continuous_grip"))
        rows[name]["video_latents_sha256"] = rep["video_latents_sha256"]
    return rows, replies


def choose(rows, both_pads):
    baseline = rows["J_current"]
    # Do not disturb the weak one-pad lift unless a native plan offers both
    # firm closure and actual projected progress. The bilateral case may
    # choose a modest improvement instead of abandoning a good existing grip.
    if not both_pads:
        available = [
            k for k, v in rows.items() if v["close_count"] >= 8 and v["predicted_progress_m"] >= 0.005
        ]
        if not available:
            return "J_current"
    else:
        available = list(rows)
    best = min(available, key=lambda k: rows[k]["cost"])
    return best if rows[best]["cost"] < baseline["cost"] else "J_current"


def level_carry_cost(action, plate, stove, height, both_pads):
    """Score the exact next four native actions. Positive native sign closes."""
    a = np.asarray(action[:4])
    moves = METERS_PER_ACTION_UNIT * np.clip(a[:, :3], -1, 1)
    xy = np.linalg.norm(plate[:2] - stove[:2])
    progress = xy - np.linalg.norm(plate[:2] + moves.sum(0)[:2] - stove[:2])
    z = height + np.cumsum(moves[:, 2])
    roll = np.linalg.norm(np.clip(a[:, 3:6], -1, 1), axis=1).mean()
    fast = np.maximum(np.linalg.norm(moves[:, :2], axis=1) - (0.006 if not both_pads else 0.01), 0)
    # An open command is permitted near the cook site. Further away the current
    # single-pad grip first needs closure, a level carry and modest angular speed.
    cost = float(-progress + 1.2 * max(0.0, z.max() - 0.10) + 0.8 * max(0.0, 0.07 - z.min()))
    cost += float(1.5 * fast.sum() + 0.012 * roll)
    if xy > 0.07:
        cost += float(0.25 * np.mean(a[:, -1] <= 0))
    return dict(
        level_cost=cost,
        closed_prefix=int((a[:, -1] > 0).sum()),
        projected_progress_cm=100 * float(progress),
        projected_end_height_cm=100 * float(z[-1]),
        angular_command_mean=float(roll),
    )


def screen(request, conn, env, data, names, same_cache=True, include_video=False, level=False):
    masks = attention_candidates(request, env, data)
    plate = np.asarray(data["obj_pos"][-1][names.index("plate_1")])
    stove = np.asarray(data["stove_site_xyz"][-1])
    replies = {}
    rows = {}
    if same_cache:
        req = dict(request, action_video_bank=masks, action_video_audit=True, want_video=True)
        conn.send(req)
        result = conn.recv()
        if "action_bank" not in result:
            raise RuntimeError(
                f"A cache-bank capable IDM server is required: {result.get('error','missing action bank')}"
            )
        for name, a in result["action_bank"].items():
            rows[name] = evaluate_action(a["action"], plate, stove, a["continuous_grip"])
            replies[name] = dict(result, action=a["action"])
        if not np.array_equal(result["action"], result["action_bank"]["J_current"]["action"]):
            raise ValueError("J bank anchor differs from the native J forward.")
    else:
        # Existing, already-running serving binary: identical input and seed;
        # verify video latent hashes before comparing actions. This pilot
        # recomputes the same video; the final bank reuses its actual cache.
        for name, field in masks.items():
            conn.send(dict(request, action_video_field=field, action_video_audit=True, want_video=True))
            result = conn.recv()
            if "error" in result:
                raise RuntimeError(result["error"])
            replies[name] = result
            rows[name] = evaluate_action(result["action"], plate, stove)
        if len({r["video_latents_sha256"] for r in replies.values()}) != 1:
            raise ValueError("Generated videos differed during fixed-state attention screening.")
    actor_sha = replies["J_current"]["video_latents_sha256"]
    extra = {"video_level_4cm": level_route_candidate(request, env, plate, stove)} if level else {}
    if include_video:
        more, extra_replies = imaging_screen(request, conn, env, data, names, extra)
        rows.update(more)
        replies.update(extra_replies)
    both_pads = bool(data["left_pad_contact"][-1] and data["right_pad_contact"][-1])
    if level:
        height = float(plate[2] - data["obj_pos"][0][names.index("plate_1")][2])
        for name, reply in replies.items():
            rows[name].update(level_carry_cost(reply["action"], plate, stove, height, both_pads))
        chosen = min(rows, key=lambda name: rows[name]["level_cost"])
    else:
        chosen = choose(rows, both_pads)
    result = replies[chosen]
    if chosen.startswith("video_"):
        spec = request["local_guidance"]
        used = (extra[chosen] if chosen in extra else imaging_candidates(request)[chosen])["inject"][
            "terms"
        ]
        result["guidance"] = dict(
            arm="Z" if level else "V",
            phase="carry",
            model_passes=1,
            plate_uv=spec["plate_uv"],
            stove_uv=spec["stove_uv"],
            motion_applied=False,
            planned_corridor=chosen == "video_secure_route",
        )
        result["guidance_fields"] = {t["word"]: t["field"] for t in used}
        result["guidance_fields"].setdefault("stove", np.zeros((3, 7, 14), np.float32))
    result["guidance"].update(
        transport_bank=True,
        bank_selected=chosen,
        bank_candidates=rows,
        bank_distinct_chunks=len({r["action"].tobytes() for r in replies.values()}),
        actor_bank_shared_video_cache=same_cache,
        actor_only_video_sha256=actor_sha,
        video_arms=list(more) if include_video else [],
        bank_video_sha256=result["video_latents_sha256"],
    )
    if level:
        result["guidance"]["execution_prefix"] = 4
    result.pop("action_bank", None)
    if not request["want_video"]:
        result.pop("video", None)
        result.pop("guidance_fields", None)
    return result


def _run_transport_search(request, conn, env, data, names, first_probe, include_video, level=False):
    i = names.index("plate_1")
    height = data["obj_pos"][-1][i][2] - data["obj_pos"][0][i][2]
    if height < 0.03 or not (data["left_contact"][-1] or data["right_contact"][-1]):
        return run_j(request, conn, first_probe)
    sim = env.env.sim
    table = sim.model.geom_name2id("table_collision")
    plate_geoms = {sim.model.geom_name2id(n) for n in env.env.objects_dict["plate_1"].contact_geoms}
    for contact in sim.data.contact[: sim.data.ncon]:
        a, b = int(contact.geom1), int(contact.geom2)
        if (a == table and b in plate_geoms) or (b == table and a in plate_geoms):
            return run_j(request, conn, first_probe)
    if first_probe:
        run_j(request, conn, True)
    return screen(
        request, conn, env, data, names, same_cache=True, include_video=include_video, level=level
    )


def run_u(request, conn, env, data, names, step, first_probe):
    return _run_transport_search(request, conn, env, data, names, first_probe, include_video=False)


def run_v(request, conn, env, data, names, step, first_probe):
    return _run_transport_search(request, conn, env, data, names, first_probe, include_video=True)


def run_z(request, conn, env, data, names, step, first_probe):
    return _run_transport_search(
        request, conn, env, data, names, first_probe, include_video=True, level=True
    )
