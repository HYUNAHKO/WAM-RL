"""F: preserve the ordinary reach; steer native attention at measured entry/grasp/carry states."""

import numpy as np

from action_video_guidance import make_j_request
from adaptive_plate_guidance import guidance_phase
from dual_pad_guidance import make_dual_pad_request
from query_attention_search import objective_parameters, spatial_basis

# Historical development J3 state 276, immediately before the first actual
# one-finger edge contact tipped the plate. No demonstration actions are used.
FLAT_ENTRY_PADS = np.array(
    [[-0.0466658753, 0.0678370530, 0.0334493107], [0.0383840576, 0.0569203490, 0.0286982958]]
)


def geometry_stage(height, tilt, supported, touch, pair_distance, goal_distance):
    if touch and not supported and height >= 0.03:
        return "place" if goal_distance < 0.07 else "carry"
    if not touch and pair_distance > 0.065:
        return "reach"
    if tilt < 13 and supported:
        return "wedge"
    return "secure" if touch or pair_distance < 0.05 else "reach"


def make_f_request(request, env, data, names, step, plate_uv, stove_uv):
    dual, info = make_dual_pad_request(request, env, data, names, step, plate_uv, stove_uv)
    sim = env.env.sim
    obj = env.env.objects_dict["plate_1"]
    idx = env.env.obj_body_id["plate_1"]
    orientation = sim.data.body_xmat[idx].reshape(3, 3)
    normal = orientation[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
    table = sim.model.geom_name2id("table_collision")
    geoms = {sim.model.geom_name2id(k) for k in obj.contact_geoms}
    supported = any(
        (x.geom1 == table and x.geom2 in geoms) or (x.geom2 == table and x.geom1 in geoms)
        for x in sim.data.contact[: sim.data.ncon]
    )
    touch = bool(data["left_contact"][-1] or data["right_contact"][-1])
    stage = geometry_stage(
        info["current_height_m"],
        tilt,
        supported,
        touch,
        info["current_target_error_m"],
        info["current_goal_distance_m"],
    )
    info = dict(
        info, arm="F", phase=stage, plate_tilt_deg=tilt, on_table=bool(supported), finger_contact=touch
    )
    target = np.asarray(info["target_pair_world_m"])
    if stage == "wedge":
        angle = np.deg2rad(info["reference_rotation_deg"])
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        plate = dual["_dual_geometry"]["plate"]
        target = FLAT_ENTRY_PADS @ rot.T @ orientation.T + plate
        # The first edge contact occurred while descending from the measured
        # approach pose. Aim at the right pad's rim-adjacent contact height.
        target[:, 2] -= 0.006
        info["target_pair_world_m"] = target.tolist()
    if stage in ("carry", "place"):
        base, _ = make_j_request(request, env, data, names, step, plate_uv, stove_uv)
    else:
        spec = dual["_dual_spec"]
        spec["phase"] = guidance_phase(
            data["left_contact"][-1],
            data["right_contact"][-1],
            info["current_height_m"],
            info["current_goal_distance_m"],
        )
        base = dict(request, local_guidance=spec)
    base["_f_info"] = info
    return base, info


def run_f(request, conn, env, data, names, step):
    from adaptive_transport_bank import attention_candidates, run_v

    info = dict(request["_f_info"])
    req = {k: v for k, v in request.items() if k != "_f_info"}
    orig_want = req.get("want_video", False)
    stage = info["phase"]
    if stage == "reach":
        conn.send(req)
        result = conn.recv()
        if "error" in result:
            raise RuntimeError(result["error"])
        result["guidance"].update(info, optimized=False, source="native_R", optimizer_requests=0)
        return result
    # Obtain the original candidate and its exact generated clip. In carry this
    # includes all original V options, including video_secure and its route.
    req["want_video"] = True
    if stage in ("carry", "place"):
        ordinary = run_v(req, conn, env, data, names, step, False)
        chosen = ordinary["guidance"].get("bank_selected", "J_current")
        if chosen.startswith("video_"):
            field = req["action_video_field"]
        else:
            options = attention_candidates(req, env, data)
            field = options[chosen]
        source = "native_V/" + chosen
    else:
        conn.send(req)
        ordinary = conn.recv()
        if "error" in ordinary:
            raise RuntimeError(ordinary["error"])
        field = np.zeros((3, 7, 14), np.float32)
        source = "native_R"
    maps = ordinary["guidance_fields"]
    p = objective_parameters(data, names, info)
    target_pair = np.asarray(info["target_pair_world_m"])
    actual_pair = np.asarray(info["current_pair_world_m"])
    axis = actual_pair[1] - actual_pair[0]
    aim = target_pair[1] - target_pair[0]
    rotation = np.cross(axis / max(np.linalg.norm(axis), 1e-8), aim / max(np.linalg.norm(aim), 1e-8))
    p["desired_rotation_rad"] = (
        rotation * min(1.0, 0.25 / max(np.linalg.norm(rotation), 1e-8))
        if stage in ("wedge", "secure")
        else np.zeros(3)
    ).tolist()
    p["desired_closing"] = stage in ("secure", "carry") or (
        stage == "place" and info["current_height_m"] > 0.055
    )
    basis = spatial_basis(env, data, names, info)
    opt = {k: v for k, v in req.items() if k not in ("local_guidance", "action_video_bank", "inject")}
    opt.update(
        inject=dict(terms=[dict(word=k, field=v) for k, v in maps.items() if np.any(v)]),
        action_video_field=field,
        action_video_audit=True,
        want_video=False,
        attention_optimization=dict(basis=basis, physical=p, rounds=2),
    )
    conn.send(opt)
    result = conn.recv()
    if "error" in result:
        raise RuntimeError(result["error"])
    bank = result["action_bank"]
    anchor = bank["gradient_anchor"]["action"]
    if not np.array_equal(anchor, result["action"]):
        raise ValueError("Native gradient anchor differs from the same-mask forward.")
    # A finite zero mask in PyTorch may select a different kernel than the
    # native boolean R mask. Never accept a candidate on an unchecked anchor:
    # capture/report its physical continuous movements relative to true R as well.
    anchor_difference = float(np.max(np.abs(anchor[:, :6] - ordinary["action"][:, :6])))
    optimized = bank["gradient_optimized"]["action"]
    audit = result["action_video_audit"]["optimization"]
    baseline_closes = int((ordinary["action"][:10, -1] > 0).sum())
    optimized_closes = int((optimized[:10, -1] > 0).sum())
    retained = bool(audit["objective_before"] - audit["objective_after"] > 0.002)
    anchor_equal = bool(np.array_equal(anchor, ordinary["action"]))
    video_sha = ordinary["guidance"].get("bank_video_sha256")
    if not anchor_equal or (video_sha is not None and video_sha != result["video_latents_sha256"]):
        retained = False
    if p["desired_closing"] and optimized_closes < baseline_closes:
        retained = False
    if np.array_equal(anchor, optimized):
        retained = False
    if retained:
        ordinary["action"] = optimized
    ordinary["guidance"].update(
        info,
        optimized=retained,
        source=source,
        attention_optimization=audit,
        original_first10_close=baseline_closes,
        optimized_first10_close=optimized_closes,
        native_float_anchor_max_delta=anchor_difference,
        native_anchor_all_32_equal=anchor_equal,
        optimizer_requests=1,
        local_physical_objective=p,
        gradient_video_sha256=result["video_latents_sha256"],
        execution_prefix=10,
    )
    if not orig_want:
        ordinary.pop("video", None)
        ordinary.pop("guidance_fields", None)
    return ordinary
