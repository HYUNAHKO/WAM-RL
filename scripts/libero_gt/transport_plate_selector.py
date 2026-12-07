"""T changes only which native J sample is executed while the target plate is physically lifted."""

import numpy as np

from action_video_guidance import run_j
from adaptive_plate_selector import METERS_PER_ACTION_UNIT, SEEDS, current_geometry, generated_motion


def make_e_request(request, env, data, names, step, plate_uv, stove_uv):
    """Compose the published R approach, J post-contact action mask, and T carry trigger."""
    from action_video_guidance import make_j_request
    from adaptive_plate_guidance import make_simulator_guidance

    if any(data["left_contact"]) or any(data["right_contact"]):
        return make_j_request(request, env, data, names, step, plate_uv, stove_uv)
    spec = make_simulator_guidance(env, data, names, "R", step, plate_uv, stove_uv, None)
    return dict(request, local_guidance=spec), dict(
        arm="E", phase="prefix_R", plate_uv=plate_uv, stove_uv=stove_uv, model_passes=1
    )


def carry_score(action, plate, stove, plate_uv, stove_uv, visual_plate, visual_hand):
    close = np.asarray(action[:10, -1]) > 0
    delta = METERS_PER_ACTION_UNIT * np.clip(action[:10, :3], -1.0, 1.0).sum(axis=0)
    xy_before = float(np.linalg.norm(plate[:2] - stove[:2]))
    xy_after = float(np.linalg.norm(plate[:2] + delta[:2] - stove[:2]))
    near = xy_before <= 0.07
    slip = None
    if visual_plate is not None and visual_hand is not None:
        slip = float(np.linalg.norm(visual_plate - visual_hand))
    optical_progress = None
    if visual_plate is not None and plate_uv is not None and stove_uv is not None:
        direction = np.asarray(stove_uv) - plate_uv
        optical_progress = float(np.dot(visual_plate, direction) / max(1e-6, np.linalg.norm(direction)))
    # The 3D displacement estimate assumes the gripper retains the plate.
    # Near the cook site, remove the preference for closing; use only existing
    # sampled release/placement actions. No action component is ever rewritten.
    retention_cost = (
        0.0 if near else 0.18 * (1 - float(close.mean())) + 0.04 * (1 - float(close[:3].mean()))
    )
    height_cost = 0.0 if near else 0.95 * max(0.0, float(-delta[2]) - 0.005)
    slip_cost = 0.0 if slip is None or near else 0.0025 * min(slip, 15.0)
    optical_cost = 0.0 if optical_progress is None else -0.0015 * np.clip(optical_progress, -12.0, 12.0)
    score = retention_cost + height_cost + (xy_after - xy_before) + slip_cost + optical_cost
    return dict(
        cost=float(score),
        near_cook_region=near,
        closed_first_10=close.astype(int).tolist(),
        predicted_hand_delta_m=delta.tolist(),
        initial_cook_distance_m=xy_before,
        geometry_predicted_cook_distance_m=xy_after,
        predicted_plate_flow_px=None if visual_plate is None else visual_plate.tolist(),
        predicted_hand_flow_px=None if visual_hand is None else visual_hand.tolist(),
        visual_plate_hand_slip_px=slip,
        optical_progress_toward_stove_px=optical_progress,
    )


def current_hand_patch(env, pads):
    from lp_common import camera_params, project_world_to_model, raw_to_model_labels, segmentation_labels

    raw, owners = segmentation_labels(env, camera="agentview")
    robot = raw_to_model_labels(raw) == owners.index("robot")
    u, v, _, visible = project_world_to_model(camera_params(env.env.sim), pads.mean(0))
    if not visible[0]:
        return np.zeros_like(robot), None
    x, y = float(u[0]), float(v[0])
    yy, xx = np.indices(robot.shape)
    return robot & ((xx - x) ** 2 + (yy - y) ** 2 <= 24**2), [x, y]


def run_t(request, conn, env, data, names, step, first_probe):
    i = names.index("plate_1")
    plate = np.asarray(data["obj_pos"][-1][i])
    moving = plate[2] - data["obj_pos"][0][i][2] >= 0.03 and (
        data["left_contact"][-1] or data["right_contact"][-1]
    )
    if not moving:
        reply = run_j(request, conn, first_probe)
        # Before first contact J's W prefix supplies its own client-side metadata.
        if "guidance" in reply:
            reply["guidance"].update(carry_selector=False, carry_selected_seed=42)
        return reply
    if "action_video_field" not in request:
        raise ValueError("A lifted-plate T intervention requires the native J action-to-video map.")
    spec = request["local_guidance"]
    geometry = current_geometry(env)
    hand_mask, hand_uv = current_hand_patch(env, geometry["pads"])
    stove = np.asarray(data["stove_site_xyz"][-1])
    candidates = []
    all_actions = []
    best = None
    passes = 0
    for seed in SEEDS:
        reply = run_j(dict(request, seed=seed, want_video=True), conn, first_probe and seed == 42)
        preview = reply["video"]
        plate_move = generated_motion(request["rgb"], spec["plate_mask"], preview, spec["plate_uv"])
        hand_move = generated_motion(request["rgb"], hand_mask, preview, hand_uv)
        score = carry_score(
            reply["action"], plate, stove, spec["plate_uv"], spec["stove_uv"], plate_move, hand_move
        )
        candidates.append(dict(seed=seed, **score))
        all_actions.append(reply["action"].tobytes())
        passes += reply["guidance"]["model_passes"]
        if best is None or score["cost"] < best[0]:
            best = (score["cost"], seed, reply)
    result = best[2]
    result["guidance"].update(
        carry_selector=True,
        carry_selected_seed=best[1],
        carry_selector_candidates=candidates,
        carry_selector_distinct_chunks=len(set(all_actions)),
        carry_selector_model_passes=passes,
    )
    if not request["want_video"]:
        result.pop("video", None)
        result.pop("guidance_fields", None)
    return result
