"""Select complete native plans after a physically observed airborne bottle grasp."""

import numpy as np

from adaptive_plate_guidance import _site_weight
from adaptive_plate_selector import METERS_PER_ACTION_UNIT
from lp_common import camera_params, project_world_to_model


def other_contacts(core, bottle_geoms, hand_geoms):
    for c in core.sim.data.contact[: core.sim.data.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        if a in bottle_geoms and b not in bottle_geoms and b not in hand_geoms:
            return True
        if b in bottle_geoms and a not in bottle_geoms and a not in hand_geoms:
            return True
    return False


def destination_fields(core, bottle, plate, pads):
    fields = {word: np.zeros((3, 7, 14), dtype=np.float32) for word in ("wine bottle", "plate")}
    action = np.zeros((3, 7, 14), dtype=np.float32)
    delta = plate[:2] - bottle[:2]
    route = np.r_[delta * min(0.075 / max(np.linalg.norm(delta), 1e-9), 1.0), 0.0]
    for i, camera in enumerate(("agentview", "robot0_eye_in_hand")):
        cam = camera_params(core.sim, camera=camera)

        def field(xyz):
            u, v, _, valid = project_world_to_model(cam, xyz)
            return _site_weight((u[0], v[0])) if valid[0] else np.zeros((7, 7), np.float32)

        sl = slice(i * 7, (i + 1) * 7)
        goal = field(plate)
        fingers = np.maximum(field(pads[0]), field(pads[1]))
        for t, mix in enumerate((0.0, 0.5, 1.0)):
            path = field(bottle + mix * route)
            fields["wine bottle"][t, :, sl] = 1.0 + 3 * path
            fields["plate"][t, :, sl] = (2, 5, 8)[t] * goal
            action[t, :, sl] = 2 * fingers + 3 * path + (1, 3, 5)[t] * goal
    return fields, action


def native_cost(actions, bottle, plate, initial_z):
    a = np.asarray(actions)
    if a.shape != (32, 7) or not np.isfinite(a).all():
        raise ValueError("Invalid native bottle action plan")
    pred = bottle + METERS_PER_ACTION_UNIT * np.cumsum(np.clip(a[:10, :3], -1.0, 1.0), axis=0)
    dist = np.linalg.norm(pred[:, :2] - plate[:2], axis=1)
    current_dist = float(np.linalg.norm(bottle[:2] - plate[:2]))
    height = pred[:, 2] - initial_z
    close = a[:10, -1] > 0
    # The first ten controls are ranked, then executed without modification.
    # Keep a closed grasp during transit and allow lowering/opening at the plate.
    score = 0.70 * dist[-1] + 0.30 * dist.mean() + 0.40 * max(0, float(height.max()) - 0.14)
    if current_dist > 0.045:
        score += 0.15 * float((~close).mean()) + 0.50 * max(0, 0.05 - float(height.min()))
    else:
        score += 0.75 * abs(float(height[-1]) - 0.015)
        if current_dist < 0.03 and bottle[2] - initial_z < 0.06:
            score += 0.08 * float(close[-3:].mean())
    return dict(
        cost=float(score),
        predicted_goal_cm=float(100 * dist[-1]),
        current_goal_cm=current_dist * 100,
        closed=int(close.sum()),
        predicted_rise_cm=float(100 * height[-1]),
    )


def choose(conn, req, core, bottle, plate, pads, initial_z):
    fields, actor = destination_fields(core, bottle, plate, pads)
    replies = []
    scores = {}
    for name, request in [
        ("plain", req),
        (
            "destination",
            dict(
                req,
                inject={"terms": [dict(word=k, field=v) for k, v in fields.items()]},
                action_video_field=actor,
            ),
        ),
    ]:
        conn.send(request)
        rep = conn.recv()
        if "error" in rep:
            raise RuntimeError(rep["error"])
        replies.append(rep)
        scores[name] = native_cost(rep["action"], bottle, plate, initial_z)
    use = scores["destination"]["cost"] < scores["plain"]["cost"]
    return replies[int(use)], dict(selected="destination" if use else "plain", candidates=scores)
