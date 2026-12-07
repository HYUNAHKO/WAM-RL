"""Development-only contact-triggered native pickup prompt and verb attention."""

import numpy as np

from adaptive_plate_guidance import (
    _near_rim,
    _site_weight,
    _surface,
    _weights,
    fields,
    make_simulator_guidance,
)
from adaptive_plate_selector import current_geometry


PICKUP_PROMPT = "pick up the plate and place it on the stove"
ORIGINAL_PROMPT = "Put the plate on the stove"


def pickup_phase(data, names, arm):
    if arm not in ("KG", "KR"):
        raise ValueError("The contact-triggered pickup probe uses KG (W prefix) or KR (R prefix).")
    i = names.index("plate_1")
    xyz = np.asarray(data["obj_pos"])[:, i]
    touched = np.asarray(data["left_contact"]) | np.asarray(data["right_contact"])
    if np.any(touched & (xyz[:, 2] - xyz[0, 2] >= 0.03)):
        return "place"
    if np.any(touched):
        return "pickup"
    return "prefix_W" if arm == "KG" else "prefix_R"


def verb_field(spec, pad_uv):
    """Place a moderate local verb bias on currently observed finger pads and the near plate rim."""
    field = np.zeros((3, 7, 14), np.float32)
    for v, (cam, prefix) in enumerate((("external", ""), ("wrist", "wrist_"))):
        mask = _surface(spec[prefix + "plate_mask"])
        rim, _ = _near_rim(mask, spec.get(prefix + "eef_uv"))
        near_rim = _weights(rim)
        valid = [p for p in pad_uv[cam] if p is not None]
        pads = (
            np.maximum.reduce([_site_weight(p) for p in valid])
            if valid
            else np.zeros((7, 7), np.float32)
        )
        field[:, :, v * 7 : (v + 1) * 7] = 2.5 * np.maximum(pads, 0.75 * near_rim)
    return field


def make_pickup_request(request, env, data, names, step, arm, plate_uv, stove_uv):
    from lp_common import camera_params, project_world_to_model

    if request["text"] != ORIGINAL_PROMPT or request["mode"] != "idm":
        raise ValueError("The changed BDDL remains the original plate-to-stove IDM task.")
    req = dict(request)
    phase = pickup_phase(data, names, arm)
    info = dict(
        arm=arm,
        phase=phase,
        plate_uv=plate_uv,
        stove_uv=stove_uv,
        model_prompt=ORIGINAL_PROMPT,
        perturbation_words=["plate"],
        model_passes=1,
    )
    if phase == "prefix_W":
        req["inject"] = dict(words="plate", amp=2, spatial=3, uv=plate_uv, radius=1)
        info.update(global_amp=2.0, spatial=3.0)
        return req, info
    spec = make_simulator_guidance(env, data, names, "R", step, plate_uv, stove_uv, None)
    if phase in ("prefix_R", "place"):
        if phase == "place":
            i = names.index("plate_1")
            target = np.asarray(data["stove_site_xyz"][-1])[:2]
            plate = np.asarray(data["obj_pos"][-1][i])[:2]
            spec["phase"] = "place" if np.linalg.norm(plate - target) <= 0.07 else "carry"
            info["perturbation_words"] = ["plate", "stove"]
        req["local_guidance"] = spec
        return req, info

    # Hold the R contact-phase gains while explicitly attempting acquisition.
    # Future simulator states, a scripted gripper command and a reward override
    # are never inputs. Normal IDM chooses all 32 actions including closure.
    spec["phase"] = "secure"
    maps, details = fields(spec)
    geometry = current_geometry(env)
    pad_uv = {}
    for camera, key in (("agentview", "external"), ("robot0_eye_in_hand", "wrist")):
        u, v, _, visible = project_world_to_model(
            camera_params(env.env.sim, camera=camera), geometry["pads"]
        )
        pad_uv[key] = [
            [float(x), float(y)] if is_visible else None for x, y, is_visible in zip(u, v, visible)
        ]
    verb = verb_field(spec, pad_uv)
    req["text"] = PICKUP_PROMPT
    req["inject"] = {
        "terms": [dict(word="plate", field=maps["plate"]), dict(word="pick up", field=verb)]
    }
    info.update(
        model_prompt=PICKUP_PROMPT,
        perturbation_words=["plate", "pick up"],
        verb_gain=2.5,
        verb_bias_min=float(verb.min()),
        verb_bias_max=float(verb.max()),
        pad_uv=pad_uv,
        plate_global_gain=details["global_gain"],
        plate_local_gain=details["local_gain"],
        current_contact=bool(data["left_contact"][-1] or data["right_contact"][-1]),
    )
    return req, info
