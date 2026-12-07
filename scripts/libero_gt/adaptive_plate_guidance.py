"""Plate acquisition and transport using current segmentation and predicted video motion."""

import time

import cv2
import numpy as np

from local_guidance import cell, motion_centers, track_plate


def guidance_phase(left_contact, right_contact, plate_z_rise_m, stove_xy_distance_m):
    """Use current physical measurements only. A moved bowl cannot trigger carry."""
    touching = left_contact or right_contact
    if touching and plate_z_rise_m >= 0.03:
        return "place" if stove_xy_distance_m <= 0.07 else "carry"
    return "secure" if touching else "acquire"


def make_simulator_guidance(env, data, names, arm, step, plate_uv, stove_uv, previous_phase):
    """Build one request from the current restored environment and past/current telemetry."""
    from lp_common import camera_params, project_world_to_model, raw_to_model_labels, segmentation_labels

    profiles = {"P": "segmented", "R": "rim"}
    if arm not in profiles:
        raise ValueError(f"Unknown adaptive intervention {arm!r}")
    plate_idx = names.index("plate_1")
    xyz = np.asarray(data["obj_pos"][-1][plate_idx])
    initial_z = data["obj_pos"][0][plate_idx][2]
    dist = np.linalg.norm(xyz[:2] - np.asarray(data["stove_site_xyz"][-1])[:2])
    phase = guidance_phase(
        bool(data["left_contact"][-1]), bool(data["right_contact"][-1]), xyz[2] - initial_z, dist
    )
    spec = dict(arm="adaptive", profile=profiles[arm], phase=phase, plate_uv=plate_uv, stove_uv=stove_uv)
    sim = env.env.sim
    for camera, prefix in (("agentview", ""), ("robot0_eye_in_hand", "wrist_")):
        raw, owners = segmentation_labels(env, camera=camera)
        ids = raw_to_model_labels(raw)
        spec[prefix + "plate_mask"] = ids == owners.index("plate_1")
        spec[prefix + "bowl_mask"] = ids == owners.index("akita_black_bowl_1")
        camera_info = camera_params(sim, camera=camera)
        u, v, depth, _ = project_world_to_model(camera_info, np.asarray(data["eef_xyz"][-1]))
        spec[prefix + "eef_uv"] = [float(u[0]), float(v[0])] if depth[0] > 0 else None
    return spec


def _surface(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.shape != (224, 224):
        raise ValueError("Expected a 224x224 mask aligned to one model camera.")
    return mask if np.count_nonzero(mask) >= 30 else np.zeros_like(mask)


def _weights(mask):
    """Gaussian smoothing and exact average over native 32x32 query cells."""
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 8, borderType=cv2.BORDER_CONSTANT)
    weights = blurred.reshape(7, 32, 7, 32).mean(axis=(1, 3))
    maximum = float(weights.max())
    return weights / maximum if maximum > 1e-6 else weights


def _near_rim(mask, hand_uv):
    """Visible outer contour arc nearest the hand's image-plane projection."""
    if mask.sum() < 30 or hand_uv is None or not np.isfinite(hand_uv).all():
        return mask, None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask, None
    contour = max(contours, key=cv2.contourArea)[:, 0, :]
    nearest = contour[np.argmin(np.linalg.norm(contour - np.asarray(hand_uv), axis=1))]
    yy, xx = np.indices(mask.shape)
    # Use a 13px neighborhood of a visible external edge. The patch's center
    # can differ from the body center even if both lie in one 32px query cell.
    patch = mask * ((xx - nearest[0]) ** 2 + (yy - nearest[1]) ** 2 <= 13**2)
    return (patch, nearest.tolist()) if patch.sum() >= 10 else (mask, None)


def _translate(mask, delta):
    matrix = np.float32([[1, 0, delta[0]], [0, 1, delta[1]]])
    return cv2.warpAffine(mask.astype(np.float32), matrix, (224, 224), flags=cv2.INTER_LINEAR)


def _site_weight(uv):
    if cell(uv) is None:
        return np.zeros((7, 7), np.float32)
    yy, xx = np.indices((224, 224), dtype=np.float32)
    return _weights(np.exp(-((xx - uv[0]) ** 2 + (yy - uv[1]) ** 2) / (2 * 22.0**2)))


def fields(spec, shifts=None):
    """Return two independent logit maps; the bowl has no text key in this instruction."""
    phase = spec["phase"]
    gains = {
        "acquire": (3.0, 6.0, 5.0, 0.0),
        "secure": (2.0, 5.0, 4.0, 0.0),
        "carry": (1.0, 3.0, 2.0, 4.0),
        "place": (0.5, 2.0, 1.0, 5.0),
    }
    if phase not in gains or spec["profile"] not in ("segmented", "rim"):
        raise ValueError("Unknown grasp profile or phase.")
    global_gain, local_gain, distractor_penalty, stove_gain = gains[phase]
    plate = np.full((3, 7, 14), global_gain, np.float32)
    stove = np.zeros_like(plate)
    metadata = {}
    for i, prefix in enumerate(("", "wrist_")):
        mask = _surface(spec[prefix + "plate_mask"])
        bowl = _surface(spec[prefix + "bowl_mask"])
        rim_xy = None
        region = mask
        if spec["profile"] == "rim" and phase in ("acquire", "secure"):
            region, rim_xy = _near_rim(mask, spec.get(prefix + "eef_uv"))
        camera = "external" if i == 0 else "wrist"
        metadata[camera] = dict(
            visible_plate_pixels=int(mask.sum()), visible_bowl_pixels=int(bowl.sum()), rim_uv=rim_xy
        )
        for t in range(3):
            delta = [0.0, 0.0] if shifts is None else shifts[camera][t]
            target = _weights(_translate(region, delta))
            if rim_xy is not None:
                # Retain the whole rigid object while concentrating on the near rim.
                target = 0.75 * target + 0.25 * _weights(_translate(mask, delta))
            bg = _weights(bowl)
            plate[t, :, i * 7 : (i + 1) * 7] += local_gain * target - distractor_penalty * bg * (
                1 - target
            )
    if stove_gain:
        stove[:, :, :7] = stove_gain * _site_weight(spec.get("stove_uv"))
    info = dict(
        global_gain=global_gain,
        local_gain=local_gain,
        plate_on_bowl_penalty=distractor_penalty,
        stove_local_gain=stove_gain,
        cameras=metadata,
    )
    return dict(plate=plate, stove=stove), info


def adaptive_inference(req, predict):
    spec = req["local_guidance"]
    if (
        req["mode"] != "idm"
        or req["text"].strip().casefold() != "put the plate on the stove"
        or req.get("inject")
        or req.get("cfg", 1.0) != 1.0
    ):
        raise ValueError(
            "The adaptive plate intervention requires the original plate-to-stove IDM instruction."
        )
    start = time.monotonic()
    static, details = fields(spec)

    def run(maps):
        terms = [dict(word=w, field=f) for w, f in maps.items() if np.any(f)]
        return predict(dict(req, inject={"terms": terms}, want_video=True))

    reply = run(static)
    preview = reply["video"]
    shifts = {}
    tracks = {}
    for i, (camera, prefix) in enumerate((("external", ""), ("wrist", "wrist_"))):
        mask = _surface(spec[prefix + "plate_mask"])
        yy, xx = np.where(mask)
        center = (
            spec["plate_uv"] if i == 0 else ([float(xx.mean()), float(yy.mean())] if len(xx) else None)
        )
        a, b = i * 224, (i + 1) * 224
        track = track_plate(req["rgb"][:, a:b], mask, center, preview[:, :, a:b])
        centers = motion_centers(track, center, 2.0)
        shifts[camera] = [
            (np.asarray(x) - center).tolist() if cell(x) is not None else [0.0, 0.0] for x in centers
        ]
        tracks[camera] = dict(
            center=center,
            accepted=track["accepted"],
            frame_uv=track["frame_uv"],
            raw_slot_uv=track["centers"],
            minimum_motion_px=2.0,
            accepted_slot_displacement=shifts[camera],
            fallback=track["fallback"],
        )
    dynamic, unused = fields(spec, shifts)
    maximum_change = float(np.max(np.abs(dynamic["plate"] - static["plate"])))
    # Suppress numerical variation when the 2px motion gate never fired.
    corrected = maximum_change > 1e-5
    if corrected:
        reply = run(dynamic)
    if req.get("want_guidance_preview"):
        reply["guidance_preview"] = preview
    if req.get("want_video"):
        # Maps are input logit perturbations, not post-softmax attention.
        reply["guidance_fields"] = {k: v.copy() for k, v in (dynamic if corrected else static).items()}
    else:
        reply.pop("video", None)
    reply["guidance"] = dict(
        arm=spec["arm"],
        profile=spec["profile"],
        phase=spec["phase"],
        plate_uv=spec["plate_uv"],
        stove_uv=spec["stove_uv"],
        model_passes=1 + int(corrected),
        motion_applied=corrected,
        max_motion_logit_delta=maximum_change,
        track=tracks,
        **details,
        seconds=time.monotonic() - start,
    )
    return reply
