"""Count motion-corrected plans and compare the chosen pilot to the next real observation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def summarize(paths):
    counts = Counter()
    phases = Counter()
    stats = {
        camera: {
            "slots": 0,
            "reliable_slots": 0,
            "active_plans": 0,
            "visible_next_pairs": 0,
            "error": [],
            "persistence": [],
        }
        for camera in ("external", "wrist")
    }
    examples = []
    for path in paths:
        with np.load(path, allow_pickle=False) as episode:
            plans = [json.loads(v) for v in episode["guidance_json"]]
            steps = episode["replan_steps"]
            plate = episode["plate_xyz"]
        for j, p in enumerate(plans):
            if "track" not in p:
                continue
            counts["plans"] += 1
            phases[p["phase"]] += 1
            counts["recomputed_idm_after_motion"] += int(p["motion_applied"])
            active = []
            for camera, s in stats.items():
                track = p["track"][camera]
                s["slots"] += 2
                for ix in ((1, 2, 3, 4), (5, 6, 7, 8)):
                    s["reliable_slots"] += int(sum(track["accepted"][i] for i in ix) >= 3)
                if any(np.linalg.norm(v) >= 2 for v in track["accepted_slot_displacement"]):
                    s["active_plans"] += 1
                    active.append(camera)
                if (
                    j + 1 >= len(plans)
                    or int(steps[j + 1]) - int(steps[j]) != 10
                    or "track" not in plans[j + 1]
                ):
                    continue
                current = track["center"]
                following = plans[j + 1]["track"][camera]["center"]
                if (
                    current is None
                    or following is None
                    or not (track["accepted"][2] and track["accepted"][3])
                ):
                    continue
                predicted = (np.asarray(track["frame_uv"][2]) + track["frame_uv"][3]) * 0.5
                s["visible_next_pairs"] += 1
                s["error"].append(float(np.linalg.norm(predicted - following)))
                s["persistence"].append(float(np.linalg.norm(np.asarray(current) - following)))
            if p["motion_applied"]:
                counts["active_" + ("_".join(active) or "none")] += 1
                if j + 1 < len(plans):
                    motion = float(np.linalg.norm(plate[steps[j + 1]] - plate[steps[j]]) * 100)
                    counts["active_followed_by_2cm_plate_motion"] += int(motion >= 2.0)
                    examples.append(
                        dict(
                            init=int(path.stem[4:]),
                            step=int(steps[j]),
                            phase=p["phase"],
                            cameras=active,
                            real_next_plate_displacement_cm=motion,
                        )
                    )
    for s in stats.values():
        errors = s.pop("error")
        fixed = s.pop("persistence")
        s["median_forecast_error_px"] = float(np.median(errors)) if errors else None
        s["median_fixed_error_px"] = float(np.median(fixed)) if fixed else None
        s["forecast_closer_than_fixed"] = int((np.asarray(errors) < np.asarray(fixed)).sum())
    return dict(
        episodes=len(paths),
        counts=dict(counts),
        phases=dict(phases),
        cameras=stats,
        active_plans=examples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    result = {
        "measurement": "Motion reweights a tracked current plate surface in the two camera views (2px minimum). Only the chosen R-style pilot before correction has continuous tracking telemetry. Wrist coordinates refer to the currently visible mask's centroid and may change when the camera moves or the target becomes occluded. The next real position is diagnostic only. Forecast at action 10 interpolates frames at actions 8/12."
    }
    for stage, arm in (
        ("development", "P"),
        ("development", "R"),
        ("development", "H"),
        ("heldout", "R"),
    ):
        paths = sorted((args.study / stage / arm).glob("init*.npz"))
        expected = 5 if stage == "heldout" else 2
        if len(paths) != expected:
            raise ValueError(
                f"Expected {expected} completed episodes for {stage}/{arm}, found {len(paths)}."
            )
        result[f"{stage}_{arm}"] = summarize(paths)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
