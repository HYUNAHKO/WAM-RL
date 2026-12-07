"""Compare IDM attention candidates with the physical next ten steps in the development case."""

import argparse
import json
from pathlib import Path

import numpy as np


def goal_distance(trace):
    return np.linalg.norm(trace["plate_xyz"][:, :2] - trace["stove_site_xyz"][:, :2], axis=1)


def physical_interval(trace, start, end):
    plate = trace["plate_xyz"]
    delta = plate[end] - plate[start]
    z = plate[:, 2] - plate[0, 2]
    distance = goal_distance(trace)
    interval = slice(start + 1, end + 1)
    fingers = trace["left_contact"] & trace["right_contact"]
    pads = trace["left_pad_contact"] & trace["right_pad_contact"]
    return {
        "steps": [start, end],
        "closed_commands": int((trace["actions"][start:end, -1] > 0).sum()),
        "physical_plate_xyz_change_cm": (100 * delta).tolist(),
        "plate_height_start_end_peak_cm": (
            100 * np.array([z[start], z[end], z[start : end + 1].max()])
        ).tolist(),
        "physical_plate_progress_toward_burner_cm": float(100 * (distance[start] - distance[end])),
        "both_fingers_above_3cm_states": int((fingers & (z >= 0.03))[interval].sum()),
        "both_pads_above_3cm_states": int((pads & (z >= 0.03))[interval].sum()),
        "burner_contact": bool(trace["stove_contact"][interval].any()),
        "official_goal": bool(trace["goal"][interval].any()),
    }


def summarize_trace(trace, reference):
    end = len(trace["actions"])
    stem = (
        "actions",
        "predicted_chunks",
        "obj_pos",
        "eef_xyz",
        "frames",
        "left_contact",
        "right_contact",
    )
    lengths = (190, 19, 191, 191, sum(trace["frame_steps"] <= 190), 191, 191)
    prefix = {k: bool(np.array_equal(trace[k][:n], reference[k][:n])) for k, n in zip(stem, lengths)}
    if not all(prefix.values()):
        raise ValueError(f"J prefix mismatch: {prefix}")
    info = {
        "physical_190_step_prefix_equal_to_J": prefix,
        "episode": physical_interval(trace, 0, end),
        "first_airborne_replan": physical_interval(trace, 190, 200),
        "final_goal_distance_cm": float(100 * goal_distance(trace)[-1]),
        "min_goal_distance_cm": float(100 * goal_distance(trace).min()),
        "screened_replans": [],
    }
    for step, metadata in zip(trace["replan_steps"], trace["guidance_json"]):
        row = json.loads(metadata)
        if not row.get("transport_bank"):
            continue
        step = int(step)
        selected = row["bank_selected"]
        candidates = row["bank_candidates"]
        prefix_length = min(int(row.get("execution_prefix", 10)), end - step)
        actual = physical_interval(trace, step, step + prefix_length)
        if sum(candidates[selected]["close_first_10"][:prefix_length]) != actual["closed_commands"]:
            raise ValueError(f"Selected native gripper trace mismatch at {step}.")
        summaries = {}
        for name, candidate in candidates.items():
            margin = np.asarray(candidate["continuous_close_margin_first10"])
            if not np.array_equal(margin > 0, candidate["close_first_10"]):
                raise ValueError(f"Continuous signal/sign threshold mismatch at {step} {name}.")
            summaries[name] = {
                "closed_commands_of_10": candidate["close_count"],
                "closed_commands_of_32": candidate["closed_all_32"],
                "native_first10_gripper_margin_min_max": [float(margin.min()), float(margin.max())],
                "projected_hand_progress_toward_burner_cm": 100 * candidate["predicted_progress_m"],
            }
            if "level_cost" in candidate:
                summaries[name]["four_action_score"] = {
                    key: candidate[key]
                    for key in (
                        "level_cost",
                        "closed_prefix",
                        "projected_progress_cm",
                        "projected_end_height_cm",
                        "angular_command_mean",
                    )
                }
        info["screened_replans"].append(
            dict(
                step=step,
                selected=selected,
                candidate_count=len(candidates),
                distinct_native_chunks=row["bank_distinct_chunks"],
                shared_actor_video_cache=row["actor_bank_shared_video_cache"],
                actor_video_sha256=row["actor_only_video_sha256"],
                selected_video_sha256=row["bank_video_sha256"],
                candidates=summaries,
                subsequent_physics=actual,
            )
        )
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study-run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--level-correction", action="store_true", help="Compare J, V and four-step Z.")
    args = cli.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    experiments = {
        "J": "action_full/J/init03.npz",
        "T": "transport_probe/T/init03.npz",
        "U": "transport_search/U/init03.npz",
        "V": "transport_search/V/init03.npz",
    }
    if args.level_correction:
        experiments = {
            "J": experiments["J"],
            "V": experiments["V"],
            "Z": "transport_correction/Z/init03.npz",
        }
    report = {
        "purpose": "Development init 3 only. All controllers execute the selected model chunk unchanged.",
        "measurement": (
            "Projected progress estimates hand translation, calibrated on development actions. Physical "
            "progress measures the plate-body XY distance to the cook-region site in subsequent simulator states. "
            "Positive values mean closer. The gripper's official native sign threshold is zero, positive closes. "
            "The first 190 executed actions and initial state through observation 190 are common to all arms."
        ),
        "episodes": {},
    }
    with np.load(args.study_run / experiments["J"], allow_pickle=False) as reference:
        for name, relative in experiments.items():
            with np.load(args.study_run / relative, allow_pickle=False) as trace:
                report["episodes"][name] = summarize_trace(trace, reference)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
