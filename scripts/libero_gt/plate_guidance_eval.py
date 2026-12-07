"""Measure closed-loop results, stage progress, and matched outcomes in the plate guidance study."""

import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from plate_rollout_eval import first_step, paired


def consecutive(mask):
    hits = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not len(hits):
        return 0
    return int((hits[1::2] - hits[::2]).max())


def metrics(z, limit=None):
    n = int(z["n_steps"])
    t = min(n, limit) if limit is not None else n
    if not np.array_equal(z["state_steps"], np.arange(n + 1)) or not np.array_equal(
        z["action_steps"], np.arange(1, n + 1)
    ):
        raise ValueError("Misaligned simulator state and action indices.")
    if str(z["action_infer_mode"]) != "idm" or int(z["seed"]) != 42:
        raise ValueError("Unexpected seed or policy mode.")
    chunks = z["predicted_chunks"]
    replans = z["replan_steps"]
    if (
        chunks.shape != (len(replans), 32, 7)
        or not len(replans)
        or replans[0] != 0
        or not np.isfinite(chunks).all()
    ):
        raise ValueError("Incorrect IDM action chunks.")
    plans_all = [json.loads(s) for s in z["guidance_json"]]
    if len(plans_all) != len(replans):
        raise ValueError("Missing or extra guidance records.")
    lengths = np.diff(np.append(replans, n))
    for start, length, record in zip(replans, lengths, plans_all):
        expected = int(record.get("execution_prefix", 10))
        allowed = (
            (4, 10) if str(z["arm"]) == "Z" else (10, 20) if str(z["arm"]) == "D" else (10,)
        )
        if expected not in allowed or length != min(expected, n - start):
            raise ValueError("Incorrect executed prefix length for a replanning interval.")
    if "executed_prefix_lengths" in z and not np.array_equal(lengths, z["executed_prefix_lengths"]):
        raise ValueError("Stored action prefix lengths differ from actual replanning boundaries.")
    if not np.array_equal(np.concatenate([a[:m] for a, m in zip(chunks, lengths)]), z["actions"]):
        raise ValueError("Simulator actions differ from model output.")
    if (
        not np.array_equal(z["actions"][:, -1], z["gripper_command"])
        or str(z["instruction"]).strip().casefold() != "put the plate on the stove"
    ):
        raise ValueError("Unexpected gripper command or instruction.")
    if not np.array_equal(z["frame_steps"], np.unique(np.r_[np.arange(0, n + 1, 4), n])):
        raise ValueError("Camera sampling does not match step indices.")
    if float(z["control_freq_hz"]) != 20 or (
        "max_steps" in z and n != int(z["max_steps"]) and not bool(z["success"])
    ):
        raise ValueError("Unexpected controller rate or horizon.")
    plans = plans_all[: len(replans[replans < t])]
    phases = Counter(plan.get("phase", "static") for plan in plans)
    goal = z["goal"]
    if np.any(goal[:-1]) or bool(z["success"]) != bool(goal[-1]):
        raise ValueError("Goal state or termination mismatch.")
    sl = slice(0, t + 1)
    p = z["plate_xyz"][sl]
    b = z["bowl_xyz"][sl]
    target = z["stove_site_xyz"][sl]
    hand = z["eef_xyz"][sl]
    all_pos = z["obj_pos"][sl]
    names = z["obj_names"]
    if not np.array_equal(p, all_pos[:, list(names).index("plate_1")]):
        raise ValueError("Plate trajectory disagrees with object-position telemetry.")
    moved = np.linalg.norm(all_pos - all_pos[0], axis=-1) > 0.02
    first = first_step(moved.any(axis=1))
    first_objects = [] if first is None else [str(obj) for obj in names[moved[first]]]
    left = z["left_contact"][sl].astype(bool)
    right = z["right_contact"][sl].astype(bool)
    leftpad = z["left_pad_contact"][sl].astype(bool) if "left_pad_contact" in z else None
    rightpad = z["right_pad_contact"][sl].astype(bool) if "right_pad_contact" in z else None
    rise = (p[:, 2] - p[0, 2]) * 100
    xy = np.linalg.norm(p[:, :2] - target[:, :2], axis=-1) * 100
    raised = rise >= 3.0
    hold = raised & left & right
    open_cmd = z["actions"][:t, -1] < 0
    stove = z["stove_contact"][sl].astype(bool)
    # Rising and losing finger contact are separate observations. A force sensor
    # is not part of the release, so do not infer a stable grasp just from a command.
    release_obs = np.r_[False, open_cmd] & ~(left | right)
    has_lifted = np.maximum.accumulate(raised)
    returned = (~raised) & has_lifted
    d_hand_plate = np.linalg.norm(hand - p, axis=1) * 100
    hz = float(z["control_freq_hz"])
    event_contact = first_step(left | right)
    event_lift = first_step(raised)
    return dict(
        steps=t,
        success=bool(goal[t]),
        hz=hz,
        first_move_step=first,
        first_objects="|".join(first_objects),
        plate_first=first_objects == ["plate_1"],
        tie_first=len(first_objects) > 1,
        plate_move_step=first_step(moved[:, list(names).index("plate_1")]),
        first_finger_contact=event_contact,
        both_fingers_first=first_step(left & right),
        left_pad_first=None if leftpad is None else first_step(leftpad),
        right_pad_first=None if rightpad is None else first_step(rightpad),
        pad_sensors_recorded=leftpad is not None and rightpad is not None,
        both_pads_first=None if leftpad is None or rightpad is None else first_step(leftpad & rightpad),
        num_finger_contacts=int((left | right).sum()),
        num_bilateral_finger_samples=int((left & right).sum()),
        max_plate_rise_cm=float(rise.max()),
        first_plate_lift_3cm=event_lift,
        max_lift_and_both_fingers_samples=consecutive(hold),
        hold_5_samples=consecutive(hold) >= 5,
        first_return_below_3cm=first_step(returned),
        open_and_no_contact_after_lift=first_step(has_lifted & release_obs),
        initial_xy_goal_cm=float(xy[0]),
        min_xy_goal_cm=float(xy.min()),
        final_xy_goal_cm=float(xy[-1]),
        max_progress_to_goal_cm=float(xy[0] - xy.min()),
        first_stove_contact=first_step(stove),
        first_goal_step=first_step(goal[sl]),
        max_bowl_rise_cm=float((b[:, 2] - b[0, 2]).max() * 100),
        min_eef_to_plate_cm=float(d_hand_plate.min()),
        final_plate_rise_cm=float(rise[-1]),
        replan_count=len(plans),
        planner_phases="|".join(f"{phase}={count}" for phase, count in sorted(phases.items())),
        model_passes=sum(
            (
                0
                if plan.get("phase") == "original_J_prefix"
                else plan.get(
                    "carry_selector_model_passes", plan.get("selector_passes", plan["model_passes"])
                )
            )
            for plan in plans
        ),
        transport_attention_candidates=sum(len(plan.get("bank_candidates", {})) for plan in plans),
        elapsed_seconds=float(z["elapsed_seconds"]) if t == n else None,
    )


def summarize(group):
    if not group:
        return {}
    out = {"episodes": len(group), "actions": sum(r["steps"] for r in group)}
    indicators = {
        "success": lambda r: r["success"],
        "plate_first": lambda r: r["plate_first"],
        "finger_contact": lambda r: r["first_finger_contact"] is not None,
        "lift_3cm": lambda r: r["first_plate_lift_3cm"] is not None,
        "hold_5_samples": lambda r: r["hold_5_samples"],
        "stove_contact": lambda r: r["first_stove_contact"] is not None,
        "bilateral_pad_contact": lambda r: r["both_pads_first"] is not None,
    }
    for label, indicator in indicators.items():
        count = sum(indicator(r) for r in group)
        ci = binomtest(count, len(group)).proportion_ci(0.95, method="exact")
        out[label] = {"count": count, "exact_binomial_95": [ci.low, ci.high]}
    return out


def verify_prefix(selected, reference, switch):
    """Check executed controls, actual states, RGB samples and native action chunks through a branch."""
    with np.load(selected, allow_pickle=False) as z, np.load(reference, allow_pickle=False) as ref:
        if switch > min(int(z["n_steps"]), int(ref["n_steps"])):
            raise ValueError("Prefix exceeds one of the trajectories.")
        for field in (
            "actions",
            "obj_pos",
            "eef_xyz",
            "left_contact",
            "right_contact",
            "left_pad_contact",
            "right_pad_contact",
            "goal",
        ):
            count = switch if field == "actions" else switch + 1
            if not np.array_equal(z[field][:count], ref[field][:count]):
                raise ValueError(f"Unequal {field} in {selected} / {reference} through step {switch}.")
        for field, steps, include_switch in [
            ("frames", "frame_steps", True),
            ("predicted_chunks", "replan_steps", False),
        ]:
            left = z[steps] <= switch if include_switch else z[steps] < switch
            right = ref[steps] <= switch if include_switch else ref[steps] < switch
            if not np.array_equal(z[field][left], ref[field][right]):
                raise ValueError(f"Unequal {field} in {selected} / {reference} through step {switch}.")
        return dict(
            reference_arm=str(ref["arm"]),
            init=int(z["init_idx"]),
            matching_actions=switch,
            matching_states=switch + 1,
            matching_camera_pairs=int(np.count_nonzero(z["frame_steps"] <= switch)),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--baseline", type=Path, help="Previous full A runs for matching development states.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument(
        "--manifest",
        type=Path,
        help="Optionally summarize stage, policy, starting states and run times in a trial manifest.",
    )
    args = p.parse_args()
    outputs = [f for f in (args.out, args.csv, args.manifest) if f is not None]
    if len(set(outputs)) != len(outputs) or any(path.exists() or path.is_symlink() for path in outputs):
        p.error("Select distinct, new output files.")
    rows = []
    initial = {}

    def add(path, stage, arm, limit=None, prior=False):
        with np.load(path, allow_pickle=False) as z:
            init = int(z["init_idx"])
            if arm != str(z["arm"]) or path.name != f"init{init:02d}.npz":
                raise ValueError(f"Unmatched policy or init metadata at {path}")
            key = (stage, init)
            signature = (z["obj_pos"][0], z["eef_xyz"][0], z["frames"][0])
            if key in initial and not all(np.array_equal(x, y) for x, y in zip(signature, initial[key])):
                raise ValueError(f"Unmatched starting state or RGB for {key}")
            initial[key] = signature
            source = "measured rollout"
            if prior:
                source = "previous A trace, matched prefix" if limit else "previous full A trace"
            rows.append(dict(stage=stage, arm=arm, init=init, source=source, **metrics(z, limit)))

    for stage in (
        "screen",
        "development",
        "positive_control",
        "pickup_probe",
        "pickup_full",
        "action_probe",
        "action_full",
        "transport_probe",
        "transport_search",
        "transport_correction",
        "heldout_action",
        "heldout_integrated",
        "heldout",
    ):
        for path in sorted((args.run / stage).glob("*/init[0-9][0-9].npz")):
            add(path, stage, path.parent.name)
    if args.baseline:
        screens = [r for r in rows if r["stage"] == "screen"]
        for init in sorted({r["init"] for r in screens if r["arm"] != "A"}):
            if not any(r["arm"] == "A" and r["init"] == init for r in screens):
                limit = max(r["steps"] for r in screens if r["init"] == init)
                add(args.baseline / "A" / f"init{init:02d}.npz", "screen", "A", limit, prior=True)
        dev = [r for r in rows if r["stage"] == "development"]
        for init in sorted({r["init"] for r in dev}):
            if not any(r["arm"] == "A" and r["init"] == init for r in dev):
                add(args.baseline / "A" / f"init{init:02d}.npz", "development", "A", prior=True)
    if not rows:
        p.error("No complete episodes found.")
    prefixes = {}
    comparisons_to_check = [
        ("pickup_probe", "KG", "positive_control", "G", 90, 3),
        ("pickup_probe", "KR", "development", "R", 50, 2),
        ("action_probe", "J", "positive_control", "G", 90, 3),
        ("transport_probe", "T", "action_full", "J", 190, 3),
        ("transport_search", "U", "action_full", "J", 190, 3),
        ("transport_search", "V", "action_full", "J", 190, 3),
        ("transport_correction", "Z", "action_full", "J", 190, 3),
        ("pickup_full", "KR", "pickup_probe", "KR", 200, 2),
        ("action_full", "J", "action_probe", "J", 200, 3),
    ]
    for stage, arm, ref_stage, control, switch, init in comparisons_to_check:
        selected = args.run / stage / arm / f"init{init:02d}.npz"
        if selected.exists():
            ref = args.run / ref_stage / control / selected.name
            prefixes[f"{stage}/{arm}"] = verify_prefix(selected, ref, switch)
    for stage, arm, control in [("heldout_action", "J", "G"), ("heldout_integrated", "E", "R")]:
        for path in sorted((args.run / stage / arm).glob("init[0-9][0-9].npz")):
            ref = args.run / stage / control / path.name
            if not ref.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                records = [json.loads(record) for record in z["guidance_json"]]
                active = [
                    int(t)
                    for t, record in zip(z["replan_steps"], records)
                    if record.get("action_video_gain", 0) > 0
                ]
                switch = active[0] if active else int(z["n_steps"])
                transport = [
                    int(t)
                    for t, record in zip(z["replan_steps"], records)
                    if record.get("carry_selector", False)
                ]
                cases = [
                    record["action_video_identity_audit"]
                    for record in records
                    if "action_video_identity_audit" in record
                ]
                if len(cases) != int(bool(active)):
                    raise ValueError(f"{path} has a missing or extra native action-mask check.")
                if cases and not all(
                    cases[0][key]
                    for key in (
                        "zero_action_exact",
                        "zero_video_exact",
                        "zero_latents_exact",
                        "active_video_exact",
                        "active_latents_exact",
                    )
                ):
                    raise ValueError(f"{path} failed action-mask identity.")
            prefix = verify_prefix(path, ref, switch)
            prefix.update(
                triggered=bool(active), active_replans=len(active), transport_selector_steps=transport
            )
            prefixes[f"{stage}/{arm}/{path.stem}"] = prefix
    rows.sort(key=lambda r: (r["stage"], r["arm"], r["init"]))
    groups = {}
    comparisons = {}
    for stage in sorted({r["stage"] for r in rows}):
        arms = sorted({r["arm"] for r in rows if r["stage"] == stage})
        if stage == "heldout_integrated" and "R" in arms:
            arms.remove("R")
            arms.insert(0, "R")
        episode_map = {
            arm: {r["init"]: r for r in rows if r["stage"] == stage and r["arm"] == arm} for arm in arms
        }
        groups[stage] = {a: summarize(list(g.values())) for a, g in episode_map.items()}
        comparisons[stage] = {}
        for a, b in combinations(arms, 2):
            if not (episode_map[a].keys() & episode_map[b].keys()):
                continue
            comparison = {}
            for metric in (
                "success",
                "plate_first",
                "first_finger_contact",
                "first_plate_lift_3cm",
                "hold_5_samples",
            ):

                def event(g):
                    return {
                        k: {"success": r[metric] is not None if metric.startswith("first_") else r[metric]}
                        for k, r in g.items()
                    }

                comparison[metric] = paired(event(episode_map[a]), event(episode_map[b]))
            comparisons[stage][f"{a}_to_{b}"] = comparison
    with args.out.open("x") as f:
        json.dump(
            dict(arms=groups, paired=comparisons, matched_prefixes=prefixes, episodes=rows),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    with args.csv.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if args.manifest:
        manifest = []
        for stage, policies in groups.items():
            for arm in policies:
                cohort = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
                measured = [r for r in cohort if r["source"] == "measured rollout"]
                seconds = [r["elapsed_seconds"] for r in measured]
                manifest.append(
                    dict(
                        stage=stage,
                        policy=arm,
                        start_ids="|".join(str(r["init"]) for r in cohort),
                        newly_run=len(measured),
                        earlier_traces_reused=len(cohort) - len(measured),
                        newly_executed_actions=sum(r["steps"] for r in measured),
                        goal_true_by_end=sum(r["success"] for r in cohort),
                        minimum_new_wall_seconds=min(seconds) if seconds else None,
                        maximum_new_wall_seconds=max(seconds) if seconds else None,
                    )
                )
        with args.manifest.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(manifest)


if __name__ == "__main__":
    main()
