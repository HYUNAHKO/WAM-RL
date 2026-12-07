"""Evaluate paired plate-to-stove rollouts from recorded simulator states.

A row describes what the trajectory showed. Finger contact and an increase in
object height are separate observations, and neither establishes grip force.
"""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def first_step(mask):
    hit = np.flatnonzero(mask)
    return int(hit[0]) if hit.size else None


def episode(trace):
    steps = int(trace["n_steps"])
    state_steps = trace["state_steps"]
    if not np.array_equal(state_steps, np.arange(steps + 1)):
        raise ValueError("Expected the initial state and every post-action state.")
    if not np.array_equal(trace["action_steps"], np.arange(1, steps + 1)):
        raise ValueError("Action and state steps are misaligned.")
    if trace["actions"].shape != (steps, 7) or trace["gripper_command"].shape != (steps,):
        raise ValueError("Expected one seven-dimensional action and gripper command per step.")
    if not np.array_equal(trace["actions"][:, -1], trace["gripper_command"]):
        raise ValueError("Recorded gripper command differs from the executed action.")
    arm = str(trace["arm"])
    if str(trace["action_infer_mode"]) != "idm" or int(trace["seed"]) != 42:
        raise ValueError("Unexpected action mode or model noise seed.")
    replans = trace["replan_steps"]
    chunks = trace["predicted_chunks"]
    if chunks.shape != (len(replans), 32, 7) or not np.isfinite(chunks).all():
        raise ValueError("The IDM did not produce the expected action chunks.")
    executed = np.concatenate(chunks[:, :10])[:steps]
    if not np.array_equal(executed, trace["actions"]):
        raise ValueError("Recorded simulator actions differ from the model's executed prefixes.")
    plans = [json.loads(s) for s in trace["guidance_json"]]
    if len(plans) != len(replans):
        raise ValueError("Guidance records and replans are misaligned.")
    for g in plans:
        if g["arm"] != arm or g["global_amp"] != 0 or g["spatial"] != 3:
            raise ValueError("Unexpected intervention or arm.")
        if arm == "C":
            different_cell = any(g["tracking"]["changed_slots"])
            if g["model_passes"] != 1 + different_cell or g["final_reused_preview"] == different_cell:
                raise ValueError("Guidance correction and number of model passes disagree.")
        elif g["model_passes"] != 1 or not all(c == g["plate_cells"][0] for c in g["plate_cells"]):
            raise ValueError("Static guidance should use the observed plate's location at all times.")
    frame_steps = trace["frame_steps"]
    if not np.array_equal(frame_steps, np.unique(np.r_[np.arange(0, steps + 1, 4), steps])):
        raise ValueError("Four-step camera sampling or the last frame is missing.")
    if not np.array_equal(trace["replan_steps"], np.arange(0, steps, 10)):
        raise ValueError("Replans do not follow the ten-action schedule.")

    objects = [str(n) for n in trace["obj_names"]]
    pos = trace["obj_pos"]
    plate, target, hand = (trace[key] for key in ("plate_xyz", "stove_site_xyz", "eef_xyz"))
    if any(x.shape != (steps+1, 3) or not np.isfinite(x).all() for x in (plate, target, hand)):
        raise ValueError("Invalid trajectory shape or nonfinite position.")
    if (pos.shape != (steps+1, len(objects), 3) or not np.isfinite(pos).all()
            or not np.allclose(pos[:, objects.index("plate_1")], plate)):
        raise ValueError("Inconsistent plate/object positions.")
    moved = np.linalg.norm(pos-pos[0], axis=-1) > 0.02
    first = first_step(moved.any(axis=1))
    movers = [] if first is None else [objects[i] for i in np.flatnonzero(moved[first])]
    moved_plate = first_step(moved[:, objects.index("plate_1")])

    left, right, on_stove, goal = (np.asarray(trace[name], bool) for name in
                                  ("left_contact", "right_contact", "stove_contact", "goal"))
    if any(x.shape != (steps+1,) for x in (left, right, on_stove, goal)):
        raise ValueError("Expected contact and goal state for every observation.")
    success = bool(trace["success"])
    if (success != bool(goal[-1]) or np.any(goal[:-1]) or not 0 < steps <= 400
            or not success and steps != 400):
        raise ValueError("Goal or episode termination is inconsistent with the rollout protocol.")
    bowl = trace["bowl_xyz"]
    if not np.allclose(bowl, pos[:, objects.index("akita_black_bowl_1")]):
        raise ValueError("Inconsistent original bowl position.")
    bowl_rise_cm = 100 * (bowl[:,2] - bowl[0,2])
    bowl_xy_cm = 100 * np.linalg.norm(bowl[:,:2] - target[:,:2], axis=-1)
    lift_cm = 100 * (plate[:, 2] - plate[0, 2])
    xy_cm = 100 * np.linalg.norm(plate[:, :2] - target[:, :2], axis=-1)
    hand_cm = 100 * np.linalg.norm(hand-plate, axis=-1)
    lift = first_step(lift_cm >= 3)
    finger = left | right
    peak = int(lift_cm.argmax())
    # The independent thresholds below expose placement and transport progress.
    # Official BDDL goal state comes directly from the simulator's predicate.
    if success:
        outcome = "changed goal met"
    elif lift is not None:
        outcome = "plate rose at least 3 cm without meeting goal"
    elif finger.any() or moved_plate is not None:
        outcome = "finger contact or plate movement with rise below 3 cm"
    elif movers:
        outcome = "another object moved without finger contact with plate"
    else:
        outcome = "no object moved more than 2 cm and no finger contact with plate"
    return dict(
        n_steps=steps, success=success, outcome=outcome,
        replans=len(plans), model_forward_passes=sum(p["model_passes"] for p in plans),
        replans_with_changed_future_cell=sum(p["model_passes"] == 2 for p in plans),
        replans_using_tracker_fallback=sum(p.get("tracking",{}).get("fallback",False) for p in plans),
        first_move_step=first, first_movers=movers,
        # Preserve simultaneous crossings. LIBERO's published evaluator breaks
        # ties by tracking order. Also report when the plate was the unique first.
        first_move_instructed=bool(movers and movers[0] == "plate_1"),
        unique_plate_first=movers == ["plate_1"], first_plate_move_step=moved_plate,
        first_finger_plate_contact=first_step(finger),
        first_both_fingers_plate_contact=first_step(left & right),
        both_finger_contact_steps=int((left & right).sum()),
        first_plate_stove_contact=first_step(on_stove),
        first_goal_step=first_step(goal), first_lift_3cm=lift,
        bowl_max_rise_cm=float(bowl_rise_cm.max()), first_bowl_rise_3cm=first_step(bowl_rise_cm>=3),
        bowl_initial_xy_to_cook_center_cm=float(bowl_xy_cm[0]), bowl_minimum_xy_to_cook_center_cm=float(bowl_xy_cm.min()),
        bowl_final_xy_to_cook_center_cm=float(bowl_xy_cm[-1]),
        max_plate_rise_cm=float(lift_cm[peak]), max_rise_step=peak,
        final_rise_cm=float(lift_cm[-1]),
        first_return_below_3cm_after_peak=(first_step((state_steps > peak) & (lift_cm < 3))
                                          if lift is not None else None),
        first_lift_then_no_finger_contact=(first_step((state_steps > lift) & ~finger)
                                          if lift is not None else None),
        initial_xy_to_cook_center_cm=float(xy_cm[0]),
        minimum_xy_to_cook_center_cm=float(xy_cm.min()), xy_minimum_step=int(xy_cm.argmin()),
        final_xy_to_cook_center_cm=float(xy_cm[-1]), min_eef_to_plate_center_cm=float(hand_cm.min()),
        finger_plate_contact_at_end=bool(finger[-1]), stove_plate_contact_at_end=bool(on_stove[-1]),
        first_within_5cm_horizontal=first_step(xy_cm < 5),
    )


def summarize(rows):
    if not rows:
        return None
    successes = sum(row["success"] for row in rows)
    ci = binomtest(successes, len(rows)).proportion_ci(0.95, method="exact")
    return dict(episodes=len(rows), successes=successes, exact95_success_fraction=[ci.low, ci.high],
                first_plate=sum(r["first_move_instructed"] for r in rows),
                contact_plate=sum(r["first_finger_plate_contact"] is not None for r in rows),
                plate_rise_3cm=sum(r["first_lift_3cm"] is not None for r in rows),
                outcomes=dict(Counter(r["outcome"] for r in rows)))


def paired(a, b):
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    gained = sum(not a[k]["success"] and b[k]["success"] for k in common)
    lost = sum(a[k]["success"] and not b[k]["success"] for k in common)
    n = gained + lost
    test = binomtest(gained, n) if n else None
    ci = test.proportion_ci(0.95, method="exact") if test else None
    return dict(paired_inits=common, n=len(common), improved=gained, worsened=lost,
                both_failed=sum(not a[k]["success"] and not b[k]["success"] for k in common),
                both_succeeded=sum(a[k]["success"] and b[k]["success"] for k in common),
                paired_difference_pp=100*(gained-lost)/len(common),
                exact_mcnemar_two_sided_p=float(test.pvalue) if test else 1.0,
                exact95_improvement_fraction_among_discordant=[ci.low, ci.high] if ci else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes-csv", type=Path, help="Also write one row per completed episode.")
    args = parser.parse_args()
    selected = [path for path in (args.out, args.episodes_csv) if path]
    if len(set(path.absolute() for path in selected)) != len(selected):
        parser.error("Select different JSON and CSV output paths.")
    for path in selected:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    groups = {}
    initial_states = {}
    for arm in ("A", "B", "C"):
        groups[arm] = {}
        for path in sorted((args.run / arm).glob("init[0-9][0-9].npz")):
            with np.load(path, allow_pickle=False) as trace:
                init = int(path.stem[4:])
                if str(trace["arm"]) != arm or int(trace["init_idx"]) != init:
                    raise ValueError(f"Metadata and path differ at {path}")
                source = (trace["obj_pos"][0], trace["eef_xyz"][0], trace["stove_site_xyz"][0], trace["frames"][0])
                if init in initial_states and not all(np.array_equal(x,y) for x,y in zip(source,initial_states[init])):
                    raise ValueError(f"The compared arms have different initial simulator states or RGB at {path}")
                initial_states[init] = source
                groups[arm][init] = episode(trace)
    if not any(groups.values()):
        parser.error("No completed A/B/C episode traces found.")
    result = dict(episodes=groups, arms={key:summarize(list(rows.values())) for key,rows in groups.items()},
                  paired={f"{a}_to_{b}": paired(groups[a], groups[b]) for a,b in combinations(groups, 2)})
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if args.episodes_csv:
        rows = []
        for arm, group in groups.items():
            for init, values in group.items():
                rows.append(dict(arm=arm, init=init, **{**values, "first_movers": "|".join(values["first_movers"])}))
        with args.episodes_csv.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
