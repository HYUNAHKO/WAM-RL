"""Evaluate paired official goals, true object distances, support and native actions in the bilateral study."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from plate_guidance_eval import consecutive, metrics
from plate_rollout_eval import first_step, paired

PRIMARY = "Put the plate on the stove"
WINE = "Put the wine bottle on the plate"
OBJECTS = {"plate": "plate_1", "wine": "wine_bottle_1"}


def intervals(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(bounds[::2], bounds[1::2]))


def largest_held_progress(mask, distance):
    """Largest continuous goalward gain after entering a held interval."""
    return max(
        (float(np.max(np.maximum.accumulate(distance[i:j]) - distance[i:j])) for i, j in intervals(mask)),
        default=0.0,
    )


def score(path, stage, task):
    with np.load(path, allow_pickle=False) as z:
        arm = str(z["arm"])
        init = int(z["init_idx"])
        n = int(z["n_steps"])
        if (
            path.parent.name != arm
            or path.stem != f"init{init:02d}"
            or int(z["seed"]) != 42
            or str(z["action_infer_mode"]) != "idm"
        ):
            raise ValueError(f"Archive identity mismatch: {path}")
        if (
            str(z["instruction"]) != {"plate": PRIMARY, "wine": WINE}[task]
            or float(z["control_freq_hz"]) != 20
            or int(z["max_steps"]) != 400
        ):
            raise ValueError(f"Changed task, horizon or frequency in {path}")
        goal = z["goal"]
        xyz = z["obj_pos"]
        names = list(z["obj_names"])
        actions = z["actions"]
        replans = z["replan_steps"]
        chunks = z["predicted_chunks"]
        if (
            xyz.shape != (n + 1, len(names), 3)
            or goal.shape != (n + 1,)
            or len(actions) != n
            or goal[0]
            or np.any(goal[:-1])
            or bool(z["success"]) != bool(goal[-1])
            or n < 400
            and not goal[-1]
        ):
            raise ValueError(f"Inconsistent timeline or goal in {path}")
        if chunks.shape != (len(replans), 32, 7) or not np.isfinite(chunks).all():
            raise ValueError(f"Unexpected native IDM tensor in {path}")
        length = np.diff(np.r_[replans, n])
        if replans[0] != 0 or not np.array_equal(
            np.concatenate([c[:k] for c, k in zip(chunks, length)]), actions
        ):
            raise ValueError(f"Executed controls differ from the selected IDM chunk in {path}")
        if not np.array_equal(z["frame_steps"], np.unique(np.r_[np.arange(0, n + 1, 4), n])):
            raise ValueError(f"Camera states misaligned in {path}")
        target = xyz[:, names.index(OBJECTS[task])]
        dest = z["stove_site_xyz"] if task == "plate" else xyz[:, names.index("plate_1")]
        rise = 100 * (target[:, 2] - target[0, 2])
        distance = 100 * np.linalg.norm((target - dest)[:, :2], axis=1)
        moved = np.linalg.norm(xyz - xyz[0], axis=2) > 0.02
        tfirst = first_step(moved.any(axis=1))
        movers = [] if tfirst is None else [name for name, flag in zip(names, moved[tfirst]) if flag]
        signature = (xyz[0], z["frames"][0])
        replay = int(z["replayed_native_prefix"]) if "replayed_native_prefix" in z else 0
        if replay and (replay > n or int(z["new_simulated_controls"]) != n - replay):
            raise ValueError(f"Misreported historical prefix in {path}")
        result = dict(
            stage=stage,
            task=task,
            arm=arm,
            init=init,
            controls=n,
            historical_prefix_controls=replay,
            newly_predicted_controls=n - replay,
            plans=len(replans),
            success=bool(goal[-1]),
            first_goal_step=first_step(goal),
            first_movers="|".join(movers),
            first_mover_step=tfirst,
            target_first=movers == [OBJECTS[task]],
            initial_cm=float(distance[0]),
            nearest_cm=float(distance.min()),
            nearest_step=int(np.argmin(distance)),
            final_cm=float(distance[-1]),
            best_gain_cm=float(distance[0] - distance.min()),
            final_gain_cm=float(distance[0] - distance[-1]),
            peak_rise_cm=float(rise.max()),
            peak_rise_step=int(rise.argmax()),
            first_3cm_step=first_step(rise >= 3),
            elapsed_s=float(z["elapsed_seconds"]),
        )
        if task == "wine":
            bottle_contact = z["bottle_plate_contact"]
            actual = (
                (target[:, 2] >= dest[:, 2])
                & bottle_contact
                & (np.linalg.norm((target - dest)[:, :2], axis=1) < 0.03)
            )
            if not np.array_equal(goal, actual) or not np.all(length[:-1] == 10) or length[-1] > 10:
                raise ValueError(f"BDDL or native execution prefix mismatch in {path}")
            result.update(
                first_finger_step=first_step(
                    z["left_finger_contact"]
                    | z["right_finger_contact"]
                    | z["left_fingerpad_contact"]
                    | z["right_fingerpad_contact"]
                ),
                final_hand_touch=bool(
                    z["left_finger_contact"][-1]
                    or z["right_finger_contact"][-1]
                    or z["left_fingerpad_contact"][-1]
                    or z["right_fingerpad_contact"][-1]
                ),
                final_both_pad_touch=bool(
                    z["left_fingerpad_contact"][-1] and z["right_fingerpad_contact"][-1]
                ),
                final_target_minus_destination_z_cm=float(100 * (target[-1, 2] - dest[-1, 2])),
                final_destination_touch=bool(bottle_contact[-1]),
                final_native_grip=float(actions[-1, -1]),
                first_both_pad_step=first_step(z["left_fingerpad_contact"] & z["right_fingerpad_contact"]),
                first_destination_touch=first_step(bottle_contact),
                nearest_during_destination_touch_cm=(
                    float(distance[bottle_contact].min()) if bottle_contact.any() else None
                ),
                first_destination_touch_within_5cm=first_step(bottle_contact & (distance <= 5)),
            )
            if arm == "palm_goal":
                partners = [json.loads(line) for line in z["bottle_contact_partners_json"]]
                scene = z["bottle_scene_contact"]
                if len(partners) != n + 1 or not np.array_equal(
                    scene,
                    [any(not name.startswith(("gripper0_", "robot0_")) for name in row) for row in partners],
                ):
                    raise ValueError(f"Contact partners disagree with named scene collisions in {path}")
                finger = np.logical_or.reduce(
                    [
                        z[side + "_contact"]
                        for side in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad")
                    ]
                )
                eligible = finger & (rise >= 3) & ~scene
                palm = np.array(["gripper0_hand_collision" in x for x in partners])
                result["airborne_finger_with_palm_samples"] = int((eligible & palm).sum())
                selected = [json.loads(line)["selected"] == "destination" for line in z["goal_guidance_json"]]
                if not np.array_equal(eligible[replans], selected):
                    raise ValueError(
                        f"Destination selection disagrees with the measured contact gate in {path}"
                    )
            if arm in ("goal", "direct_goal", "palm_goal"):
                selected = [json.loads(line) for line in z["goal_guidance_json"]]
                if len(selected) != len(replans):
                    raise ValueError(f"Missing goal-selection record at {path}")
                result.update(
                    first_destination_guidance_plan=next(
                        (int(t) for t, rec in zip(replans, selected) if rec["candidates"]), None
                    ),
                    destination_search_plans=sum(bool(rec["candidates"]) for rec in selected),
                    destination_chosen_plans=sum(rec["selected"] == "destination" for rec in selected),
                )
            return result, signature
        # The released scene has an unrotated fixed stove site of these half sizes.
        # This is SiteObject.under plus its parent stove's measured physical contact.
        relative = target - dest
        inside = (np.abs(relative[:, :2]) < 0.075).all(axis=1)
        inside &= (relative[:, 2] > 0.0025 - 0.005) & (relative[:, 2] < 0.0025 + 0.10)
        if not np.array_equal(goal, inside & z["stove_contact"]):
            raise ValueError(
                f"Official plate goal disagrees with site geometry and measured stove contact in {path}"
            )
        if not np.all(dest == dest[0]):
            raise ValueError(f"The fixed stove site moved in {path}")
        old = metrics(z)
        for axis in ("obj_pos", "eef_xyz", "plate_xyz", "actions", "plate_quat_wxyz", "pad_xyz"):
            if not np.isfinite(z[axis]).all():
                raise ValueError(f"Nonfinite {axis} in {path}")
        left = z["left_contact"]
        right = z["right_contact"]
        both_pad = z["left_pad_contact"] & z["right_pad_contact"]
        fingertip = left | right | z["left_pad_contact"] | z["right_pad_contact"]
        table = z["plate_table_contact"]
        nonfinger = z["plate_has_nonfinger_support"]
        scene = z["plate_has_scene_support"]
        if np.any(table & ~scene) or np.any(scene & ~nonfinger):
            raise ValueError(f"Inconsistent support masks in {path}")
        if not np.allclose(
            np.linalg.norm(z["pad_xyz"][:, 0] - z["pad_xyz"][:, 1], axis=1),
            z["pad_span_m"],
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError(f"Wrong pad span in {path}")
        held = (rise >= 3) & ~nonfinger & fingertip
        pad_held = held & both_pad
        robot_only_hand = (rise >= 3) & ~scene & fingertip
        robot_only_both_pad = robot_only_hand & both_pad
        end_steps = [int(j) for i, j in intervals(held) if j <= n and not fingertip[j]]
        lose = end_steps[0] if end_steps else None
        plans = [json.loads(s) for s in z["guidance_json"]]
        chosen = Counter(
            p.get("chosen", p.get("query_basis_selected", p.get("bank_selected", "default"))) for p in plans
        )
        result.update(
            first_finger_step=first_step(fingertip),
            final_hand_touch=bool(fingertip[-1]),
            final_both_pad_touch=bool(both_pad[-1]),
            final_target_minus_destination_z_cm=float(100 * (target[-1, 2] - dest[-1, 2])),
            final_destination_touch=bool(z["stove_contact"][-1]),
            final_native_grip=float(actions[-1, -1]),
            first_both_pad_step=first_step(both_pad),
            first_destination_touch=old["first_stove_contact"],
            stable_both_fingers_3cm=old["hold_5_samples"],
            airborne_hand_samples=int(held.sum()),
            airborne_hand_longest=consecutive(held),
            airborne_both_pad_samples=int(pad_held.sum()),
            airborne_both_pad_longest=consecutive(pad_held),
            airborne_robot_only_finger_samples=int(robot_only_hand.sum()),
            airborne_robot_only_both_pad_samples=int(robot_only_both_pad.sum()),
            airborne_robot_only_finger_longest=consecutive(robot_only_hand),
            airborne_robot_only_both_pad_longest=consecutive(robot_only_both_pad),
            extra_robot_contact_airborne_samples=int((robot_only_hand & nonfinger).sum()),
            robot_only_held_forward_cm=largest_held_progress(robot_only_hand, distance),
            nearest_while_held_cm=float(distance[held].min()) if held.any() else None,
            held_forward_cm=largest_held_progress(held, distance),
            first_contact_loss_after_airborne=lose,
            distance_at_contact_loss_cm=float(distance[lose]) if lose is not None else None,
            grip_command_at_loss=float(actions[lose - 1, -1]) if lose is not None else None,
            twenty_action_plans=int((length == 20).sum()),
            candidate_choices=json.dumps(chosen, sort_keys=True),
            model_passes=old["model_passes"],
        )
        if arm in ("F", "L", "M"):
            active = [p for p in plans if p.get("optimizer_requests", 0) or p.get("rescue_gate", False)]
            kept = [p for p in active if p.get("optimized", False)]
            for rec in kept:
                audit = rec["attention_optimization"]
                if (
                    not rec["native_anchor_all_32_equal"]
                    or audit["objective_before"] - audit["objective_after"] <= 0.002
                ):
                    raise ValueError(f"Accepted modified attention without verified native anchor at {path}")
            result.update(
                optimized_plans=len(active),
                optimized_plans_used=len(kept),
                true_descent_beats_finite_initializers=sum(
                    p["attention_optimization"]["objective_after"]
                    < min(
                        [
                            p["attention_optimization"]["objective_before"],
                            *p["attention_optimization"]["initialization_costs"].values(),
                        ]
                    )
                    - 1e-7
                    for p in kept
                ),
                phase_counts=json.dumps(Counter(p.get("phase", "unknown") for p in plans), sort_keys=True),
            )
        return result, signature


def pair_summary(rows, order, ids):
    maps = [{r["init"]: r for r in rows if r["arm"] == a} for a in order]
    if any(sorted(m) != list(ids) for m in maps):
        raise ValueError(f"Missing, extra, or unpaired starts for {order}.")
    arrays = lambda key: np.array([[m[i][key] for i in ids] for m in maps])
    outcomes = paired(*maps)
    outcome_intervals = []
    for m in maps:
        k = sum(r["success"] for r in m.values())
        ci = binomtest(k, len(m)).proportion_ci()
        outcome_intervals.append([float(ci.low), float(ci.high)])
    base = arrays("initial_cm")
    distance = {}
    for key in ("nearest_cm", "final_cm"):
        a = arrays(key)
        d = a[0] - a[1]
        distance[key] = dict(
            mean_cm=a.mean(axis=1).tolist(),
            median_cm=np.median(a, axis=1).tolist(),
            paired_improvement_cm=d.tolist(),
            mean_improvement_cm=float(d.mean()),
            median_improvement_cm=float(np.median(d)),
            better_1mm=int((d > 0.1).sum()),
            worse_1mm=int((d < -0.1).sum()),
            similar_1mm=int((abs(d) <= 0.1).sum()),
            positive_vs_start_1mm=np.sum(base - a > 0.1, axis=1).tolist(),
            at_least_1cm_improvement_from_start=np.sum(base - a >= 1, axis=1).tolist(),
        )
    return dict(arms=order, official=outcomes, official_exact95=outcome_intervals, distance=distance)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--candidate", default="F")
    args = ap.parse_args()
    paths = [args.out / f for f in ("episodes.csv", "paired.json", "trial_manifest.csv")]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError(paths)
    rows = []
    pair_ids = {}
    for stage in (
        "development",
        "fixed_pad_diagnostic",
        "natural_lift_rescue",
        "heldout",
        "wine_plate",
        "wine_goal_development",
        "wine_direct_diagnostic",
        "bilateral_clock_rescue",
        "wine_goal_heldout",
        "wine_palm_diagnostic",
        "wine_palm_heldout",
    ):
        task = "wine" if stage.startswith("wine_") else "plate"
        for f in sorted((args.run / stage).glob("*/init*.npz")):
            rec, sig = score(f, stage, task)
            k = stage, rec["init"]
            if k in pair_ids and any(not np.array_equal(x, y) for x, y in zip(sig, pair_ids[k])):
                raise ValueError(f"Unpaired physical starting observation at {f}")
            pair_ids[k] = sig
            rows.append(rec)
    stats = dict(
        plate=pair_summary(
            [r for r in rows if r["stage"] == "heldout"], ["V", args.candidate], range(20, 30)
        ),
        wine=pair_summary([r for r in rows if r["stage"] == "wine_plate"], ["plain", "local"], range(20, 25)),
    )
    extra_wine = [row for row in rows if row["stage"] == "wine_goal_heldout"]
    if extra_wine:
        stats["wine_goal"] = pair_summary(extra_wine, ["plain", "goal"], range(25, 28))
    palm_wine = [row for row in rows if row["stage"] == "wine_palm_heldout"]
    if palm_wine:
        stats["wine_palm"] = pair_summary(palm_wine, ["plain", "palm_goal"], range(25, 28))
    groups = sorted({(r["stage"], r["arm"]) for r in rows})
    manifest = []
    for stage, arm in groups:
        group = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        manifest.append(
            dict(
                stage=stage,
                task=group[0]["task"],
                arm=arm,
                initial_ids=" ".join(str(r["init"]) for r in group),
                runs=len(group),
                controls=sum(r["controls"] for r in group),
                historical_prefix_controls=sum(r["historical_prefix_controls"] for r in group),
                newly_predicted_controls=sum(r["newly_predicted_controls"] for r in group),
                successes=sum(r["success"] for r in group),
                aggregate_episode_wall_s=sum(r["elapsed_s"] for r in group),
            )
        )
    args.out.mkdir(parents=True, exist_ok=True)
    for path, table in [(paths[0], rows), (paths[2], manifest)]:
        with path.open("x", newline="") as out:
            w = csv.DictWriter(
                out, fieldnames=list(dict.fromkeys(k for row in table for k in row)), lineterminator="\n"
            )
            w.writeheader()
            w.writerows(table)
    with paths[1].open("x") as out:
        json.dump(stats, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
