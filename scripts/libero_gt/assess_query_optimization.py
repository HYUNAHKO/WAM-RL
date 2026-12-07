"""Separate native forward gains from fixed starting fields and updated attention coefficients."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def assess(trace):
    counters = Counter()
    stages = Counter()
    stage_updates = Counter()
    plans = []
    with np.load(trace, allow_pickle=False) as d:
        starts = d["replan_steps"]
        actions = d["actions"]
        chunks = d["predicted_chunks"]
        hand = d["eef_xyz"]
        plate = d["plate_xyz"]
        stove = d["stove_site_xyz"]
        left_pad = d["left_pad_contact"]
        right_pad = d["right_pad_contact"]
        for i, (step, raw) in enumerate(zip(starts, d["guidance_json"])):
            step = int(step)
            end = int(starts[i + 1]) if i + 1 < len(starts) else len(actions)
            if not np.array_equal(actions[step:end], chunks[i, : end - step]):
                raise ValueError(f"Executed prefix differs from the chosen native chunk at {step}.")
            g = json.loads(raw)
            phase = g["phase"]
            stages[phase] += 1
            audit = g.get("attention_optimization")
            if not audit:
                continue
            counters["eligible"] += 1
            if not g["native_anchor_all_32_equal"]:
                counters["native_anchor_mismatch"] += 1
            fixed = min(audit["initialization_costs"].values())
            gradient_gain = float(fixed - audit["objective_after"])
            accepted = bool(g["optimized"])
            if accepted:
                stage_updates[phase] += 1
                counters["accepted"] += 1
                counters[
                    (
                        "accepted_gradient_beyond_best_fixed"
                        if gradient_gain > 1e-6
                        else "accepted_fixed_only"
                    )
                ] += 1
            else:
                counters["retained_native"] += 1
            executed = int((actions[step:end, -1] > 0).sum())
            expected = g["optimized_first10_close"] if accepted else g["original_first10_close"]
            if end - step == 10 and expected != executed:
                raise ValueError(f"Candidate selection and physical control disagree at action {step}.")
            counters["ordinary_optimizer_schedule_calls"] += audit["ordinary_full_schedule_calls"]
            counters["gradient_schedule_calls"] += audit["differentiable_full_schedule_calls"]
            if accepted:
                counters["net_new_closed_commands_on_full_prefixes"] += (
                    executed - g["original_first10_close"] if end - step == 10 else 0
                )
            predicted_hand = 0.012 * np.clip(actions[step:end, :3], -1, 1).sum(axis=0)
            measured_hand = hand[end] - hand[step]
            reference_distance = np.linalg.norm(plate[step, :2] - stove[step, :2])
            actual_progress = reference_distance - np.linalg.norm(plate[end, :2] - stove[end, :2])
            projected_progress = reference_distance - np.linalg.norm(
                plate[step, :2] + predicted_hand[:2] - stove[step, :2]
            )
            states = slice(step + 1, end + 1)
            plans.append(
                dict(
                    step=step,
                    stage=phase,
                    accepted=accepted,
                    starting_full_forward_cost=float(audit["objective_before"]),
                    best_fixed_full_forward_cost=float(fixed),
                    final_full_forward_cost=float(audit["objective_after"]),
                    original_native_first10_closed=g["original_first10_close"],
                    optimized_native_first10_closed=g["optimized_first10_close"],
                    actual_prefix_length=end - step,
                    actual_closed_commands=executed,
                    predicted_hand_translation_error_cm=float(
                        100 * np.linalg.norm(predicted_hand - measured_hand)
                    ),
                    hand_model_projected_progress_cm=float(100 * projected_progress),
                    physical_plate_progress_to_stove_cm=float(100 * actual_progress),
                    actual_both_pad_states=int((left_pad[states] & right_pad[states]).sum()),
                )
            )
        return dict(
            arm=str(d["arm"]),
            init=int(d["init_idx"]),
            controls=len(actions),
            goal=bool(d["success"]),
            counts=dict(counters),
            all_stages=dict(stages),
            accepted_by_stage=dict(stage_updates),
            plans=plans,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    rows = [assess(path) for path in args.traces]
    with args.out.open("x") as f:
        json.dump(
            dict(
                measurement="Counts refer to actual executed native plans. Gradient gain beyond a fixed initializer means the ordinary full-schedule objective improved by over 1e-6 compared with the best finite starting mask. This is a model objective; physical placement is the independent simulator goal.",
                episodes=rows,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
