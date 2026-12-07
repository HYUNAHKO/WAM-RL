"""Audit the two preregistered continuous-action preference pilots on new physical resets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from export_placement_preferences import file_sha, trace


def assess(run, output):
    protocol = json.loads((run / "head_pilot_evaluation_preregistration.json").read_text())
    source = run / "preference_export_frozen_five" / "pairs.jsonl"
    training = [json.loads(line)["context"] for line in source.read_text().splitlines()]
    training_resets = {c["simulator_reset_hash"] for c in training}
    training_layouts = {(c["scene_group"], c["init"]) for c in training}
    arms = {"head_reference": "", "head_trained": "first_head_pilot", "head_multi": "multi_head_pilot"}
    heads = {
        arm: file_sha(run / name / "original_action_head.pt") if name else "" for arm, name in arms.items()
    }
    root = run / "head_heldout"
    rows, summary = [], {}
    for group in protocol["allowed_evaluation"]:
        variant = group["variant"]
        by_init = {}
        for idx in group["new_inits"]:
            by_init[idx] = {}
            reference = None
            for arm, head in heads.items():
                path = root / variant / "original" / arm / f"init{idx:02d}" / "seed42.npz"
                context, split, label, steps, _, _ = trace(path, root)
                if reference is None:
                    reference = context
                if context != reference or context["simulator_reset_hash"] in training_resets:
                    raise ValueError(f"Mismatched or training reset: {path}")
                if (context["scene_group"], context["init"]) in training_layouts:
                    raise ValueError(f"Training layout group overlaps the holdout: {path}")
                with np.load(path, allow_pickle=False) as z:
                    identity = (
                        split,
                        label["behavior_model"],
                        label["policy"],
                        label["rollout_seed"],
                        context["init"],
                        context["task_variant"],
                        str(z["model_class"]),
                        float(z["sigma_shift"]),
                        str(z["action_head_sha256"]),
                    )
                    expected = ("test", "original", arm, 42, idx, variant, "FastWAM", 5.0, head)
                    if identity != expected or not np.array_equal(steps, np.arange(0, int(z["n_steps"]), 10)):
                        raise ValueError(f"Incorrect head, seed or physical protocol: {path}")
                    rows.append(
                        dict(
                            variant=variant,
                            init=idx,
                            arm=arm,
                            success=label["official_success"],
                            steps=label["control_steps"],
                            target_first=label["target_first"],
                            first_objects="|".join(label["first_object_ids"]),
                            peak_target_cm=label["max_target_elevation_cm"],
                            both_pads=label["two_pads_same_state"],
                            terminal_left=bool(z["left_fingerpad_contact"][-1]),
                            terminal_right=bool(z["right_fingerpad_contact"][-1]),
                            reset_hash=context["simulator_reset_hash"],
                            action_head_sha256=head or "released",
                            trace_sha256=label["trace_sha256"],
                        )
                    )
                by_init[idx][arm] = label["official_success"]
        result = {}
        for arm in arms:
            wins = sum(x[arm] for x in by_init.values())
            gained = sum(x[arm] and not x["head_reference"] for x in by_init.values())
            lost = sum(not x[arm] and x["head_reference"] for x in by_init.values())
            ci = binomtest(wins, len(by_init)).proportion_ci(method="exact")
            p = binomtest(gained, gained + lost).pvalue if gained + lost else 1.0
            result[arm] = dict(
                success=wins, n=len(by_init), gained=gained, lost=lost, exact_p=p, exact_95=[ci.low, ci.high]
            )
        summary[variant] = result
    output.mkdir(parents=True, exist_ok=False)
    with (output / "episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.new_output), indent=2))
