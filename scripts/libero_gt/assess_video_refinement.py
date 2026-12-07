"""Validate released model modes, physical outcomes, and paired starts in the video-refinement study."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from export_placement_preferences import digest_array, trace
from plate_rollout_eval import first_step, paired


ARMS = {
    "original": ("FastWAM", "original", "libero_uncond_2cam224.pt", 5.0, ("BASE", "BPP")),
    "optional-idm": ("FastWAMOptionalIDM", "idm", "libero_optional_idm_2cam224.pt", 1.0, ("IDM", "PP")),
}


def score(path):
    model, arm = path.parent.parent.name, path.parent.name
    model_class, mode, ckpt, shift, _ = ARMS[model]
    with np.load(path, allow_pickle=False) as z:
        n = int(z["n_steps"])
        idx = int(z["init_idx"])
        evidence = (
            str(z["model_kind"]),
            str(z["model_class"]),
            str(z["action_infer_mode"]),
            str(z["checkpoint_name"]),
            float(z["sigma_shift"]),
            str(z["arm"]),
            int(z["seed"]),
            int(z["max_steps"]),
            float(z["control_freq_hz"]),
            str(z["instruction"]),
        )
        expected = (model, model_class, mode, ckpt, shift, arm, 42, 400, 20.0, "Put the plate on the stove")
        if evidence != expected or path.stem != f"init{idx:02d}":
            raise ValueError(f"Inconsistent model, task or evaluation protocol: {path}: {evidence}")
        actions, chunks, steps = z["actions"], z["predicted_chunks"], z["replan_steps"]
        lengths = np.diff(np.r_[steps, n])
        if (
            not np.array_equal(steps, np.arange(0, n, 10))
            or not np.array_equal(lengths, z["executed_prefix_lengths"])
            or chunks.shape != (len(steps), 32, 7)
            or not np.isfinite(chunks).all()
            or not np.array_equal(actions, np.concatenate([x[:k] for x, k in zip(chunks, lengths)]))
        ):
            raise ValueError(f"Native proposals or executed prefixes disagree: {path}")
        goal = z["goal"]
        if (
            goal.shape != (n + 1,)
            or goal[:-1].any()
            or bool(goal[-1]) != bool(z["success"])
            or (not goal[-1] and n != 400)
            or not np.array_equal(z["frame_steps"], np.unique(np.r_[np.arange(0, n + 1, 4), n]))
        ):
            raise ValueError(f"Invalid physical timeline/official predicate: {path}")
        xyz, names = z["obj_pos"], list(z["obj_names"])
        plate, site = xyz[:, names.index("plate_1")], z["stove_site_xyz"]
        distance = np.linalg.norm((plate - site)[:, :2], axis=1) * 100.0
        moved = np.linalg.norm(xyz - xyz[0], axis=2) > 0.02
        movement = first_step(moved.any(axis=1))
        first = [] if movement is None else [str(name) for name, flag in zip(names, moved[movement]) if flag]
        rise = (plate[:, 2] - plate[0, 2]) * 100
        finger = z["left_contact"] | z["right_contact"] | z["left_pad_contact"] | z["right_pad_contact"]
        airborne = (rise >= 3) & ~z["plate_has_scene_support"] & finger
        row = dict(
            model=model,
            arm=arm,
            init=idx,
            n_steps=n,
            success=bool(goal[-1]),
            success_step=first_step(goal),
            first_movers="|".join(first),
            first_move_step=movement,
            plate_first=first == ["plate_1"],
            finger_contact=bool(finger.any()),
            airborne_target=bool(airborne.any()),
            airborne_both_pads=bool((airborne & z["left_pad_contact"] & z["right_pad_contact"]).any()),
            stove_contact=bool(z["stove_contact"].any()),
            peak_rise_cm=float(rise.max()),
            initial_cm=float(distance[0]),
            nearest_cm=float(distance.min()),
            final_cm=float(distance[-1]),
            control_hz=float(z["control_freq_hz"]),
            elapsed_s=float(z["elapsed_seconds"]),
            native_chunks=len(chunks),
        )
        signature = tuple(digest_array(x) for x in (xyz[0], z["eef_xyz"][0], site[0], z["frames"][0]))
        return row, signature


def process(run, output):
    freeze = json.loads((run / "video_intervention_freeze.json").read_text())
    ids = set(freeze["blinded_plate_ids"])
    rows, resets = [], {}
    for model, (_, _, _, _, arms) in ARMS.items():
        for arm in arms:
            entries = sorted((run / "heldout" / model / arm).glob("init[0-9][0-9].npz"))
            group = []
            for p in entries:
                r, signature = score(p)
                if r["init"] not in ids or resets.setdefault(r["init"], signature) != signature:
                    raise ValueError(f"Non-matching held-out starts: {p}")
                group.append(r)
            if {r["init"] for r in group} != ids:
                raise ValueError(f"Incomplete frozen group: {model}/{arm}")
            rows.extend(group)
    out = {"paired": {}, "arms": {}}
    lookup = defaultdict(dict)
    for r in rows:
        lookup[r["arm"]][r["init"]] = r
    for model, (_, _, _, _, arms) in ARMS.items():
        out["paired"][model] = paired(*(lookup[a] for a in arms))
        for arm in arms:
            rs = list(lookup[arm].values())
            n = len(rs)
            out["arms"][arm] = arm_out = {
                k: sum(r[k] for r in rs)
                for k in (
                    "success",
                    "plate_first",
                    "finger_contact",
                    "airborne_target",
                    "airborne_both_pads",
                    "stove_contact",
                )
            }
            ci = binomtest(arm_out["success"], n).proportion_ci(method="exact")
            arm_out.update(
                n=n,
                exact95=[float(ci.low), float(ci.high)],
                mean_final_cm=float(np.mean([r["final_cm"] for r in rs])),
            )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "plate_heldout_episodes.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "plate_heldout_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def assess_soup_confirmation(run, output):
    root = run / "pp9_heldout"
    registration = json.loads((run / "pp9_confirmatory_registration.json").read_text())
    register = registration.get("registration", registration)
    train = [
        json.loads(s)["context"]
        for s in (run / "preference_export_frozen_five/pairs.jsonl").read_text().splitlines()
    ]
    training_resets = {c["simulator_reset_hash"] for c in train}
    rows, starts = [], {}
    for init in register["init_ids"]:
        expected = None
        starts[init] = {}
        for arm in ("native", "PP"):
            path = root / "soup-half-shift/optional-idm" / arm / f"init{init:02d}/seed42.npz"
            context, split, label, _, _, _ = trace(path, root)
            if expected is None:
                expected = context
            if context != expected or context["simulator_reset_hash"] in training_resets:
                raise ValueError(f"Paired or holdout reset failed verification: {path}")
            with np.load(path, allow_pickle=False) as z:
                if (
                    split != "test"
                    or label["policy"] != arm
                    or str(z["model_class"]) != register["model"]
                    or float(z["sigma_shift"]) != register["shift"]
                    or label["rollout_seed"] != register["seed"]
                    or context["init"] != init
                    or context["official_target"] != "alphabet_soup_1"
                ):
                    raise ValueError(f"Incorrect released model, task, split or policy: {path}")
                xyz, names = z["obj_pos"], z["obj_names"].tolist()
                delta = xyz[:, names.index("alphabet_soup_1"), :2] - xyz[:, names.index("basket_1"), :2]
                rows.append(
                    dict(
                        init=init,
                        policy=arm,
                        official_success=label["official_success"],
                        n_steps=label["control_steps"],
                        first_movers="|".join(label["first_object_ids"]),
                        target_first=label["target_first"],
                        peak_rise_cm=label["max_target_elevation_cm"],
                        both_pad_states=int(
                            (z["left_fingerpad_contact"] & z["right_fingerpad_contact"]).sum()
                        ),
                        terminal_left=bool(z["left_fingerpad_contact"][-1]),
                        terminal_right=bool(z["right_fingerpad_contact"][-1]),
                        final_center_distance_cm=float(np.linalg.norm(delta[-1]) * 100),
                        reset_sha=context["simulator_reset_hash"],
                        trace_sha=label["trace_sha256"],
                    )
                )
            starts[init][arm] = label["official_success"]
    improvements = sum(v["PP"] and not v["native"] for v in starts.values())
    regressions = sum(v["native"] and not v["PP"] for v in starts.values())
    n = len(starts)
    out = dict(
        n=n,
        gains=improvements,
        losses=regressions,
        exact_p=(
            binomtest(improvements, improvements + regressions).pvalue if improvements + regressions else 1.0
        ),
        by_init=starts,
    )
    for arm in ("native", "PP"):
        good = sum(v[arm] for v in starts.values())
        ci = binomtest(good, n).proportion_ci(method="exact")
        out[arm] = dict(n=n, successes=good, exact95=[ci.low, ci.high])
    output.mkdir(parents=True, exist_ok=False)
    with (output / "episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="new subdirectory for the final CSV and JSON")
    parser.add_argument(
        "--soup-confirmation", action="store_true", help="score the separate frozen 9.01 cm study"
    )
    args = parser.parse_args()
    measure = assess_soup_confirmation if args.soup_confirmation else process
    print(json.dumps(measure(args.run, args.output), indent=2))
