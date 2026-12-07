"""Export physical episode preferences and same-observation executed action prefixes.

Input is the trace tree from collect_placement_preferences.py. Generated videos,
partial runs and rollout CSVs aren't substitutes for the simulator traces here.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


def digest_array(value):
    a = np.ascontiguousarray(value)
    prefix = json.dumps([a.dtype.str, a.shape], separators=(",", ":")).encode()
    return sha256(prefix + b"\n" + a.tobytes()).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scalar(z, key):
    return z[key].item()


def trace(path, root):
    with np.load(path, allow_pickle=False) as z:
        n = int(scalar(z, "n_steps"))
        actions, goal = z["actions"], z["goal"].astype(bool)
        success = bool(scalar(z, "success"))
        if actions.shape != (n, 7) or n <= 0 or not np.isfinite(actions).all():
            raise ValueError("Invalid executed controls")
        if goal.shape != (n + 1,) or goal[:-1].any() or goal[-1] != success:
            raise ValueError("Official goal and first terminal transition disagree")
        if (
            int(scalar(z, "max_steps")) != 400
            or not 0 < n <= 400
            or float(scalar(z, "control_freq_hz")) != 20
        ):
            raise ValueError("Expected a 400-step LIBERO protocol at 20 Hz")
        if not success and n != 400:
            raise ValueError("Incomplete episode")
        t = z["replan_steps"]
        rgb = z["replan_rgb"]
        prop = z["replan_state"]
        chunks = z["predicted_chunks"]
        sim_state = z["initial_sim_state"]
        if (
            t.ndim != 1
            or not len(t)
            or t[0] != 0
            or np.any(np.diff(np.r_[t, n]) <= 0)
            or rgb.shape != (len(t), 224, 448, 3)
            or rgb.dtype != np.uint8
            or prop.shape != (len(t), 8)
            or not np.isfinite(prop).all()
            or chunks.shape != (len(t), 32, 7)
            or not np.isfinite(chunks).all()
            or not np.array_equal(prop[0], z["initial_proprio"])
            or sim_state.ndim != 1
            or not len(sim_state)
            or not np.isfinite(sim_state).all()
        ):
            raise ValueError("Invalid decision stream, condition or reset snapshot")
        frame_steps = z["frame_steps"]
        frames = z["frames"]
        if (
            frames.shape != (len(frame_steps), 224, 448, 3)
            or frames.dtype != np.uint8
            or frame_steps[0] != 0
            or frame_steps[-1] != n
            or np.any(np.diff(frame_steps) <= 0)
            or not np.array_equal(rgb[0], frames[0])
        ):
            raise ValueError("Missing time-aligned physical camera evidence")
        shared, replan_indices, frame_indices = np.intersect1d(t, frame_steps, return_indices=True)
        if len(shared) and not np.array_equal(rgb[replan_indices], frames[frame_indices]):
            raise ValueError("Decision RGB differs from physical RGB at a shared step")
        obs_hashes = []
        for k, (start, stop) in enumerate(zip(t, np.r_[t[1:], n])):
            if not np.array_equal(actions[start:stop], chunks[k, : stop - start]):
                raise ValueError("Executed actions differ from their native chunk")
            obs_hashes.append((digest_array(rgb[k]), digest_array(prop[k])))
        names = [str(v) for v in z["obj_names"]]
        pos = z["obj_pos"]
        target = str(scalar(z, "official_target_id"))
        if pos.shape != (n + 1, len(names), 3) or target not in names:
            raise ValueError("Missing named target trajectories")
        goal_desc = json.loads(str(scalar(z, "official_goal")))
        displaced = np.linalg.norm(pos - pos[0], axis=-1) > 0.02
        onset = np.nonzero(displaced.any(axis=1))[0]
        first = [names[i] for i in np.nonzero(displaced[onset[0]])[0]] if len(onset) else []
        h = pos[:, names.index(target), 2] - pos[0, names.index(target), 2]
        left, right = z["left_fingerpad_contact"], z["right_fingerpad_contact"]
        if left.shape != (n + 1,) or right.shape != left.shape:
            raise ValueError("Missing per-state pad contact")
        initial_state_hash = digest_array(sim_state)
        if scalar(z, "initial_state_sha256") != sha256(np.ascontiguousarray(sim_state).tobytes()).hexdigest():
            raise ValueError("Stored reset digest does not match its physical state bytes")
        if not isinstance(goal_desc, list) or not goal_desc or target != goal_desc[0][1]:
            raise ValueError("Recorded target ID and simulator goal definition differ")
        if not np.array_equal(z["initial_rgb"], rgb[0]):
            raise ValueError("Initial decision and initial sensor snapshot differ")
        actor_proof = "collector bound the request to active BDDL language; no per-decision text stored"
        if "actor_instructions" in z:
            texts = z["actor_instructions"]
            if texts.shape != t.shape or np.any(texts != str(scalar(z, "instruction"))):
                raise ValueError("Actor prompt and official task instruction disagree")
            actor_proof = "per-decision actor text exactly matches active instruction"
        elif str(scalar(z, "arm")) == "native":
            variant = str(scalar(z, "task_variant"))
            mode = "original" if str(scalar(z, "model_kind")) == "original" else "idm"
            seed = int(scalar(z, "seed"))
            ledger = root.parent / "rpc_ledger"
            candidates = tuple(ledger.glob(f"*/harvest/{variant}/native/{int(scalar(z, 'init_idx'))}/{seed}"))
            if candidates:
                for image, proprio in zip(rgb, prop):
                    request = dict(
                        rgb=image,
                        state=proprio,
                        text=str(scalar(z, "instruction")),
                        mode=mode,
                        seed=seed,
                        release_schedule=True,
                        record_action_margin=True,
                    )
                    packet = sha256(pickle.dumps(request, protocol=5)).hexdigest() + ".reply"
                    if not any((directory / packet).is_file() for directory in candidates):
                        raise ValueError(
                            "Reconstructed native request including actor text does not match audit ledger"
                        )
                actor_proof = "every sent RGB/proprio/actor text/seed packet matched the recorded RPC SHA256"
        margin_recorded = "continuous_grip" in z
        if margin_recorded:
            margin = z["continuous_grip"]
            if (
                margin.shape != chunks.shape[:2]
                or not np.isfinite(margin).all()
                or not np.array_equal(np.sign(margin), chunks[..., -1])
            ):
                raise ValueError("Continuous gripper trace differs from native actuator controls")
        full_sha = str(scalar(z, "reference_checkpoint_sha256"))
        bddl_sha = str(scalar(z, "bddl_sha256"))
        if any(len(s) != 64 or any(c not in "0123456789abcdef" for c in s) for s in (full_sha, bddl_sha)):
            raise ValueError("Invalid model or BDDL provenance hash")
        context = dict(
            prompt=str(scalar(z, "instruction")),
            task_variant=str(scalar(z, "task_variant")),
            official_target=target,
            original_target=str(scalar(z, "original_target_id")),
            official_goal=goal_desc,
            bddl_sha256=bddl_sha,
            initial_target_xyz_m=pos[0, names.index(target)].tolist(),
            scene_group=str(scalar(z, "scene_group_id")),
            init=int(scalar(z, "init_idx")),
            env_seed=int(scalar(z, "environment_seed")),
            simulator_reset_hash=initial_state_hash,
            initial_camera_hash=obs_hashes[0][0],
            initial_proprio_hash=obs_hashes[0][1],
        )
        split = str(scalar(z, "split"))
        if split not in ("train", "dev", "test"):
            raise ValueError(f"Unrecognized split {split!r}")
        label = dict(
            official_success=success,
            first_object_ids=first,
            target_first=first == [target],
            first_movement_step=int(onset[0]) if len(onset) else None,
            max_target_elevation_cm=round(float(h.max() * 100), 5),
            two_pads_same_state=bool(np.any(left & right)),
            control_steps=n,
            action_sha256=digest_array(actions),
            physical_frame_steps="frame_steps",
            physical_rgb="frames",
            actions="actions",
            trace=path.relative_to(root).as_posix(),
            trace_sha256=file_sha(path),
            policy=str(scalar(z, "arm")),
            rollout_seed=int(scalar(z, "seed")),
            behavior_model=str(scalar(z, "model_kind")),
            behavior_checkpoint_sha256=full_sha,
            continuous_gripper_key="continuous_grip" if margin_recorded else None,
            actor_prompt_evidence=actor_proof,
            control_frequency_hz=float(scalar(z, "control_freq_hz")),
        )
        return context, split, label, t, actions, obs_hashes


def common_action_prefix(winner, loser):
    _, _, w, wt, wa, wo = winner
    _, _, l, lt, la, lo = loser
    for k, (ws, ls) in enumerate(zip(wt, lt)):
        if ws != ls or wo[k] != lo[k] or not np.array_equal(wa[:ws], la[:ls]):
            break
        wstop = wt[k + 1] if k + 1 < len(wt) else len(wa)
        lstop = lt[k + 1] if k + 1 < len(lt) else len(la)
        stop = min(wstop, lstop)
        if not np.array_equal(wa[ws:stop], la[ls:stop]):
            return dict(
                decision_index=k,
                physical_step=int(ws),
                exclusive_stop=int(stop),
                valid_actions=int(stop - ws),
                rgb_sha256=wo[k][0],
                proprio_sha256=wo[k][1],
                source_key="actions",
                condition_keys=["replan_rgb", "replan_state"],
                credit="episode outcome assigned to first different executed prefix at an identical observation",
            )
        if wstop != lstop:
            break
    return None


def materialize_prefixes(root, output, pairs):
    if not pairs:
        return
    arrays = defaultdict(list)
    for i, pair in enumerate(pairs):
        decision = pair["matched_decision"]
        step, end = decision["physical_step"], decision["exclusive_stop"]
        k, n = decision["decision_index"], decision["valid_actions"]
        pair["training_tensor_row"] = i
        arrays["valid_prefix"].append(np.arange(32) < n)
        for role in ("chosen", "rejected"):
            with np.load(root / pair[role]["trace"], allow_pickle=False) as z:
                rgb, prop = z["replan_rgb"][k], z["replan_state"][k]
                if (
                    digest_array(rgb) != decision["rgb_sha256"]
                    or digest_array(prop) != decision["proprio_sha256"]
                ):
                    raise ValueError("Source conditioning changed between validation and extraction")
                if role == "chosen":
                    arrays["rgb"].append(rgb)
                    arrays["proprio"].append(prop)
                actions = np.zeros((32, 7), dtype=z["actions"].dtype)
                actions[:n] = z["actions"][step:end]
                arrays[role + "_env_actions"].append(actions)
                native = np.zeros(32, dtype=np.float32)
                if "continuous_grip" in z:
                    native[:n] = z["continuous_grip"][k, :n]
                arrays[role + "_continuous_grip"].append(native)
                arrays[role + "_grip_margin_available"].append("continuous_grip" in z)
    with (output / "matched_prefixes.npz").open("xb") as handle:
        np.savez_compressed(handle, **{key: np.asarray(values) for key, values in arrays.items()})


def export(root, output, protocol_path=None, selection=None):
    root = root.resolve()
    protocol_path = protocol_path or root.parent / "preference_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    training_ids = set(protocol["training_init_ids"])
    protected = set(protocol["primary_preregistered_holdout"])
    additional = defaultdict(set)
    amendment_hashes = {}
    for amendment in sorted(protocol_path.parent.glob("preference_protocol_amendment_*.json")):
        document = json.loads(amendment.read_text())
        for variant, indices in document.get("change", {}).items():
            if isinstance(indices, list) and all(isinstance(i, int) for i in indices):
                additional[variant].update(indices)
        amendment_hashes[amendment.name] = file_sha(amendment)
    if training_ids & protected:
        raise ValueError("Preregistered training and evaluation layouts overlap")
    groups = defaultdict(list)
    splits, reset_splits = {}, {}
    counts = Counter()
    episodes = []
    excluded = []
    for path in sorted(root.rglob("*.npz")):
        if any(p.startswith(".") for p in path.relative_to(root).parts):
            continue
        try:
            rec = trace(path, root)
        except (KeyError, ValueError, IndexError) as err:
            raise ValueError(f"{path}: {err}") from err
        c, split, label = rec[:3]
        if (split != "test" and c["init"] in protected) or (
            split == "train" and c["init"] not in (training_ids | additional[c["task_variant"]])
        ):
            excluded.append(
                dict(
                    trace=label["trace"],
                    init=c["init"],
                    recorded_split=split,
                    reason="outside preregistered collection split",
                    official_success=label["official_success"],
                )
            )
            continue
        # Keep all spelling/identity/position twins of one layout family and init together.
        # Distinct IDs in a family can be reserved for same-family novel-layout evaluation.
        layout_key = f'{c["scene_group"]}/init{c["init"]:02d}'
        for key, mapping in ((layout_key, splits), (c["simulator_reset_hash"], reset_splits)):
            if mapping.setdefault(key, split) != split:
                raise ValueError(f"Scene or reset crosses splits: {key}")
        group_key = json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        group = groups[group_key]
        counts["all_completed_attempts"] += 1
        counts["all_official_successes"] += int(label["official_success"])
        same_actions = [r for r in group if r[2]["action_sha256"] == label["action_sha256"]]
        if same_actions and same_actions[0][2]["official_success"] != label["official_success"]:
            raise ValueError(
                f"Identical observed initial conditions and controls had different outcomes at {path}"
            )
        if same_actions:
            counts["duplicate_executed_trajectories"] += 1
            continue
        group.append(rec)
        episodes.append(dict(context=c, split=split, **label))
        counts["episodes"] += 1
        counts["official_successes"] += int(label["official_success"])
    selected_contexts = None
    if selection is not None:
        registration = json.loads(selection.read_text())
        selected_contexts = {tuple(x) for x in registration["training"]["pairs_by_task_variant_init"]}
    pairs = []
    for group in groups.values():
        context = group[0][0]
        if any(rec[2]["official_success"] for rec in group):
            counts["contexts_with_at_least_one_success"] += 1
        if (
            selected_contexts is not None
            and (context["task_variant"], context["init"]) not in selected_contexts
        ):
            continue
        wins = [r for r in group if r[2]["official_success"]]
        losses = [r for r in group if not r[2]["official_success"]]
        # One independent context contributes at most one preference. Prefer a failure
        # that moved another object first, with trace order breaking remaining ties.
        losses.sort(
            key=lambda r: (not (r[2]["first_object_ids"] and not r[2]["target_first"]), r[2]["trace"])
        )
        matched = False
        for w in wins:
            for l in losses:
                choice = common_action_prefix(w, l)
                if choice is not None:
                    pairs.append(
                        dict(
                            prompt=w[0]["prompt"],
                            context=w[0],
                            split=w[1],
                            chosen=w[2],
                            rejected=l[2],
                            matched_decision=choice,
                        )
                    )
                    matched = True
                    break
            if matched:
                break
        if wins and not matched:
            counts["positive_contexts_without_usable_pair"] += 1
    for key in (
        "all_completed_attempts",
        "all_official_successes",
        "episodes",
        "official_successes",
        "contexts_with_at_least_one_success",
        "positive_contexts_without_usable_pair",
        "duplicate_executed_trajectories",
    ):
        counts.setdefault(key, 0)
    counts["excluded_by_protocol"] = len(excluded)
    counts["distinct_contexts"] = len(groups)
    counts["preferences"] = len(pairs)
    counts["train_preferences"] = sum(p["split"] == "train" for p in pairs)
    if selected_contexts is not None:
        actual = {
            (p["context"]["task_variant"], p["context"]["init"]) for p in pairs if p["split"] == "train"
        }
        if actual != selected_contexts or len(pairs) != len(selected_contexts):
            raise ValueError("Expected exactly one verified training pair per registered pilot context")
    output.mkdir(parents=True, exist_ok=False)
    materialize_prefixes(root, output, pairs)
    for filename, rows in (("episodes.jsonl", episodes), ("pairs.jsonl", pairs)):
        with (output / filename).open("x", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=f)
    summary = dict(
        schema_version=1,
        counts=dict(counts),
        preference_scope="registered pilot contexts only" if selection else "all eligible contexts",
        split_protocol_sha256=file_sha(protocol_path),
        pilot_selection_sha256=file_sha(selection) if selection else None,
        amendment_sha256=amendment_hashes,
        split_layout_groups=splits,
        source_paths_relative_to="input trace root",
        split_preferences=dict(Counter(p["split"] for p in pairs)),
        excluded=excluded,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path, help="new output directory for JSONL and counts")
    parser.add_argument(
        "--protocol", type=Path, help="defaults to preference_protocol.json beside the trace root"
    )
    parser.add_argument("--selection", type=Path, help="fixed training context list in pilot registration")
    args = parser.parse_args()
    if not args.traces.is_dir():
        parser.error("trace root must exist")
    print(
        json.dumps(
            export(args.traces, args.output, args.protocol, args.selection),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
