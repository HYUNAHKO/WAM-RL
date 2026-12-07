"""Replay an exported same-prompt preference from the frozen physical reset without any model calls."""

import argparse
import json
from pathlib import Path

import numpy as np

from collect_placement_preferences import model_inputs
from export_placement_preferences import file_sha
from lp_common import load_init_states, make_env, parse_bddl, restore


def replay(manifest, pair_index, root, bddl, states):
    pair = json.loads(manifest.read_text().splitlines()[pair_index])
    task = parse_bddl(bddl)
    if task["language"] != pair["prompt"] or task["goal"] != pair["context"]["official_goal"]:
        raise ValueError("Pair and active BDDL disagree")
    state_pool = load_init_states(states)
    env = make_env(bddl)
    out = {"matched_decision": pair["matched_decision"], "task": task["language"], "traces": {}}
    try:
        for role in ("chosen", "rejected"):
            record = pair[role]
            path = root / record["trace"]
            if file_sha(path) != record["trace_sha256"]:
                raise ValueError(f"Source episode changed: {path}")
            with np.load(path, allow_pickle=False) as z:
                if file_sha(bddl) != str(z["bddl_sha256"]) or file_sha(states) != str(z["init_file_sha256"]):
                    raise ValueError("Replay BDDL or initial-state file digest mismatch")
                obs = restore(env, state_pool[int(z["init_idx"])])
                core = env.env
                ids = [core.obj_body_id[name] for name in z["obj_names"]]
                target = core.objects_dict[str(z["official_target_id"])]
                pads = core.robots[0].gripper.important_geoms
                pos, steps, frames = z["obj_pos"], z["frame_steps"], z["frames"]
                ri, rgb, prop = z["replan_steps"], z["replan_rgb"], z["replan_state"]
                actors = z["actor_instructions"] if "actor_instructions" in z else None
                if actors is not None and np.any(actors != task["language"]):
                    raise ValueError("Behavior actor received another instruction")
                goal = z["goal"]
                left, right = z["left_fingerpad_contact"], z["right_fingerpad_contact"]
                all_actions = z["actions"]
                if not np.array_equal(core.sim.get_state().flatten(), z["initial_sim_state"]):
                    raise ValueError("Changed simulator reset")
                decisions = {int(t): i for i, t in enumerate(ri)}
                images = {int(t): i for i, t in enumerate(steps)}
                max_pos = 0.0
                for t in range(len(goal)):
                    if t:
                        obs, _, done, _ = env.step(all_actions[t - 1])
                        if bool(done) != bool(goal[t]):
                            raise ValueError(f"{role} termination differs at action {t}")
                    if bool(core._check_success()) != bool(goal[t]):
                        raise ValueError(f"{role} physical predicate differs at state {t}")
                    max_pos = max(max_pos, float(np.max(np.abs(core.sim.data.body_xpos[ids] - pos[t]))))
                    if bool(core.check_contact(pads["left_fingerpad"], target)) != bool(left[t]) or bool(
                        core.check_contact(pads["right_fingerpad"], target)
                    ) != bool(right[t]):
                        raise ValueError(f"{role} target-pad contacts differ at state {t}")
                    if t in images or t in decisions:
                        cam, proprio = model_inputs(obs)
                        if t in images and not np.array_equal(cam, frames[images[t]]):
                            raise ValueError(f"{role} actual RGB mismatch at state {t}")
                        if t in decisions and (
                            not np.array_equal(cam, rgb[decisions[t]])
                            or not np.array_equal(proprio, prop[decisions[t]])
                        ):
                            raise ValueError(f"{role} decision conditioning mismatch at state {t}")
                if max_pos > 1e-10:
                    raise ValueError(f"Physical replay diverged: {max_pos} m")
                out["traces"][role] = dict(
                    sha256=record["trace_sha256"],
                    executed_actions=len(all_actions),
                    all_observed_frames_equal=len(frames),
                    all_decision_conditions_equal=len(ri),
                    all_goal_and_pad_states_equal=len(goal),
                    max_object_position_error_m=max_pos,
                    official_success=bool(goal[-1]),
                )
    finally:
        env.close()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pair_manifest", "trace_root", "bddl", "states", "new_receipt"):
        p.add_argument(name, type=Path)
    p.add_argument("--pair-index", type=int, default=0)
    args = p.parse_args()
    if args.new_receipt.exists() or args.new_receipt.is_symlink():
        raise FileExistsError(args.new_receipt)
    out = replay(args.pair_manifest, args.pair_index, args.trace_root, args.bddl, args.states)
    with args.new_receipt.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out))
