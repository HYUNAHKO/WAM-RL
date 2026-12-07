"""Score a different object's On predicate while replaying recorded actions under the original plate goal."""

import argparse
import json
from pathlib import Path

import numpy as np

from lp_common import WAM_ROOT, load_init_states, make_env, restore
from plate_stove_rollout import BOWL, PLATE, SITE, STOVE, TASK


def measured_intervals(flags):
    bounds = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return [[int(start), int(end - 1)] for start, end in zip(bounds[::2], bounds[1::2])]


def assess(env, state, trace):
    restore(env, state)
    core = env.env
    # The recorded actions already contain the complete input to the controller.
    # Skipping RGB acquisition here does not change physics; verify each state.
    for name in list(core._observables):
        if name.endswith("_image"):
            core.modify_observable(name, "enabled", False)
    ids = [core.obj_body_id[name] for name in trace["obj_names"]]
    actions, positions, saved_goal = (trace[k] for k in ("actions", "obj_pos", "goal"))
    predicate = ["on", BOWL, SITE]
    assert core.parsed_problem["goal_state"] == [["on", PLATE, SITE]]
    contact, bowl_on = [], []
    for t in range(len(actions) + 1):
        if t:
            env.step(actions[t - 1])
        if not np.array_equal(core.sim.data.body_xpos[ids], positions[t]):
            raise ValueError(f"Replay object state diverged at {t}")
        if bool(core._check_success()) != bool(saved_goal[t]):
            raise ValueError(f"Original task state diverged at {t}")
        contact.append(bool(core.check_contact(core.fixtures_dict[STOVE], core.objects_dict[BOWL])))
        bowl_on.append(bool(core._eval_predicate(predicate)))
    if np.any(np.asarray(bowl_on) & ~np.asarray(contact)):
        raise ValueError("Bowl On reported without physical stove contact")
    return dict(
        init=int(trace["init_idx"]),
        actions=len(actions),
        exact_object_states=len(positions),
        official_plate_goal=bool(saved_goal.any()),
        bowl_stove_contact_intervals_inclusive=measured_intervals(contact),
        additional_bowl_on_site_intervals_inclusive=measured_intervals(bowl_on),
        bowl_contact_at_end=contact[-1],
        bowl_on_site_at_end=bowl_on[-1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inits", type=int, nargs="+", default=[3, 35, 36])
    args = parser.parse_args()
    arm = args.traces.name
    if len(set(args.inits)) != len(args.inits):
        parser.error("Duplicate initial state")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    root = Path(WAM_ROOT) / "data/libero_pro/root"
    env = make_env(root / "bddl_files/libero_goal_task" / f"{TASK}.bddl")
    states = load_init_states(root / "init_files/libero_goal_task" / f"{TASK}.pruned_init")
    rows = []
    try:
        for i in args.inits:
            with np.load(args.traces / f"init{i:02d}.npz", allow_pickle=False) as trace:
                if int(trace["init_idx"]) != i or str(trace["arm"]) != arm:
                    raise ValueError("Trace does not match its condition and requested initial state")
                rows.append(assess(env, states[i], trace))
                print(json.dumps(rows[-1]), flush=True)
    finally:
        env.close()
    with args.output.open("x") as f:
        json.dump(
            dict(
                scope=f"{args.traces.parent.name} {arm}. Original plate goal remains the environment goal throughout. Bowl On is separately queried at every physical state after exact action replay.",
                episodes=rows,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
