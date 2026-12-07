"""Replay unchanged simulator actions to verify physical finger motion and gripper sign."""

import argparse
import json
from pathlib import Path

import numpy as np

from lp_common import WAM_ROOT, load_init_states, make_env, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Root of the completed guidance study traces")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output file.")
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    task = "put_the_bowl_on_the_stove"
    states = load_init_states(base / "init_files/libero_goal_task" / f"{task}.pruned_init")
    env = make_env(base / "bddl_files/libero_goal_task" / f"{task}.bddl")
    core = env.env
    results = {}
    try:
        for source, init, last in [
            ("heldout/A", 5, 110),
            ("pickup_probe/KR", 2, 200),
            ("pickup_probe/KG", 3, 200),
        ]:
            with np.load(args.run / source / f"init{init:02d}.npz", allow_pickle=False) as trace:
                obs = restore(env, states[init])
                gripper = core.robots[0].gripper
                pad_ids = [
                    core.sim.model.geom_name2id(gripper.important_geoms[side][0])
                    for side in ("left_fingerpad", "right_fingerpad")
                ]
                objects = [core.obj_body_id[str(name)] for name in trace["obj_names"]]
                expected = trace["obj_pos"]
                plate = trace["plate_xyz"]
                bowl = trace["bowl_xyz"]
                actions = trace["actions"]
                samples = []
                for step in range(last + 1):
                    action = actions[step - 1] if step else None
                    if step:
                        obs, _, _, _ = env.step(action)
                    if not np.array_equal(expected[step], core.sim.data.body_xpos[objects]):
                        raise ValueError(f"Simulator diverged from {source}, start {init}, step {step}.")
                    left, right = core.sim.data.geom_xpos[pad_ids]
                    joints = obs["robot0_gripper_qpos"]
                    samples.append(
                        dict(
                            t=step,
                            command=None if action is None else float(action[-1]),
                            pad_center_separation_cm=float(np.linalg.norm(left - right) * 100),
                            joint_separation_cm=float((joints[0] - joints[1]) * 100),
                            plate_rise_cm=float((plate[step, 2] - plate[0, 2]) * 100),
                            bowl_rise_cm=float((bowl[step, 2] - bowl[0, 2]) * 100),
                        )
                    )
                results[f"{source}/init{init:02d}"] = dict(
                    matching_object_states=last + 1, gripper_class=type(gripper).__name__, samples=samples
                )
    finally:
        env.close()
    with args.out.open("x") as f:
        json.dump(
            dict(units="cm; pad center separation, not clear inner jaw opening", traces=results),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
