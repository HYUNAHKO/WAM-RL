"""Measure signed separating-axis gaps for actual pad/plate collision boxes at replayed states."""

import argparse
import json
from pathlib import Path

import numpy as np

from lp_common import WAM_ROOT, load_init_states, make_env, restore
from plate_stove_rollout import TASK


def box_gap(sim, pad, target):
    if any(int(sim.model.geom_type[i]) != 6 for i in (pad, target)):
        raise ValueError("The separating-axis measurement requires two MuJoCo boxes.")
    first = sim.data.geom_xmat[pad].reshape(3, 3).T
    second = sim.data.geom_xmat[target].reshape(3, 3).T
    axes = np.vstack([first, second, np.cross(first[:, None], second[None, :]).reshape(-1, 3)])
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-8] / lengths[lengths > 1e-8, None]
    radii = (
        np.abs(axes @ first.T) @ sim.model.geom_size[pad]
        + np.abs(axes @ second.T) @ sim.model.geom_size[target]
    )
    separation = np.abs(axes @ (sim.data.geom_xpos[target] - sim.data.geom_xpos[pad])) - radii
    return float(separation.max())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", type=Path, required=True)
    cli.add_argument("--steps", type=int, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    selected = set(args.steps)
    rows = []
    root = Path(WAM_ROOT) / "data/libero_pro/root"
    stem = Path("libero_goal_task") / TASK
    env = make_env(root / "bddl_files" / stem.with_suffix(".bddl"))
    try:
        with np.load(args.trace, allow_pickle=False) as reference:
            actions = reference["actions"]
            plate_xyz = reference["plate_xyz"]
            if min(selected) < 0 or max(selected) > len(actions):
                raise ValueError("Step outside the physical trace.")
            restore(
                env,
                load_init_states(root / "init_files" / stem.with_suffix(".pruned_init"))[
                    int(reference["init_idx"])
                ],
            )
            core = env.env
            sim = core.sim
            obj = core.obj_body_id["plate_1"]
            geoms = [sim.model.geom_name2id(g) for g in core.objects_dict["plate_1"].contact_geoms]
            pads = [
                sim.model.geom_name2id(core.robots[0].gripper.important_geoms[k][0])
                for k in ("left_fingerpad", "right_fingerpad")
            ]
            for t in range(max(selected) + 1):
                if t:
                    env.step(actions[t - 1])
                if not np.array_equal(sim.data.body_xpos[obj], plate_xyz[t]):
                    raise ValueError(f"Replay diverged at {t}.")
                if t not in selected:
                    continue
                gaps = [1000 * min(box_gap(sim, pad, g) for g in geoms) for pad in pads]
                contacts = [bool(reference[k][t]) for k in ("left_pad_contact", "right_pad_contact")]
                rows.append(
                    dict(
                        step=t,
                        pad_contact_left_right=contacts,
                        maximum_separating_axis_gap_mm_left_right=gaps,
                    )
                )
    finally:
        env.close()
    with args.out.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
