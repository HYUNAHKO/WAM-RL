"""Prepare and physically validate a graded, target-only translation before policy evaluation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from lp_common import load_init_states, make_env, parse_bddl, restore


def check_state(env, state, target):
    restore(env, state)
    core = env.env
    sim = core.sim
    body = core.obj_body_id[target]
    others = [name for name in core.obj_body_id if name != target]
    contacts = sorted(
        name
        for name, obj in core.objects_dict.items()
        if name != target and core.check_contact(core.objects_dict[target], obj)
    )
    contacts.extend(
        name
        for name, obj in core.fixtures_dict.items()
        if core.check_contact(core.objects_dict[target], obj)
    )
    hand = core.robots[0].gripper
    if core.check_contact(hand, core.objects_dict[target]):
        contacts.append("robot_gripper")
    return dict(
        target=sim.data.body_xpos[body].copy(),
        quaternion=sim.data.body_xquat[body].copy(),
        others=np.asarray([sim.data.body_xpos[core.obj_body_id[n]].copy() for n in others]),
        goal=bool(core._check_success()),
        contacts=contacts,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("bddl", "states", "source-config", "out"):
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--fraction", type=float, required=True, choices=(0.3333333333333333, 0.5))
    ap.add_argument("--inits", type=int, nargs="+", required=True)
    args = ap.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    task = parse_bddl(args.bddl)
    target = task["goal"][0][1]
    source = args.source_config.read_text()
    part = source[source.rindex("(:initial_pose") :]
    config_target = re.search(r"\(:target\s+([^\s)]+)", part).group(1)
    match = re.search(r"\(:delta_xy\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)", part)
    if (
        config_target != target
        or "(:enabled true)" not in part
        or "(:mode delta_xy_yaw)" not in part
        or not match
    ):
        raise ValueError("The reference position configuration does not describe this target.")
    delta = args.fraction * np.asarray([float(match[1]), float(match[2])])
    source_states = load_init_states(args.states)
    if len(set(args.inits)) != len(args.inits) or any(
        index < 0 or index >= len(source_states) for index in args.inits
    ):
        raise ValueError(
            f"Supply distinct initial-state indices between 0 and {len(source_states) - 1}."
        )
    env = make_env(args.bddl)
    manifest = dict(
        label="synthetic, fraction of published XY translation; yaw unchanged",
        applied_xy_m=delta.tolist(),
        published_xy_m=(delta / args.fraction).tolist(),
        applied_yaw=0,
        target=target,
        source_config_sha256=hashlib.sha256(args.source_config.read_bytes()).hexdigest(),
        source_init_sha256=hashlib.sha256(args.states.read_bytes()).hexdigest(),
        init_ids=args.inits,
        validated={},
    )
    try:
        check_state(env, source_states[args.inits[0]], target)
        core = env.env
        model = core.sim.model
        lo, hi = model.get_joint_qpos_addr(core.objects_dict[target].joints[0])
        if hi - lo != 7 or source_states.shape[1] != 1 + model.nq + model.nv:
            raise ValueError("Expected a free joint and a complete MuJoCo flattened state.")
        # MuJoCo serializes time, qpos, then qvel. Preserve the full layout and reference index domain.
        states = np.asarray(source_states).copy()
        for idx in args.inits:
            states[idx, 1 + lo : 3 + lo] += delta
            mask = np.ones(len(states[idx]), dtype=bool)
            mask[1 + lo : 3 + lo] = False
            if not np.array_equal(states[idx, mask], source_states[idx, mask]):
                raise ValueError("An unintended simulation coordinate changed before reset.")
            before = check_state(env, source_states[idx], target)
            after = check_state(env, states[idx], target)
            xy_shift = after["target"][:2] - before["target"][:2]
            other_shift = np.linalg.norm(after["others"] - before["others"], axis=1).max()
            if (
                before["goal"]
                or after["goal"]
                or before["contacts"]
                or after["contacts"]
                or not np.allclose(delta, xy_shift, atol=0.001)
                or other_shift > 0.001
                or abs(np.dot(before["quaternion"], after["quaternion"])) < 0.999
            ):
                raise ValueError(
                    f"Unstable or colliding reset for {idx}: {xy_shift}, {other_shift}, {after['contacts']}"
                )
            manifest["validated"][idx] = dict(
                before_xyz=before["target"].tolist(),
                after_xyz=after["target"].tolist(),
                measured_xy_m=xy_shift.tolist(),
                max_other_object_shift_m=float(other_shift),
                initial_object_or_fixture_contacts=after["contacts"],
                initial_goal=False,
                initial_target_quaternion_dot=float(
                    abs(np.dot(before["quaternion"], after["quaternion"]))
                ),
            )
        args.out.mkdir(parents=True)
        with (args.out / "initial_states.pruned_init").open("xb") as fp:
            torch.save(states, fp)
        with (args.out / "geometry.json").open("x") as fp:
            json.dump(manifest, fp, indent=2)
    finally:
        env.close()


if __name__ == "__main__":
    main()
