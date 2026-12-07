"""Branch from a native J trace only when the real plate is airborne against both pads."""

import argparse
from multiprocessing.connection import Client
from pathlib import Path
from unittest.mock import patch

import numpy as np

from action_video_guidance import run_j
from lift_rescue_guidance import run_l
from lp_common import WAM_ROOT, load_init_states, make_env
from plate_stove_rollout import TASK, run_episode


def airborne_both_pads(env, data, names):
    plate = names.index("plate_1")
    height = data["obj_pos"][-1][plate][2] - data["obj_pos"][0][plate][2]
    if not (height >= 0.03 and data["left_pad_contact"][-1] and data["right_pad_contact"][-1]):
        return False
    sim = env.env.sim
    table = sim.model.geom_name2id("table_collision")
    geoms = {sim.model.geom_name2id(n) for n in env.env.objects_dict["plate_1"].contact_geoms}
    return not any(
        (c.geom1 == table and c.geom2 in geoms) or (c.geom2 == table and c.geom1 in geoms)
        for c in sim.data.contact[: sim.data.ncon]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--port", type=int, required=True)
    args = cli.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    source = np.load(args.trace, allow_pickle=False)
    if str(source["arm"]) != "J":
        raise ValueError("A verified original J trace is required.")
    root = Path(WAM_ROOT) / "data/libero_pro/root"
    stem = Path("libero_goal_task") / TASK
    states = load_init_states(root / "init_files" / stem.with_suffix(".pruned_init"))
    env = make_env(root / "bddl_files" / stem.with_suffix(".bddl"))
    client = Client(("127.0.0.1", args.port), authkey=b"imag")
    activated = None

    def act(request, conn, env, data, names, step, first_probe=False):
        nonlocal activated
        eligible = airborne_both_pads(env, data, names)
        if activated is None:
            # The original action is used only to reconstruct history up to a
            # live gate. No reference future is available to the active controller.
            if not np.array_equal(data["obj_pos"][-1], source["obj_pos"][step]):
                raise RuntimeError(f"Historical state diverged before the gate at {step}.")
            if not eligible:
                loc = np.flatnonzero(source["replan_steps"] == step)
                if len(loc) != 1:
                    raise ValueError("Missing native prefix.")
                return dict(
                    action=source["predicted_chunks"][loc[0]],
                    guidance=dict(phase="original_J_prefix", bilateral_gate=False),
                )
            activated = step
        rep = (
            run_l(request, conn, env, data, names, step, first_probe)
            if eligible
            else run_j(request, conn, first_probe)
        )
        rep["guidance"] = dict(rep.get("guidance", {}), bilateral_gate=bool(eligible))
        return rep

    try:
        with patch("lift_rescue_guidance.run_l", act):
            record = run_episode(
                env,
                states[int(source["init_idx"])],
                "L",
                int(source["init_idx"]),
                client,
                limit=int(source["max_steps"]),
                record_predictions=False,
            )
        prefix = activated if activated is not None else len(record["actions"])
        for key, n in (
            ("actions", prefix),
            ("obj_pos", prefix + 1),
            ("eef_xyz", prefix + 1),
            ("frames", int((record["frame_steps"] <= prefix).sum())),
        ):
            if not np.array_equal(record[key][:n], source[key][:n]):
                raise RuntimeError(f"Mismatch in prefix {key}.")
        record.update(
            arm="M",
            replayed_native_prefix=prefix,
            new_simulated_controls=len(record["actions"]) - prefix,
        )
        with args.out.open("xb") as out:
            np.savez_compressed(out, **record)
        print(
            f"Saved {args.out}; live activation={activated}; new controls={len(record['actions'])-prefix}"
        )
    finally:
        client.close()
        env.close()
        source.close()


if __name__ == "__main__":
    main()
