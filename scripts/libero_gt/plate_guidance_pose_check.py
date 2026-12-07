"""Read plate tilt, support contacts and gripper geometry while replaying a recorded trace."""

import argparse
import csv
from pathlib import Path

import numpy as np
from lp_common import WAM_ROOT, load_init_states, make_env, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output file.")
    task = "put_the_bowl_on_the_stove"
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    states = load_init_states(base / "init_files/libero_goal_task" / f"{task}.pruned_init")
    env = make_env(base / "bddl_files/libero_goal_task" / f"{task}.bddl")
    core = env.env
    rows = []
    try:
        with np.load(args.trace, allow_pickle=False) as z:
            restore(env, states[int(z["init_idx"])])
            sim = core.sim
            model = sim.model
            plate_id = core.obj_body_id["plate_1"]
            object_ids = [core.obj_body_id[str(name)] for name in z["obj_names"]]
            geoms = core.robots[0].gripper.important_geoms
            pad_ids = [model.geom_name2id(geoms[n][0]) for n in ("left_fingerpad", "right_fingerpad")]
            plate_geoms = {model.geom_name2id(n) for n in core.objects_dict["plate_1"].contact_geoms}
            names = [model.geom_id2name(i) or f"unnamed_{i}" for i in range(model.ngeom)]
            xyz = z["obj_pos"]
            actions = z["actions"]
            left = z["left_pad_contact"]
            right = z["right_pad_contact"]
            target = z["stove_site_xyz"]
            normal0 = sim.data.body_xmat[plate_id].reshape(3, 3)[:, 2].copy()
            if normal0[2] < 0.999:
                raise ValueError("The plate did not start flat with local +Z as its normal.")
            starting_z = sim.data.body_xpos[plate_id, 2]
            for step in range(len(actions) + 1):
                if step:
                    env.step(actions[step - 1])
                if not np.array_equal(sim.data.body_xpos[object_ids], xyz[step]):
                    raise ValueError(f"Replay divergence at {step}.")
                normal = sim.data.body_xmat[plate_id].reshape(3, 3)[:, 2]
                plate = sim.data.body_xpos[plate_id]
                l, r = sim.data.geom_xpos[pad_ids]
                delta = target[step] - plate
                partners = set()
                for c in sim.data.contact[: sim.data.ncon]:
                    a, b = int(c.geom1), int(c.geom2)
                    if a in plate_geoms and b not in plate_geoms:
                        partners.add(names[b])
                    if b in plate_geoms and a not in plate_geoms:
                        partners.add(names[a])
                rows.append(
                    dict(
                        step=step,
                        command="" if not step else int(actions[step - 1, -1]),
                        tilt_deg=float(np.rad2deg(np.arccos(np.clip(normal[2], -1.0, 1.0)))),
                        plate_rise_cm=float(100 * (plate[2] - starting_z)),
                        target_dx_cm=float(100 * delta[0]),
                        target_dy_cm=float(100 * delta[1]),
                        target_dz_cm=float(100 * delta[2]),
                        pad_center_span_cm=float(100 * np.linalg.norm(l - r)),
                        jaw_vertical_component=float((r - l)[2] / np.linalg.norm(r - l)),
                        midpad_to_plate_cm=float(100 * np.linalg.norm((l + r) / 2 - plate)),
                        left_pad_contact=int(left[step]),
                        right_pad_contact=int(right[step]),
                        plate_contact_geoms="|".join(sorted(partners)),
                    )
                )
    finally:
        env.close()
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
