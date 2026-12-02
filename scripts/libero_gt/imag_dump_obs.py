"""Imagination test, stage 1 (liberopro env): dump the first observation of every table row.

Same reset / init state / 30 wait steps as the GT table (lp_common.restore), so the saved obs is exactly the
frame the judging points were computed on. Output: one npz with the raw 256 px agentview + wrist images and
the proprio fields FastWAM's eval reads (robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos).
"""
import argparse
import os

import numpy as np
import pandas as pd

from lp_common import WAM_ROOT, load_init_states, make_env, restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=os.path.join(WAM_ROOT, "results", "libero_gt", "gt_all24_5init",
                                                    "gt_table_imagination_main16.csv"))
    ap.add_argument("--out", default=os.path.join(WAM_ROOT, "results", "libero_gt", "imagination", "obs_main16.npz"))
    args = ap.parse_args()
    df = pd.read_csv(args.table)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rec = dict(condition_id=[], agentview=[], wrist=[], eef_pos=[], eef_quat=[], gripper_qpos=[])
    for bddl, g in df.groupby("bddl_file", sort=False):
        env = make_env(os.path.join(WAM_ROOT, bddl))
        for r in g.itertuples():
            states = load_init_states(os.path.join(WAM_ROOT, r.init_file))
            obs = restore(env, states[int(r.init_idx)], int(r.env_seed), int(r.num_steps_wait))
            rec["condition_id"].append(r.condition_id)
            rec["agentview"].append(obs["agentview_image"].copy())
            rec["wrist"].append(obs["robot0_eye_in_hand_image"].copy())
            rec["eef_pos"].append(obs["robot0_eef_pos"].copy())
            rec["eef_quat"].append(obs["robot0_eef_quat"].copy())
            rec["gripper_qpos"].append(obs["robot0_gripper_qpos"].copy())
            print("[ok]", r.condition_id, flush=True)
        env.close()
    np.savez_compressed(args.out, **{k: np.array(v) for k, v in rec.items()})
    print("saved", args.out, len(rec["condition_id"]))


if __name__ == "__main__":
    main()
