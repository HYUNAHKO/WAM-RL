"""X4 best-of-N / X2' CFG sweep, simulator side (liberopro env): 2-chunk imagination per (condition, init, seed, cfg).

Per job: reset -> init state -> 30 wait steps -> IDM inference at env steps 0, 10, 20 (execute 10 actions each) and at
step 30 (no execution). Prompt = changed instruction; the same seed is used for all four calls (as the release eval
does with 42). Saved: agentview half of the imagination at steps 0 and 30, hand query points and EEF pixel at both.
<out>/<condition_id>__s<seed>__c<cfg>.npz
"""
import argparse
import os
from multiprocessing.connection import Client

import numpy as np
import pandas as pd

from imag_rollout import quat2axisangle
from lp_common import (DUMMY_ACTION, ENV_SEED, NUM_STEPS_WAIT, WAM_ROOT, camera_params, fastwam_center_crop_resize,
                       hand_query_points, load_init_states, make_env, project_world_to_model, raw_to_model_image)


def run(env, init_state, text, conn, seed, cfg, neg_text="", remove=None, inject=None):
    e = env.env
    env.seed(ENV_SEED)
    env.reset()
    obs = env.set_init_state(init_state)
    if remove:                      # N2: take one object out of the scene (10 m away) before the wait steps
        j = e.objects_dict[remove].joints[0]
        q = e.sim.data.get_joint_qpos(j).copy()
        q[:3] = [10.0, 10.0, 0.5]
        e.sim.data.set_joint_qpos(j, q)
        e.sim.forward()
    for _ in range(NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    site = e.robots[0].eef_site_id
    rec = dict(video=[], query_uv=[], eef_uv=[], action=[])
    for t in (0, 10, 20, 30):
        rgb = np.concatenate([raw_to_model_image(obs["agentview_image"]),
                              fastwam_center_crop_resize(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))], 1)
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]]).astype(np.float32)
        want = t in (0, 30)
        conn.send(dict(rgb=rgb, state=state, text=text, mode="idm", want_video=want, seed=seed, cfg=cfg, neg_text=neg_text, inject=inject))
        rep = conn.recv()
        rec["action"].append(rep["action"])
        if want:
            u, v, _, _ = project_world_to_model(camera_params(e.sim), e.sim.data.site_xpos[site])
            rec["video"].append(rep["video"][:, :, :224])
            rec["query_uv"].append(hand_query_points(env)["uv"])
            rec["eef_uv"].append([float(u[0]), float(v[0])])
        if t == 30:
            break
        for a in rep["action"][:10]:
            obs, _, _, _ = env.step(a.tolist())
    return {k: np.array(v) for k, v in rec.items()}


def main():
    R = os.path.join(WAM_ROOT, "results", "libero_gt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--table", default=os.path.join(R, "gt_all24_5init", "gt_table_imagination_main16.csv"))
    ap.add_argument("--out", default=os.path.join(R, "bestofn", "runs"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42] + list(range(1, 16)))
    ap.add_argument("--cfgs", nargs="+", type=float, default=[2, 3, 5, 7], help="extra CFG scales, run with seed 42")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--neg-original", action="store_true",
                    help="B: negative branch = ORIGINAL instruction, every seed x every cfg (cfg = 1 + w); files get __negorig")
    ap.add_argument("--remove-original", action="store_true", help="N2: remove the original target object (first_reach_original)")
    ap.add_argument("--inject", nargs="*", default=None,
                    help="N4: attention-injection variants 'amp,spatial' (e.g. 2,0 0,3 5,6), seed x variant; files get __inj<amp>_<spatial>")
    args = ap.parse_args()
    df = pd.read_csv(args.table)
    os.makedirs(args.out, exist_ok=True)
    conn = Client(("127.0.0.1", args.port), authkey=b"imag")
    jobs = [(s, 1.0) for s in args.seeds] + [(42, c) for c in args.cfgs]
    if args.neg_original:
        jobs = [(s, c) for c in args.cfgs for s in args.seeds]
    if args.inject:
        import json
        for j, r in enumerate(df.itertuples()):
            if j % args.shard[1] != args.shard[0]:
                continue
            env = make_env(os.path.join(WAM_ROOT, r.bddl_file))
            states = load_init_states(os.path.join(WAM_ROOT, r.init_file))
            words = str(r.first_reach_instructed).rsplit("_", 1)[0].replace("_", " ")
            inst = str(r.instruction)
            k0 = inst.lower().index(words)
            for var in args.inject:
                amp, spa = (float(v) for v in var.split(","))
                for seed in args.seeds:
                    out = os.path.join(args.out, f"{r.condition_id}__s{seed}__inj{amp:g}_{spa:g}.npz")
                    if os.path.exists(out):
                        continue
                    res = run(env, states[int(r.init_idx)], inst, conn, seed, 1.0,
                              inject=dict(words=inst[k0:k0 + len(words)], uv=json.loads(r.first_reach_instructed_uv), amp=amp, spatial=spa))
                    np.savez_compressed(out, condition_id=r.condition_id, seed=seed, cfg=1.0, amp=amp, spatial=spa, **res)
                    print("[ok]", r.condition_id, seed, var, flush=True)
            env.close()
        return
    env, cur = None, None
    for j, r in enumerate(df.itertuples()):
        if j % args.shard[1] != args.shard[0]:
            continue
        if cur != r.bddl_file:
            if env is not None:
                env.close()
            env, cur = make_env(os.path.join(WAM_ROOT, r.bddl_file)), r.bddl_file
            states = load_init_states(os.path.join(WAM_ROOT, r.init_file))
        for seed, cfg in jobs:
            out = os.path.join(args.out, f"{r.condition_id}__s{seed}__c{cfg:g}{'__negorig' if args.neg_original else ''}.npz")
            if os.path.exists(out):
                continue
            res = run(env, states[int(r.init_idx)], str(r.instruction), conn, seed, cfg,
                      str(r.original_instruction) if args.neg_original else "",
                      remove=str(r.first_reach_original) if args.remove_original else None)
            np.savez_compressed(out, condition_id=r.condition_id, seed=seed, cfg=cfg, **res)
            print("[ok]", r.condition_id, seed, cfg, flush=True)


if __name__ == "__main__":
    main()
