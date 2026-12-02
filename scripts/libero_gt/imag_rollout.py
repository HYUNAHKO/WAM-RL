"""Closed-loop rollouts, simulator side (liberopro env). Same episode loop as FastWAM eval_libero_single.py:
reset -> set_init_state -> 30 wait steps -> [infer 32 actions, execute 10] ... up to 400 steps; success = changed goal.

Arms (name = <mode>_<prompt>)
  idm_instructed, ff_instructed : changed instruction as the prompt, IDM / first_frame inference
  idm_original                  : original instruction as the prompt (what the unmodified eval code does)
Per episode <out>/<arm>/<condition>__init<k>.npz
  success (changed goal), orig_success (original goal ever satisfied), n_steps
  frames (agentview 224, every 4 env steps), eef_uv / gripper per step
  obj_names, obj_pos (T, N, 3): object positions per step -> which object moved first
  imag_video (K, 9, 224, 448, 3), imag_step, imag_query_uv (K, 8, 2), imag_eef_uv (K, 2): imagination at the
  replans that start at env steps 0, 10, ..., < --imag-until (IDM arms)
"""
import argparse
import os
from multiprocessing.connection import Client

import numpy as np
import pandas as pd

from lp_common import (DUMMY_ACTION, ENV_SEED, NUM_STEPS_WAIT, WAM_ROOT, camera_params, fastwam_center_crop_resize,
                       hand_query_points, load_init_states, make_env, parse_bddl, project_world_to_model,
                       raw_to_model_image)

ARMS = {"idm_instructed": ("idm", "instruction"), "ff_instructed": ("first_frame", "instruction"),
        "idm_original": ("idm", "original_instruction"),
        # X5 test-time selection (changed instruction, IDM):
        #  idm_selx4     one seed for the whole episode, the first seed whose 2-chunk imagination was judged faithful
        #                in X4 (bestofn_rows.csv); 42 when none was
        #  idm_selonline at the first two inferences (env steps 0, 10) imagine with 8 seeds, take the seed whose imagined
        #                gripper ends nearest the instructed point relative to the original one; keep the 2nd choice
        "idm_selx4": ("idm", "instruction"), "idm_selonline": ("idm", "instruction")}
ONLINE_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7]
# intervention: idm_neggd_w<w> = changed instruction + negative-prompt guidance on the VIDEO stage with the original
# instruction as the negative branch, v = v(changed) + w (v(changed) - v(original)); the action expert is untouched
for _w in (1, 2, 3, 5):
    ARMS[f"idm_neggd_w{_w}"] = ("idm", "instruction")
# N4 intervention: idm_inj_a<amp>_s<spatial> = changed instruction + cross-attention injection on the VIDEO stage (object-word
# tokens: +amp everywhere, +spatial around the instructed object's CURRENT pixel, from the simulator); action expert untouched
for _a, _s in ((5, 6), (5, 0), (2, 3)):
    ARMS[f"idm_inj_a{_a}_s{_s}"] = ("idm", "instruction")


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def goal_true(e, goal):
    try:
        return bool(all(e._eval_predicate(list(g)) for g in goal))
    except Exception:
        return False


def episode(env, init_state, text, mode, conn, orig_goal, max_steps, replan, imag_until, seed=42, scorer=None, cfg=1.0, neg_text="", inject=None, full_until=0, place=None, lite=False):
    e = env.env
    env.seed(ENV_SEED)
    env.reset()
    obs = env.set_init_state(init_state)
    if place:                       # final/4: move objects to given table positions (x, y) before the wait steps
        for nm, xy in place.items():
            j = e.objects_dict[nm].joints[0]
            q = e.sim.data.get_joint_qpos(j).copy()
            q[:2] = xy
            e.sim.data.set_joint_qpos(j, q)
        e.sim.forward()
    for _ in range(NUM_STEPS_WAIT):
        obs, _, done, _ = env.step(DUMMY_ACTION)
    names = list(e.obj_body_id)
    bids = [e.obj_body_id[n] for n in names]
    site = e.robots[0].eef_site_id
    rec = dict(frames=[], eef_uv=[], gripper=[], obj_pos=[], imag_video=[], imag_step=[], imag_query_uv=[], imag_eef_uv=[],
               seed_used=[], sel_scores=[])
    pending, done, orig_ok, t = [], False, False, 0

    def eef_uv():
        u, v, _, _ = project_world_to_model(camera_params(e.sim), e.sim.data.site_xpos[site])
        return [float(u[0]), float(v[0])]

    rec.update(full_rgb=[], full_state=[], full_action=[])

    def model_input():
        rgb = np.concatenate([raw_to_model_image(obs["agentview_image"]),
                              fastwam_center_crop_resize(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))], 1)
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]]).astype(np.float32)
        return rgb, state

    while t < max_steps:
        if t <= full_until and full_until > 0:      # training-format log: model input (2 cams) + state at EVERY env step
            fr, fs = model_input()
            rec["full_rgb"].append(fr)
            rec["full_state"].append(fs)
        if t % 4 == 0 and (not lite or t == 0):
            rec["frames"].append(raw_to_model_image(obs["agentview_image"]))
        rec["eef_uv"].append(eef_uv())
        rec["obj_pos"].append(e.sim.data.body_xpos[bids].copy())
        if not pending:
            rgb = np.concatenate([raw_to_model_image(obs["agentview_image"]),
                                  fastwam_center_crop_resize(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))], 1)
            state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"]]).astype(np.float32)
            want = mode == "idm" and t < imag_until
            inj = None
            if inject:
                u, v, _, _ = project_world_to_model(camera_params(e.sim), e.sim.data.body_xpos[e.obj_body_id[inject["name"]]])
                inj = dict(words=inject["words"], amp=inject["amp"], spatial=inject["spatial"],
                           uv=[float(np.clip(u[0], 0, 223)), float(np.clip(v[0], 0, 223))])
            if scorer is not None and t in (0, 10):
                q, e0, best = hand_query_points(env)["uv"], eef_uv(), None
                sc = []
                for sd in ONLINE_SEEDS:
                    conn.send(dict(rgb=rgb, state=state, text=text, mode=mode, want_video=True, seed=sd))
                    cand = conn.recv()
                    sc.append(scorer(cand["video"], q, e0))
                    if best is None or sc[-1] < min(sc[:-1]):
                        best = cand
                seed = ONLINE_SEEDS[int(np.argmin(sc))]
                rec["sel_scores"].append(sc)
                rep = best
            else:
                conn.send(dict(rgb=rgb, state=state, text=text, mode=mode, want_video=want, seed=seed, cfg=cfg, neg_text=neg_text, inject=inj))
                rep = conn.recv()
            rec["seed_used"].append(seed)
            pending = rep["action"][:replan].tolist()
            if want:
                rec["imag_video"].append(rep["video"])
                rec["imag_step"].append(t)
                rec["imag_query_uv"].append(hand_query_points(env)["uv"])
                rec["imag_eef_uv"].append(eef_uv())
        a = pending.pop(0)
        rec["gripper"].append(a[-1])
        if t <= full_until and full_until > 0:
            rec["full_action"].append(a)
        obs, _, done, _ = env.step(a)
        t += 1
        orig_ok = orig_ok or goal_true(e, orig_goal)
        if done:
            break
    out = {k: np.array(v) for k, v in rec.items() if len(v)}
    out.update(success=bool(done), orig_success=bool(orig_ok), n_steps=t, obj_names=np.array(names), text=text)
    return out


def main():
    R = os.path.join(WAM_ROOT, "results", "libero_gt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--table", default=os.path.join(R, "gt_all24", "gt_table_imagination_main16.csv"))
    ap.add_argument("--inits", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--out", default=os.path.join(R, "rollouts"))
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], help="index, count")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--imag-until", type=int, default=70)
    ap.add_argument("--lite", action="store_true", help="do not store frames (only the first one); keeps object / EEF tracks")
    ap.add_argument("--place", default=None, help="json {original_task: {init: {object: [x, y]}}}: object placements applied before the wait steps")
    ap.add_argument("--seed", type=int, default=42, help="noise seed used for every inference call of the episode")
    ap.add_argument("--full-until", type=int, default=0, help="also save 2-camera model inputs + state + action at every env step <= this")
    ap.add_argument("--bestofn", default=os.path.join(R, "bestofn", "bestofn_rows.csv"))
    ap.add_argument("--table5", default=os.path.join(R, "gt_all24_5init", "gt_table_imagination_main16.csv"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    df = pd.read_csv(args.table)
    x4, t5, tracker = None, None, None
    if "idm_selx4" in args.arms:
        b = pd.read_csv(args.bestofn)
        b = b[(b.cfg == 1.0) & b.faithful]
        order = {sd: i for i, sd in enumerate([42] + list(range(1, 16)))}
        x4 = {k: min(g.seed, key=order.get) for k, g in b.groupby(["original_task", "init_idx"])}
    if "idm_selonline" in args.arms:
        import json
        import torch
        from judge_eval import estimate_eef
        t5 = pd.read_csv(args.table5).set_index(["original_task", "init_idx"])
        tracker = torch.hub.load(os.path.join(WAM_ROOT, "third_party", "co-tracker"), "cotracker3_offline",
                                 source="local").to(args.device).eval()

        def make_scorer(task, k):
            rr = t5.loc[(task, k)]
            pI, pO = np.array(json.loads(rr.first_reach_instructed_uv)), np.array(json.loads(rr.first_reach_original_uv))

            def scorer(video, q, eef0):
                v = torch.from_numpy(video[:, :, :224]).permute(0, 3, 1, 2)[None].float().to(args.device)
                qq = torch.cat([torch.zeros(len(q), 1), torch.tensor(q).float()], 1)[None].to(args.device)
                with torch.no_grad():
                    tr, vi = tracker(v, queries=qq)
                end = estimate_eef(tr[0].cpu().numpy(), vi[0].cpu().numpy().astype(bool), np.array(eef0))[-1]
                return float(np.linalg.norm(end - pI) - np.linalg.norm(end - pO))
            return scorer
    if args.conditions:
        df = df[df.original_task.isin(args.conditions)]
    PLACE = {}
    if args.place:
        import json as _json
        PLACE = _json.load(open(args.place))
    conn = Client(("127.0.0.1", args.port), authkey=b"imag")
    for j, r in enumerate(df.itertuples()):
        if j % args.shard[1] != args.shard[0]:
            continue
        env = make_env(os.path.join(WAM_ROOT, r.bddl_file))
        states = load_init_states(os.path.join(WAM_ROOT, r.init_file))
        from libero.libero import get_libero_path
        orig_goal = parse_bddl(os.path.join(get_libero_path("bddl_files"), r.suite, r.original_task + ".bddl"))["goal"]
        for arm in args.arms:
            mode, col = ARMS[arm]
            os.makedirs(os.path.join(args.out, arm), exist_ok=True)
            for k in args.inits:
                out = os.path.join(args.out, arm, f"{r.suite}__{r.original_task}__init{k:02d}.npz")
                if os.path.exists(out):
                    continue
                kw = {"seed": args.seed, "lite": args.lite}
                if PLACE:
                    pl = PLACE.get(r.original_task, {}).get(str(k))
                    if pl is None:
                        continue
                    kw["place"] = pl
                if arm == "idm_selx4":
                    kw["seed"] = int(x4.get((r.original_task, k), 42))
                if arm.startswith("idm_neggd_w"):
                    kw.update(cfg=1.0 + float(arm.split("_w")[1]), neg_text=str(r.original_instruction))
                if arm.startswith("idm_inj_"):
                    words = str(r.first_reach_instructed).rsplit("_", 1)[0].replace("_", " ")
                    inst = str(r.instruction)
                    k0 = inst.lower().index(words)
                    kw["inject"] = dict(name=str(r.first_reach_instructed), words=inst[k0:k0 + len(words)],
                                        amp=float(arm.split("_a")[1].split("_s")[0]), spatial=float(arm.split("_s")[1]))
                if arm == "idm_selonline":
                    kw["scorer"] = make_scorer(r.original_task, k)
                res = episode(env, states[k], str(getattr(r, col)), mode, conn, orig_goal, args.max_steps, args.replan,
                              args.imag_until, full_until=args.full_until, **kw)
                np.savez_compressed(out, suite=r.suite, original_task=r.original_task, arm=arm, init_idx=k, **res)
                print(f"[ok] {arm} {r.original_task} init{k} success={res['success']} orig_success={res['orig_success']} "
                      f"steps={res['n_steps']}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
