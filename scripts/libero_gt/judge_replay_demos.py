"""Stage 1 of the judge validation: replay real demos (known answer) and export what the judge needs.

For every demo of every original task of a suite:
  frame 0 : judging points of the scene (lp_common.scene_points, same rule as the GT table),
            tracker queries on the hand body (lp_common.hand_query_points), EEF grip-site projection
  frames  : every `--stride`-th stored state (FastWAM video rate = 1 frame per 4 actions) rendered with the
            FastWAM preprocessing, GT EEF projection, GT tracks of the hand points (+ visibility from depth)
  answer  : first-reach entity of the task (the same definition as the GT table), first gripper-close step
Output: <out>/<suite>__<task>.npz
"""
import argparse
import os

import h5py
import numpy as np

from build_gt_table import FIRST_REACH_ORIGINAL, first_reach
from lp_common import (CAMERA, RENDER_RES, WAM_ROOT, camera_params, dumps, hand_query_points, make_env, parse_bddl,
                       project_world_to_model, project_world_to_raw, raw_to_model_image, reach_points, scene_points)


def set_state(env, state):
    sim = env.env.sim
    sim.set_state_from_flattened(state)
    sim.forward()
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["libero_goal", "libero_object"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--num-demos", type=int, default=50)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(WAM_ROOT, "results", "libero_gt", "judge_check", "data"))
    args = ap.parse_args()
    from libero.libero import get_libero_path

    os.makedirs(args.out, exist_ok=True)
    for suite in args.suites:
        ddir = os.path.join(get_libero_path("datasets"), suite)
        for fn in sorted(os.listdir(ddir)):
            task = fn[:-len("_demo.hdf5")]
            out = os.path.join(args.out, f"{suite}__{task}.npz")
            if (args.tasks and task not in args.tasks) or os.path.exists(out):
                continue
            bddl = os.path.join(get_libero_path("bddl_files"), suite, task + ".bddl")
            goal = parse_bddl(bddl)["goal"]
            env = make_env(bddl)
            env.seed(0)
            env.reset()
            h5 = h5py.File(os.path.join(ddir, fn), "r")
            rec = dict(video=[], eef_uv=[], hand_gt=[], hand_vis=[], steps=[], query_uv=[], points=[], t_close=[],
                       demo=[], n_steps=[])
            answer = None
            for k in range(min(args.num_demos, len(h5["data"]))):
                g = h5["data"][f"demo_{k}"]
                states, actions = g["states"][()], g["actions"][()]
                sim = set_state(env, states[0])
                pts = scene_points(env)
                to_reach = {e["of"]: n for n, e in reach_points(env).items()}
                fr = first_reach(goal, FIRST_REACH_ORIGINAL.get(task))
                answer = to_reach.get(fr, fr)
                hq = hand_query_points(env)
                site = env.env.robots[0].eef_site_id
                close = np.nonzero(actions[:, -1] > 0)[0]
                vid, eef, hgt, hvis, steps = [], [], [], [], list(range(0, len(states), args.stride))
                for t in steps:
                    sim = set_state(env, states[t])
                    cam = camera_params(sim)
                    rgb, d = sim.render(camera_name=CAMERA, width=RENDER_RES, height=RENDER_RES, depth=True)
                    ext = sim.model.stat.extent
                    near, far = sim.model.vis.map.znear * ext, sim.model.vis.map.zfar * ext
                    depth = near / (1.0 - d * (1.0 - near / far))
                    vid.append(raw_to_model_image(rgb))
                    u, v, _, _ = project_world_to_model(cam, sim.data.site_xpos[site])
                    eef.append([u[0], v[0]])
                    R = sim.data.body_xmat[hq["body_ids"]].reshape(-1, 3, 3)
                    world = sim.data.body_xpos[hq["body_ids"]] + np.einsum("nij,nj->ni", R, hq["local"])
                    u, v, z, inf = project_world_to_model(cam, world)
                    ur, vr, _ = project_world_to_raw(cam, world)
                    rr = np.clip(vr.astype(int), 0, RENDER_RES - 1)
                    cc = np.clip(ur.astype(int), 0, RENDER_RES - 1)
                    hgt.append(np.stack([u, v], 1))
                    hvis.append(inf & (np.abs(depth[rr, cc] - z) < 0.01))
                rec["video"].append(np.array(vid))
                rec["eef_uv"].append(np.array(eef))
                rec["hand_gt"].append(np.array(hgt))
                rec["hand_vis"].append(np.array(hvis))
                rec["steps"].append(np.array(steps))
                rec["query_uv"].append(hq["uv"])
                rec["points"].append(dumps({n: dict(kind=o["kind"], uv=o["uv"], in_frame=o["in_frame"],
                                                    visible_px=o.get("visible_px")) for n, o in pts.items()}))
                rec["t_close"].append(int(close[0]) if len(close) else -1)
                rec["demo"].append(k)
                rec["n_steps"].append(len(states))
            env.close()
            lens = np.array([len(v) for v in rec["video"]])
            np.savez_compressed(
                out, suite=suite, task=task, answer=answer, stride=args.stride, lens=lens,
                video=np.concatenate(rec["video"]), eef_uv=np.concatenate(rec["eef_uv"]),
                hand_gt=np.concatenate(rec["hand_gt"]), hand_vis=np.concatenate(rec["hand_vis"]),
                steps=np.concatenate(rec["steps"]), query_uv=np.array(rec["query_uv"]), points=np.array(rec["points"]),
                t_close=np.array(rec["t_close"]), demo=np.array(rec["demo"]), n_steps=np.array(rec["n_steps"]))
            print(f"[ok] {suite} {task}: {len(lens)} demos, answer={answer}, frames/demo median {int(np.median(lens))}, "
                  f"first close step median {int(np.median(rec['t_close']))}", flush=True)


if __name__ == "__main__":
    main()
