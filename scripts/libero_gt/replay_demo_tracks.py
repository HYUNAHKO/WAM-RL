"""Replay LIBERO demos in the simulator and export exact 2D tracks of gripper SURFACE points.

For each demo: restore every stored MuJoCo state, render agentview at 256, apply the FastWAM
preprocessing (rot180 + resize 224). At frame 0 visible pixels of the gripper are back-projected
with the depth buffer to 3D, attached to the body that owns them, and then followed through the
episode with the body poses. This gives ground-truth tracks + visibility for a point tracker.

Also exported: the projection of the EEF grip site (robot0_eef_pos), i.e. the "naive" query.
"""
import argparse
import os

import h5py
import numpy as np

from lp_common import (CAMERA, MODEL_RES, RENDER_RES, WAM_ROOT, camera_params, make_env,
                       project_world_to_model, project_world_to_raw, raw_to_model_image, raw_to_model_uv)


def real_depth(sim, d):
    ext = sim.model.stat.extent
    near, far = sim.model.vis.map.znear * ext, sim.model.vis.map.zfar * ext
    return near / (1.0 - d * (1.0 - near / far))


def render_all(env):
    """RGB obs (raw), metric depth (raw), geom-id map (raw)."""
    import mujoco

    sim = env.env.sim
    rgb, d = sim.render(camera_name=CAMERA, width=RENDER_RES, height=RENDER_RES, depth=True)
    seg = sim.render(camera_name=CAMERA, width=RENDER_RES, height=RENDER_RES, segmentation=True)
    geom = np.where(seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 1], -1)
    return rgb, real_depth(sim, d), geom


def backproject_raw(cam, cols, rows, depth):
    f = 0.5 * cam["res"] / np.tan(np.deg2rad(cam["fovy"]) / 2.0)
    u, v = cols + 0.5, rows + 0.5
    pc = np.stack([(u - cam["res"] / 2) / f * depth, (v - cam["res"] / 2) / f * depth, -depth], -1)
    return cam["pos"] + pc @ cam["rot"].T


def fps_pixels(cols, rows, k, rng):
    pts = np.stack([cols, rows], 1).astype(np.float64)
    idx = [int(rng.integers(len(pts)))]
    dist = np.linalg.norm(pts - pts[idx[0]], axis=1)
    while len(idx) < min(k, len(pts)):
        idx.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    return np.array(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--demos", nargs="+", type=int, default=[0])
    ap.add_argument("--num-points", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(WAM_ROOT, "results", "libero_gt", "cotracker_check"))
    args = ap.parse_args()
    from libero.libero import get_libero_path

    bddl = os.path.join(get_libero_path("bddl_files"), args.suite, args.task + ".bddl")
    h5 = h5py.File(os.path.join(get_libero_path("datasets"), args.suite, args.task + "_demo.hdf5"), "r")
    os.makedirs(args.out, exist_ok=True)
    env = make_env(bddl)
    env.seed(0)
    env.reset()
    rng = np.random.default_rng(0)
    for k in args.demos:
        g = h5["data"][f"demo_{k}"]
        states = g["states"][()]
        stored = g["obs"]["agentview_rgb"][()]           # 128x128 frames stored in the demo file
        frames, gt, vis, eef_uv, eef_xyz = [], [], [], [], []
        pts_local = body_ids = q_uv = None
        replay_mae = []
        for t in range(len(states)):
            obs = env.set_init_state(states[t])
            sim = env.env.sim
            cam = camera_params(sim)
            rgb, depth, geom = render_all(env)
            frames.append(raw_to_model_image(rgb))
            if t % 20 == 0:   # does our replay reproduce the stored demo frame? (stored = raw buffer flipped vertically)
                small = rgb.reshape(128, 2, 128, 2, 3).mean((1, 3))
                replay_mae.append([float(np.abs(small - stored[t]).mean()), float(np.abs(small[::-1] - stored[t]).mean()),
                                   float(np.abs(small[::-1, ::-1] - stored[t]).mean())])
            if t == 0:
                gb = np.asarray(sim.model.geom_bodyid)
                names = [sim.model.body_id2name(b) or "" for b in range(sim.model.nbody)]
                is_grip = np.array([n.startswith("gripper0") for n in names])
                m = (geom >= 0) & is_grip[gb[np.clip(geom, 0, None)]]
                # stay 2 px away from the mask border so the query sits on the surface, not on an edge
                er = m.copy()
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        er &= np.roll(np.roll(m, dy, 0), dx, 1)
                # half of the points on the fingers (the part that touches objects), half on the hand
                is_finger = np.array(["finger" in n for n in names])
                fm = (geom >= 0) & is_finger[gb[np.clip(geom, 0, None)]]
                fe = fm & np.roll(fm, 1, 0) & np.roll(fm, -1, 0) & np.roll(fm, 1, 1) & np.roll(fm, -1, 1)
                fr, fc = np.nonzero(fe if fe.sum() >= args.num_points // 2 else fm)
                hr, hc = np.nonzero(er & ~fm if (er & ~fm).sum() >= args.num_points else m & ~fm)
                fs = fps_pixels(fc, fr, args.num_points // 2, rng) if len(fr) else np.array([], dtype=int)
                hs = fps_pixels(hc, hr, args.num_points - len(fs), rng)
                rows, cols = np.concatenate([fr[fs], hr[hs]]), np.concatenate([fc[fs], hc[hs]])
                world = backproject_raw(cam, cols, rows, depth[rows, cols])
                body_ids = gb[geom[rows, cols]]
                R = sim.data.body_xmat[body_ids].reshape(-1, 3, 3)
                pts_local = np.einsum("nji,nj->ni", R, world - sim.data.body_xpos[body_ids])
                q_uv = np.stack(raw_to_model_uv(cols + 0.5, rows + 0.5), 1)
                point_bodies = [names[b] for b in body_ids]
            R = sim.data.body_xmat[body_ids].reshape(-1, 3, 3)
            world = sim.data.body_xpos[body_ids] + np.einsum("nij,nj->ni", R, pts_local)
            u, v, d, inf = project_world_to_model(cam, world)
            ur, vr, _ = project_world_to_raw(cam, world)
            rr, cc = np.clip(vr.astype(int), 0, RENDER_RES - 1), np.clip(ur.astype(int), 0, RENDER_RES - 1)
            visible = inf & (np.abs(depth[rr, cc] - d) < 0.01)   # nothing closer than 1 cm in front of the point
            gt.append(np.stack([u, v], 1))
            vis.append(visible)
            e = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            eu, ev, _, _ = project_world_to_model(cam, e)
            eef_uv.append([eu[0], ev[0]])
            eef_xyz.append(e)
        gt, vis = np.array(gt), np.array(vis)
        err0 = np.linalg.norm(gt[0] - q_uv, axis=1).max()
        out = os.path.join(args.out, f"{args.suite}__{args.task}__demo{k}.npz")
        np.savez_compressed(out, video=np.array(frames), query_uv=q_uv, gt_tracks=gt, gt_vis=vis,
                            eef_uv=np.array(eef_uv), eef_xyz=np.array(eef_xyz), point_bodies=np.array(point_bodies),
                            replay_mae=np.array(replay_mae))
        mae = np.array(replay_mae).mean(0)
        print(f"[ok] {out}  T={len(states)} N={len(q_uv)}  reproj err at t0 = {err0:.3f} px  "
              f"GT visible frac = {vis.mean():.2f}  replay MAE vs stored 128px frame "
              f"(raw / vflip / rot180) = {mae.round(2).tolist()}  bodies={sorted(set(point_bodies))}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
