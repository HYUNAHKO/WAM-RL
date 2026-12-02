"""Run CoTracker3 (offline) on replayed demo videos and compare with the simulator tracks.

Input: npz files from replay_demo_tracks.py. Two query sets per video:
    surface  = visible gripper surface points picked at frame 0 (exact GT available)
    eef_site = projection of robot0_eef_pos at frame 0 (the naive query; GT = projected grip site)
Metrics are in pixels of the 224x224 model image.
"""
import argparse
import glob
import json
import os
import sys

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

WAM_ROOT = os.environ.get("WAM_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def metrics(pred, pred_vis, gt, gt_vis):
    err = np.linalg.norm(pred - gt, axis=-1)                     # (T, N)
    m = gt_vis
    out = dict(median_err_px=float(np.median(err[m])), mean_err_px=float(err[m].mean()),
               p90_err_px=float(np.percentile(err[m], 90)), final_frame_mean_err_px=float(err[-1].mean()))
    for th in (1, 2, 4, 8, 16):
        out[f"frac_within_{th}px"] = float((err[m] < th).mean())
    out["delta_avg"] = float(np.mean([out[f"frac_within_{th}px"] for th in (1, 2, 4, 8, 16)]))
    out["occlusion_accuracy"] = float((pred_vis == gt_vis).mean())
    out["gt_visible_frac"] = float(gt_vis.mean())
    out["tracks_lost_gt8px_at_end"] = int((err[-1] > 8).sum())
    return out, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(WAM_ROOT, "results", "libero_gt", "cotracker_check"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    repo = os.path.join(WAM_ROOT, "third_party", "co-tracker")
    model = torch.hub.load(repo, "cotracker3_offline", source="local").to(args.device).eval()
    summary = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*.npz"))):
        z = np.load(f)
        video = torch.from_numpy(z["video"]).permute(0, 3, 1, 2)[None].float().to(args.device)   # 1,T,3,H,W in 0..255
        T = video.shape[1]
        q_surface = z["query_uv"]
        q_eef = z["eef_uv"][:1]
        q = np.concatenate([q_surface, q_eef], 0)
        queries = torch.cat([torch.zeros(len(q), 1), torch.from_numpy(q).float()], 1)[None].to(args.device)  # (t, x, y)
        with torch.no_grad():
            tracks, vis = model(video, queries=queries)
        tracks, vis = tracks[0].cpu().numpy(), vis[0].cpu().numpy() > 0.5
        n = len(q_surface)
        m_surf, err = metrics(tracks[:, :n], vis[:, :n], z["gt_tracks"], z["gt_vis"])
        eef_err = np.linalg.norm(tracks[:, n] - z["eef_uv"], axis=-1)
        name = os.path.basename(f)[:-4]
        summary[name] = dict(T=T, n_surface_points=n, surface=m_surf,
                             per_point_mean_err_px=err.mean(0).round(2).tolist(),
                             point_bodies=[str(b) for b in z["point_bodies"]],
                             eef_site_query=dict(mean_err_px=float(eef_err.mean()), max_err_px=float(eef_err.max()),
                                                 final_err_px=float(eef_err[-1]),
                                                 frac_within_8px=float((eef_err < 8).mean())))
        # overlay video: GT = white ring, CoTracker = coloured dot (hollow when predicted occluded), EEF query = blue
        S = 3
        cols = [tuple(int(c) for c in np.random.default_rng(i).integers(80, 255, 3)) for i in range(n)]
        frames, strip = [], []
        for t in range(T):
            im = Image.fromarray(z["video"][t]).resize((224 * S, 224 * S), Image.BICUBIC)
            d = ImageDraw.Draw(im)
            for i in range(n):
                gx, gy = z["gt_tracks"][t, i] * S
                px, py = tracks[t, i] * S
                d.line([gx, gy, px, py], fill=(255, 255, 0), width=1)
                d.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], outline=(255, 255, 255) if z["gt_vis"][t, i] else (120, 120, 120), width=2)
                if vis[t, i]:
                    d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=cols[i])
                else:
                    d.ellipse([px - 3, py - 3, px + 3, py + 3], outline=cols[i], width=1)
            ex, ey = z["eef_uv"][t] * S
            px, py = tracks[t, n] * S
            d.rectangle([ex - 5, ey - 5, ex + 5, ey + 5], outline=(60, 130, 255), width=2)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(60, 130, 255))
            d.text((6, 6), f"t={t}  ring=sim GT, dot=CoTracker3, blue square=EEF site GT, blue dot=track of EEF-site query",
                   fill=(255, 255, 255))
            frames.append(np.asarray(im))
            if t in np.linspace(0, T - 1, 6).astype(int):
                strip.append(np.asarray(im))
        imageio.mimsave(os.path.join(args.dir, name + "__cotracker.mp4"), frames, fps=20, macro_block_size=1)
        Image.fromarray(np.concatenate(strip, 1)).save(os.path.join(args.dir, name + "__strip.png"))
        print(name, json.dumps(m_surf), json.dumps(summary[name]["eef_site_query"]), flush=True)
    json.dump(summary, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
