"""Stage 2 of the judge validation: CoTracker3 on the replayed demo videos with the fixed hand-body queries."""
import argparse
import glob
import os

import numpy as np
import torch

from lp_common import WAM_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(WAM_ROOT, "results", "libero_gt", "judge_check", "data"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    repo = os.path.join(WAM_ROOT, "third_party", "co-tracker")
    model = torch.hub.load(repo, "cotracker3_offline", source="local").to(args.device).eval()
    for f in sorted(glob.glob(os.path.join(args.data, "*.npz"))):
        if f.endswith("__ct.npz") or os.path.exists(f[:-4] + "__ct.npz"):
            continue
        z = np.load(f)
        off = np.concatenate([[0], np.cumsum(z["lens"])])
        tracks, vis = [], []
        for i in range(len(z["lens"])):
            video = torch.from_numpy(z["video"][off[i]:off[i + 1]]).permute(0, 3, 1, 2)[None].float().to(args.device)
            q = torch.from_numpy(z["query_uv"][i]).float()
            queries = torch.cat([torch.zeros(len(q), 1), q], 1)[None].to(args.device)       # (t, x, y)
            with torch.no_grad():
                tr, vi = model(video, queries=queries)
            tracks.append(tr[0].cpu().numpy())
            vis.append(vi[0].cpu().numpy().astype(bool))
        tracks, vis = np.concatenate(tracks), np.concatenate(vis)
        err = np.linalg.norm(tracks - z["hand_gt"], axis=-1)[z["hand_vis"]]
        np.savez_compressed(f[:-4] + "__ct.npz", tracks=tracks, vis=vis)
        print(f"[ok] {os.path.basename(f)}  hand-point error on GT-visible frames: median {np.median(err):.2f} px, "
              f"within 4 px {np.mean(err < 4):.3f}, within 8 px {np.mean(err < 8):.3f}", flush=True)


if __name__ == "__main__":
    main()
