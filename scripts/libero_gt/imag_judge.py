"""Imagination test, stage 3 (liberopro env): CoTracker3 + judge on the imagined videos.

For every condition / init / seed there are two imagined 9-frame videos from the SAME first frame:
prompt "instructed" (changed instruction) and prompt "original" (training sentence).
Gripper pixel = frame-0 EEF projection moved with the similarity transform of the 8 hand-body tracks
(the rule validated on demos). Candidates = the two first-reach points of the condition.
Outputs
  abs_<kind>   : nearest candidate at the last frame ("end" = what stop3 falls back to inside one chunk)
  margin_<kind>: d(end, instructed point) - d(end, original point)   (< 0 = nearer the instructed point)
  contrast     : margin_instructed < margin_original  -> the changed prompt moved the imagined hand toward
                 the instructed target relative to the original prompt (removes the position prior)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from judge_eval import estimate_eef
from lp_common import WAM_ROOT


def main():
    R = os.path.join(WAM_ROOT, "results", "libero_gt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=os.path.join(R, "imagination", "pred"))
    ap.add_argument("--table", default=os.path.join(R, "gt_all24_5init", "gt_table_imagination_main16.csv"))
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()
    out_dir = os.path.dirname(args.pred.rstrip("/"))
    df = pd.read_csv(args.table).set_index("condition_id")
    model = torch.hub.load(os.path.join(WAM_ROOT, "third_party", "co-tracker"), "cotracker3_offline",
                           source="local").to(args.device).eval()
    rows, trajs = [], {}
    for f in sorted(glob.glob(os.path.join(args.pred, "*.npz"))):
        cid = os.path.basename(f)[:-4]
        r, z = df.loc[cid], np.load(f)
        q = torch.tensor(json.loads(r.hand_query_uv)).float()
        queries = torch.cat([torch.zeros(len(q), 1), q], 1)[None].to(args.device)
        pI, pO = np.array(json.loads(r.first_reach_instructed_uv)), np.array(json.loads(r.first_reach_original_uv))
        eef0 = np.array([r.eef_u, r.eef_v])
        seeds = sorted({k.split("_s")[-1] for k in z.files if k.startswith("video_")})
        for seed in seeds:
            rec = dict(condition_id=cid, suite=r.suite, original_task=r.original_task, init_idx=int(r.init_idx),
                       seed=int(seed), dist_px=float(np.linalg.norm(pI - pO)))
            end = {}
            for kind in ("instructed", "original"):
                video = z[f"video_{kind}_s{seed}"][:, :, :224]                      # agentview half
                v = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(args.device)
                with torch.no_grad():
                    tr, vi = model(v, queries=queries)
                tr, vi = tr[0].cpu().numpy(), vi[0].cpu().numpy().astype(bool)
                traj = estimate_eef(tr, vi, eef0)
                trajs[f"{cid}|{seed}|{kind}"] = traj
                dI, dO = np.linalg.norm(traj - pI, axis=1), np.linalg.norm(traj - pO, axis=1)
                end[kind] = traj[-1]
                rec[f"abs_{kind}"] = "instructed" if dI[-1] < dO[-1] else "original"
                rec[f"margin_{kind}"] = float(dI[-1] - dO[-1])
                rec[f"dI_end_{kind}"], rec[f"dO_end_{kind}"] = float(dI[-1]), float(dO[-1])
                rec[f"moved_{kind}"] = float(np.linalg.norm(traj[-1] - traj[0]))
                rec[f"vis_{kind}"] = float(vi.mean())
            rec["end_gap_px"] = float(np.linalg.norm(end["instructed"] - end["original"]))
            rec["contrast"] = rec["margin_instructed"] < rec["margin_original"]
            a = z[f"action_instructed_s{seed}"] - z[f"action_original_s{seed}"]
            rec["action_l1"] = float(np.abs(a).mean())
            rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out_dir, "imag_judge_rows.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "imag_trajs.npz"), **trajs)
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        lines.append(s)

    P(f"imagined pairs: {len(d)}  (conditions {d.original_task.nunique()}, inits {d.init_idx.nunique()}, seeds {d.seed.nunique()})")
    P("hand moved (px, frame 0 -> 8): instructed prompt median", round(d.moved_instructed.median(), 1),
      "| original prompt median", round(d.moved_original.median(), 1))
    P("end-point gap between the two prompts (px): median", round(d.end_gap_px.median(), 1),
      " <5 px in", round(100 * (d.end_gap_px < 5).mean(), 1), "%")
    for s, g in [("all", d)] + list(d.groupby("suite")):
        P(f"\n[{s}] n={len(g)}")
        P("  instructed prompt -> nearer the INSTRUCTED point at frame 8:", round(100 * (g.abs_instructed == "instructed").mean(), 1), "%")
        P("  original prompt   -> nearer the ORIGINAL point at frame 8:  ", round(100 * (g.abs_original == "original").mean(), 1), "%")
        P("  contrast (changed prompt shifts the hand toward the instructed point):", round(100 * g.contrast.mean(), 1), "%")
        P("  both (instructed->instructed and original->original):",
          round(100 * ((g.abs_instructed == "instructed") & (g.abs_original == "original")).mean(), 1), "%")
    t = d.groupby(["suite", "original_task"]).agg(
        n=("contrast", "size"), inst_to_inst=("abs_instructed", lambda x: 100 * (x == "instructed").mean()),
        orig_to_orig=("abs_original", lambda x: 100 * (x == "original").mean()), contrast=("contrast", lambda x: 100 * x.mean()),
        margin_inst=("margin_instructed", "median"), margin_orig=("margin_original", "median"),
        gap=("end_gap_px", "median"), dist=("dist_px", "median"))
    P("\nper condition:")
    P(t.round(1).to_string())
    open(os.path.join(out_dir, "imag_judge_report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
