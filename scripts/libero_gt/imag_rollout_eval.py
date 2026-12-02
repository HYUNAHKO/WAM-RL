"""Closed-loop rollouts: success, what the robot actually did, and what it imagined.

behaviour (simulator truth, no tracker): first object displaced > 2 cm -> "instructed" / "original" / "other" / "none"
real_17   : judge (stop3, nearest candidate at the first stop) on the real EEF pixel track, 17 frames (stride 4)
imag_17   : the same judge on the stitched imagination: chunk imagined at env step 0 (frames 0-7) + chunk imagined
            at env step 30 (frames 0-8), gripper pixel from CoTracker hand-body tracks (IDM arms)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from judge_eval import estimate_eef, judge
from lp_common import WAM_ROOT


def main():
    R = os.path.join(WAM_ROOT, "results", "libero_gt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(R, "rollouts"))
    ap.add_argument("--table", default=os.path.join(R, "gt_all24", "gt_table_imagination_main16.csv"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--move-thr", type=float, default=0.02)
    args = ap.parse_args()
    df = pd.read_csv(args.table).set_index("original_task")
    model = torch.hub.load(os.path.join(WAM_ROOT, "third_party", "co-tracker"), "cotracker3_offline",
                           source="local").to(args.device).eval()

    def track(video, q, eef0):
        v = torch.from_numpy(video[:, :, :224]).permute(0, 3, 1, 2)[None].float().to(args.device)
        qq = torch.cat([torch.zeros(len(q), 1), torch.tensor(q).float()], 1)[None].to(args.device)
        with torch.no_grad():
            tr, vi = model(v, queries=qq)
        return estimate_eef(tr[0].cpu().numpy(), vi[0].cpu().numpy().astype(bool), eef0)

    rows = []
    for f in sorted(glob.glob(os.path.join(args.dir, "*", "*.npz"))):
        z = np.load(f)
        r = df.loc[str(z["original_task"])]
        names = [str(n) for n in z["obj_names"]]
        disp = np.linalg.norm(z["obj_pos"] - z["obj_pos"][0], axis=-1)            # (T, N)
        moved = disp > args.move_thr
        first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
        touched = min(first, key=first.get) if first else None
        beh = ("none" if touched is None else "instructed" if touched == r.first_reach_instructed
               else "original" if touched == r.first_reach_original else "other")
        cand = {r.first_reach_instructed: "instructed", r.first_reach_original: "original"}
        pts = {n: np.array(json.loads(u)) for n, u in ((r.first_reach_instructed, r.first_reach_instructed_uv),
                                                       (r.first_reach_original, r.first_reach_original_uv))}
        real = z["eef_uv"][::4]
        rec = dict(arm=str(z["arm"]), suite=str(z["suite"]), original_task=str(z["original_task"]), init_idx=int(z["init_idx"]),
                   success=bool(z["success"]), orig_success=bool(z["orig_success"]), n_steps=int(z["n_steps"]),
                   touched=touched or "", behaviour=beh, touch_step=first.get(touched, -1) if touched else -1,
                   real_17=cand[judge(real, pts, "stop3", 17)[0]], real_all=cand[judge(real, pts, "stop3", 0)[0]])
        if "imag_video" in z.files:
            steps = list(z["imag_step"])
            c0 = track(z["imag_video"][0], z["imag_query_uv"][0], z["imag_eef_uv"][0])
            rec["imag_9"] = cand[judge(c0, pts, "stop3", 9)[0]]
            rec["imag0_vs_real_px"] = float(np.linalg.norm(c0[-1] - z["eef_uv"][min(32, len(z["eef_uv"]) - 1)]))
            if 30 in steps:
                k = steps.index(30)
                c1 = track(z["imag_video"][k], z["imag_query_uv"][k], z["imag_eef_uv"][k])
                st = np.concatenate([c0[:8], c1])
                rec["imag_17"], rec["imag_17_decided"] = cand[judge(st, pts, "stop3", 17)[0]], bool(judge(st, pts, "stop3", 17)[1])
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(args.dir, "rollout_rows.csv"), index=False)
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        lines.append(s)

    pct = lambda x: round(100 * float(x), 1)
    P("episodes per arm:", d.arm.value_counts().to_dict())
    for keys in (["arm"], ["arm", "suite"]):
        t = d.groupby(keys).agg(n=("success", "size"), success=("success", lambda x: pct(x.mean())),
                                orig_success=("orig_success", lambda x: pct(x.mean())),
                                **{f"beh_{b}": ("behaviour", lambda x, b=b: pct((x == b).mean())) for b in ("instructed", "original", "other", "none")},
                                real17_inst=("real_17", lambda x: pct((x == "instructed").mean())))
        P("\n", t.to_string())
    i = d[d.arm.str.startswith("idm") & d.get("imag_17", pd.Series(dtype=object)).notna()] if "imag_17" in d else d.iloc[:0]
    if len(i):
        P("\nimagination (2 stitched chunks, 17 frames) -> 'instructed' %, and agreement with what the robot then touched")
        ok = i[i.behaviour.isin(["instructed", "original"])]
        t = i.groupby("arm").agg(n=("imag_17", "size"), imag17_inst=("imag_17", lambda x: pct((x == "instructed").mean())),
                                 imag9_inst=("imag_9", lambda x: pct((x == "instructed").mean())),
                                 stop_found=("imag_17_decided", lambda x: pct(x.mean())),
                                 imag0_vs_real_px=("imag0_vs_real_px", "median"))
        P(t.round(1).to_string())
        P("agreement imag_17 == behaviour (episodes that touched one of the two):",
          ok.groupby("arm").apply(lambda g: pct((g.imag_17 == g.behaviour).mean())).to_dict(), "n", ok.groupby("arm").size().to_dict())
        P("agreement real_17 == behaviour:", ok.groupby("arm").apply(lambda g: pct((g.real_17 == g.behaviour).mean())).to_dict())
        P("\nidm_instructed: imagination x behaviour (counts)")
        g = i[i.arm == "idm_instructed"]
        P(pd.crosstab(g.imag_17, g.behaviour).to_string())
    P("\nper condition (success % / behaviour instructed % / behaviour original %):")
    t = d.groupby(["original_task", "arm"]).agg(n=("success", "size"), success=("success", lambda x: pct(x.mean())),
                                                beh_inst=("behaviour", lambda x: pct((x == "instructed").mean())),
                                                beh_orig=("behaviour", lambda x: pct((x == "original").mean())),
                                                orig_success=("orig_success", lambda x: pct(x.mean())))
    P(t.to_string())
    open(os.path.join(args.dir, "rollout_report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
