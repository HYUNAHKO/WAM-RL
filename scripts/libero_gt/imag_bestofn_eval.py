"""X4 best-of-N / X2' CFG sweep: judge the 2-chunk imagination (17 frames, stop3) of every (condition, init, seed, cfg).
faithful = judged "instructed" (same rule as the rollout eval; faithful_strict also requires a detected stop).  pass@k = P(at least one faithful among k seeds), estimated over
all k-subsets of the 16 seeds (hypergeometric)."""
import argparse
import glob
import json
import os
from math import comb

import numpy as np
import pandas as pd
import torch

from judge_eval import estimate_eef, judge
from lp_common import WAM_ROOT


def main():
    R = os.path.join(WAM_ROOT, "results", "libero_gt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(R, "bestofn"))
    ap.add_argument("--table", default=os.path.join(R, "gt_all24_5init", "gt_table_imagination_main16.csv"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--neg", action="store_true", help="B: runs made with --neg-original (w = cfg - 1); report per w")
    ap.add_argument("--compare", default=None, help="N2 / N4: report per variant against the unguided X4 runs (same seeds); value = report name")
    args = ap.parse_args()
    df = pd.read_csv(args.table).set_index("condition_id")
    model = torch.hub.load(os.path.join(WAM_ROOT, "third_party", "co-tracker"), "cotracker3_offline",
                           source="local").to(args.device).eval()

    def track(video, q, eef0):
        v = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(args.device)
        qq = torch.cat([torch.zeros(len(q), 1), torch.tensor(q).float()], 1)[None].to(args.device)
        with torch.no_grad():
            tr, vi = model(v, queries=qq)
        return estimate_eef(tr[0].cpu().numpy(), vi[0].cpu().numpy().astype(bool), eef0)

    rows, trajs = [], {}
    for f in sorted(glob.glob(os.path.join(args.dir, "runs", "*.npz"))):
        z = np.load(f)
        cid = str(z["condition_id"])
        r = df.loc[cid]
        pts = {"instructed": np.array(json.loads(r.first_reach_instructed_uv)), "original": np.array(json.loads(r.first_reach_original_uv))}
        c0 = track(z["video"][0], z["query_uv"][0], z["eef_uv"][0])
        c1 = track(z["video"][1], z["query_uv"][1], z["eef_uv"][1])
        st = np.concatenate([c0[:8], c1])
        lab, decided = judge(st, pts, "stop3", 17)[:2]
        dI, dO = (np.linalg.norm(st - pts[k], axis=1) for k in ("instructed", "original"))
        trajs[os.path.basename(f)[:-4]] = st
        rows.append(dict(condition_id=cid, suite=r.suite, original_task=r.original_task, init_idx=int(r.init_idx),
                         seed=int(z["seed"]), cfg=float(z["cfg"]),
                         variant=(f"amp{float(z['amp']):g}_sp{float(z['spatial']):g}" if "amp" in z.files else "variant"), label=lab, decided=bool(decided),
                         faithful=bool(lab == "instructed"), faithful_strict=bool(lab == "instructed" and decided), end_margin=float(dI[-1] - dO[-1]),
                         min_dI=float(dI.min()), min_dO=float(dO.min()), moved=float(np.linalg.norm(st[-1] - st[0]))))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(args.dir, "bestofn_rows.csv"), index=False)
    np.savez_compressed(os.path.join(args.dir, "bestofn_trajs.npz"), **trajs)
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        lines.append(s)

    pct = lambda x: round(100 * float(x), 1)
    if args.compare:
        base = pd.read_csv(os.path.join(R, "bestofn", "bestofn_rows.csv"))
        base = base[(base.cfg == 1.0) & base.seed.isin(d.seed.unique())].assign(variant="baseline")
        a = pd.concat([base, d], ignore_index=True)
        works = base.groupby("original_task").faithful.mean() > 0.5
        a["group"] = a.original_task.map(lambda t: "works_at_baseline" if works[t] else "fails_at_baseline")
        order = ["baseline"] + sorted(d.variant.unique())
        P(args.compare, "- 2-chunk imagination judged as in X4; baseline = unmodified run, same seeds", sorted(d.seed.unique()))
        t = a.groupby("variant").agg(n=("faithful", "size"), faithful=("faithful", lambda x: pct(x.mean())),
                                     strict=("faithful_strict", lambda x: pct(x.mean())), stop_found=("decided", lambda x: pct(x.mean())),
                                     end_margin=("end_margin", "median"), min_dI=("min_dI", "median"), min_dO=("min_dO", "median"),
                                     moved=("moved", "median")).loc[order]
        P(t.round(1).to_string())
        P("\nfaithful % by baseline group (3 conditions work, 13 fail) and by suite:")
        P((100 * a.groupby(["group", "variant"]).faithful.mean().unstack())[order].round(1).to_string())
        P((100 * a.groupby(["suite", "variant"]).faithful.mean().unstack())[order].round(1).to_string())
        P("\nper condition, faithful count (n per cell = %d):" % int(a.groupby(["original_task", "variant"]).size().max()))
        P(a.pivot_table(index="original_task", columns="variant", values="faithful", aggfunc="sum", sort=False)[order].to_string())
        P("\nper condition, median end margin px (< 0 = nearer the instructed object):")
        P(a.pivot_table(index="original_task", columns="variant", values="end_margin", aggfunc="median", sort=False)[order].round(1).to_string())
        P("\nper condition, median hand motion px (video sanity):")
        P(a.pivot_table(index="original_task", columns="variant", values="moved", aggfunc="median", sort=False)[order].round(0).to_string())
        open(os.path.join(args.dir, args.compare + "_report.txt"), "w").write("\n".join(lines) + "\n")
        return
    if args.neg:
        base = pd.read_csv(os.path.join(R, "bestofn", "bestofn_rows.csv"))
        base = base[(base.cfg == 1.0) & base.seed.isin(d.seed.unique())].assign(cfg=1.0)
        a = pd.concat([base, d], ignore_index=True)
        a["w"] = a.cfg - 1
        P("B negative-prompt guidance: v = v(changed) + w (v(changed) - v(original)); w = 0 is the unguided X4 run, same seeds")
        t = a.groupby("w").agg(n=("faithful", "size"), faithful=("faithful", lambda x: pct(x.mean())),
                               strict=("faithful_strict", lambda x: pct(x.mean())), stop_found=("decided", lambda x: pct(x.mean())),
                               end_margin=("end_margin", "median"), moved=("moved", "median"))
        P(t.round(1).to_string())
        P("\nfaithful % by suite:")
        P((100 * a.groupby(["suite", "w"]).faithful.mean().unstack()).round(1).to_string())
        P("\nper condition, faithful out of", int(a.groupby(["original_task", "w"]).size().max()), "(5 inits x seeds):")
        P(a.pivot_table(index="original_task", columns="w", values="faithful", aggfunc="sum", sort=False).to_string())
        P("\nper condition, median end margin px (< 0 = nearer the instructed object):")
        P(a.pivot_table(index="original_task", columns="w", values="end_margin", aggfunc="median", sort=False).round(1).to_string())
        P("\nfaithful % per seed x w:")
        P((100 * a.groupby(["seed", "w"]).faithful.mean().unstack()).round(1).to_string())
        open(os.path.join(args.dir, "neggd_report.txt"), "w").write("\n".join(lines) + "\n")
        return
    s = d[d.cfg == 1.0]
    n_seed = s.seed.nunique()
    P(f"X4 best-of-N: {len(s)} imaginations, {s.condition_id.nunique()} (condition, init) pairs, {n_seed} seeds; stop found {pct(s.decided.mean())} %")
    P("faithful, seed 42 only:", pct(s[s.seed == 42].faithful.mean()), "% | all seeds:", pct(s.faithful.mean()), "%")
    per = s.groupby("condition_id").agg(original_task=("original_task", "first"), suite=("suite", "first"), n=("faithful", "size"),
                                         k_faithful=("faithful", "sum"), s42=("faithful", lambda x: bool(x[s.loc[x.index, "seed"] == 42].any())))

    def passk(m, n, k):          # P(>=1 faithful in k of n seeds, m faithful)
        return 1 - comb(n - m, k) / comb(n, k)

    for k in (1, 2, 4, 8, 16):
        per[f"pass@{k}"] = [passk(int(m), int(n), min(k, int(n))) for m, n in zip(per.k_faithful, per.n)]
    P("\npass@k (mean over (condition, init) pairs):")
    t = per.groupby("suite")[[f"pass@{k}" for k in (1, 2, 4, 8, 16)]].mean()
    t.loc["all"] = per[[f"pass@{k}" for k in (1, 2, 4, 8, 16)]].mean()
    P((100 * t).round(1).to_string())
    P("\nper condition: faithful seeds out of 16 for inits 0-4 | seed-42 faithful inits | pass@1 / pass@8 / pass@16 (%)")
    for task, g in per.groupby("original_task", sort=False):
        P(f"  {task:58s} {[int(v) for v in g.k_faithful]}  s42 {int(g.s42.sum())}/5  "
          f"{pct(g['pass@1'].mean())} / {pct(g['pass@8'].mean())} / {pct(g['pass@16'].mean())}")
    P("\nseed-level: faithful % per seed:", {int(k): pct(v) for k, v in s.groupby("seed").faithful.mean().items()})
    P("pairs where seed 42 is NOT faithful:", int((~per.s42).sum()), "-> some other seed faithful in",
      int(((~per.s42) & (per.k_faithful > 0)).sum()))
    c = d[d.seed == 42]
    P("\nX2' text CFG on the video stage (seed 42): faithful % / stop found % / median hand motion px")
    t = c.groupby("cfg").agg(n=("faithful", "size"), faithful=("faithful", lambda x: pct(x.mean())), decided=("decided", lambda x: pct(x.mean())),
                             label_inst=("label", lambda x: pct((x == "instructed").mean())), moved=("moved", "median"))
    P(t.round(1).to_string())
    t = c.groupby(["suite", "cfg"]).faithful.mean().unstack() * 100
    P(t.round(1).to_string())
    t = c.pivot_table(index="original_task", columns="cfg", values="faithful", aggfunc="sum", sort=False)
    P("\nper condition, faithful inits out of 5 by CFG:")
    P(t.to_string())
    open(os.path.join(args.dir, "bestofn_report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
