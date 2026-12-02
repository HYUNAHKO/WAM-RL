"""Stage 3 of the judge validation: does the Faithful / Biased judge give the known answer on real demos?

Gripper trajectory sources
  eef_gt   : simulator projection of the grip site (upper bound, not available for a generated video)
  hand_gt  : EEF pixel of frame 0 moved with the 2D similarity transform of the GT hand-point tracks
  cotracker: the same with CoTracker3 tracks (this is what runs on a generated video)
Rules (candidates = judging points of frame 0)
  thrR     : first candidate that the gripper point comes within R px of; if none inside the horizon,
             the candidate of the closest approach
  closest  : candidate of the closest approach inside the horizon
  end      : candidate nearest to the gripper point at the last frame of the horizon
  approach : candidate whose distance to the gripper point decreased most between frame 0 and the last frame
  stopS    : candidate nearest to the gripper point at its first stop (moved > 15 px from the start, then
             < S px / frame for two steps); no stop inside the horizon -> last frame of the horizon
Tests
  pair : the two first-reach points of a main-set condition (instructed vs original); a demo is used for a
         condition when its own first-reach entity is one of the two
  nway : all objects, drawer handles and the stove knob of the scene
The rule is selected on demos 0-24 and reported on demos 25-49.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from lp_common import WAM_ROOT, similarity_transform

HORIZONS = [9, 13, 17, 25, 0]        # video frames incl. frame 0 (9 = one FastWAM chunk = 32 env steps), 0 = whole demo
RULES = ["thr8", "thr12", "closest", "end", "approach", "stop1", "stop1.5", "stop2", "stop3"]
SOURCES = ["eef_gt", "hand_gt", "cotracker"]


def estimate_eef(tracks, vis, eef0):
    """EEF pixel per frame from hand-point tracks: similarity transform frame 0 -> t applied to eef0."""
    out = np.zeros((len(tracks), 2))
    for t in range(len(tracks)):
        ok = vis[t] & vis[0]
        if ok.sum() < 2:
            ok = np.ones(len(vis[t]), bool)
        out[t] = similarity_transform(tracks[0][ok], tracks[t][ok])(eef0)
    return out


def judge(traj, cand, rule, horizon):
    names = list(cand)
    tr = traj if horizon == 0 else traj[:horizon]
    d = np.linalg.norm(tr[:, None] - np.array([cand[n] for n in names])[None], axis=-1)     # (T, C)
    if rule == "end":
        return names[int(d[-1].argmin())], True
    if rule == "approach":             # candidate whose distance to the gripper point dropped most (no position prior)
        return names[int((d[0] - d[-1]).argmax())], True
    if rule.startswith("stop"):
        # first frame where the gripper point has left its start (> 15 px) and then stays (< S px / frame for
        # this and the next frame) = end of the first reach; no stop inside the horizon -> last frame
        sp = np.linalg.norm(np.diff(tr, axis=0), axis=1)                   # sp[t] = move from t to t+1
        moved = np.linalg.norm(tr - tr[0], axis=1) > 15
        S = float(rule[4:])
        for t in range(1, len(tr) - 1):
            if moved[t] and sp[t - 1] < S and sp[t] < S:
                return names[int(d[t].argmin())], True
        return names[int(d[-1].argmin())], False
    if rule.startswith("thr"):
        hit = np.nonzero(d.min(1) < float(rule[3:]))[0]
        if len(hit):
            return names[int(d[hit[0]].argmin())], True
        return names[int(d.min(0).argmin())], False
    return names[int(d.min(0).argmin())], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(WAM_ROOT, "results", "libero_gt", "judge_check", "data"))
    ap.add_argument("--table", default=os.path.join(WAM_ROOT, "results", "libero_gt", "gt_all24", "gt_table_imagination_main16.csv"))
    args = ap.parse_args()
    out_dir = os.path.dirname(args.data.rstrip("/"))
    conds = pd.read_csv(args.table)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.data, "*.npz"))):
        if f.endswith("__ct.npz"):
            continue
        z = np.load(f)
        ct = np.load(f[:-4] + "__ct.npz") if os.path.exists(f[:-4] + "__ct.npz") else None
        suite, task, answer = str(z["suite"]), str(z["task"]), str(z["answer"])
        off = np.concatenate([[0], np.cumsum(z["lens"])])
        for i in range(len(z["lens"])):
            s = slice(off[i], off[i + 1])
            pts = json.loads(str(z["points"][i]))
            cand = {n: o["uv"] for n, o in pts.items() if o["kind"] in ("object", "handle", "knob") and o["in_frame"]}
            eef = z["eef_uv"][s]
            traj = dict(eef_gt=eef, hand_gt=estimate_eef(z["hand_gt"][s], z["hand_vis"][s], eef[0]))
            if ct is not None:
                traj["cotracker"] = estimate_eef(ct["tracks"][s], ct["vis"][s], eef[0])
            tests = [("nway", "nway", cand, answer)]
            for c in conds[conds.suite == suite].itertuples():
                pair = {c.first_reach_instructed: "instructed", c.first_reach_original: "original"}
                if answer in pair and all(n in cand for n in pair):
                    tests.append(("pair", c.original_task, {n: cand[n] for n in pair}, answer))
            for src, tr in traj.items():
                err = float(np.linalg.norm(tr - eef, axis=1).mean())
                for kind, cname, cd, ans in tests:
                    for rule in RULES:
                        for h in HORIZONS:
                            pred, decided = judge(tr, cd, rule, h)
                            rows.append(dict(suite=suite, task=task, demo=int(z["demo"][i]), source=src, test=kind,
                                             condition=cname, rule=rule, horizon=h, correct=pred == ans,
                                             decided=decided, expected=("original" if kind == "pair" and conds[
                                                 (conds.suite == suite) & (conds.original_task == cname)
                                             ].first_reach_original.iloc[0] == ans else "instructed") if kind == "pair" else "",
                                             eef_est_err=err, close_frame=int(z["t_close"][i]) // int(z["stride"]),
                                             n_frames=int(z["lens"][i]), n_cand=len(cd)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "judge_rows.csv.gz"), index=False)
    sel, rep = df[df.demo < 25], df[df.demo >= 25]
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        lines.append(s)

    one = df[(df.source == "eef_gt") & (df.test == "nway") & (df.rule == "closest") & (df.horizon == 0)]
    P(f"demos: {len(one)}  (goal {int((one.suite == 'libero_goal').sum())}, object {int((one.suite == 'libero_object').sum())})")
    P("first gripper-close frame (video frames, stride 4): median", int(one.close_frame.median()),
      " 10/90 pct", int(one.close_frame.quantile(.1)), int(one.close_frame.quantile(.9)),
      "| per suite median:", one.groupby("suite").close_frame.median().to_dict())
    P("fraction of demos whose first close is inside the horizon:",
      {h: round(float((one.close_frame < h).mean()), 3) for h in HORIZONS if h})
    P("EEF pixel estimate error vs simulator (mean px):",
      df[(df.test == "nway") & (df.rule == "closest") & (df.horizon == 0)].groupby("source").eef_est_err.mean().round(2).to_dict())
    for test in ("pair", "nway"):
        P(f"\n===== {test}: accuracy on SELECTION demos (0-24), source x rule x horizon =====")
        t = sel[sel.test == test].pivot_table(index=["source", "rule"], columns="horizon", values="correct", aggfunc="mean")
        P((100 * t).round(1).to_string())
    # rule selection: best mean pair accuracy of the cotracker source over the horizons, on the selection half
    src = "cotracker" if "cotracker" in set(df.source) else "hand_gt"
    best = sel[(sel.test == "pair") & (sel.source == src)].groupby("rule").correct.mean().idxmax()
    P(f"\nselected rule (pair test, source {src}, demos 0-24, mean over horizons): {best}")
    summary = dict(selected_rule=best, n_demos=int(len(one)))
    for test in ("pair", "nway"):
        r = rep[(rep.test == test) & (rep.rule == best)]
        t = r.pivot_table(index="source", columns="horizon", values="correct", aggfunc="mean").reindex(SOURCES).dropna(how="all")
        n = r[(r.source == "eef_gt") & (r.horizon == 0)]
        P(f"\n===== {test}: HELD-OUT demos (25-49), rule {best}; n = {len(n)} judgments =====")
        P((100 * t).round(1).to_string())
        summary[test] = {s: {str(h): round(float(v), 4) for h, v in row.items()} for s, row in t.iterrows()}
        summary[test + "_n"] = int(len(n))
        if test == "pair":
            e = r[r.source == src].pivot_table(index=["suite", "expected"], columns="horizon", values="correct", aggfunc="mean")
            P(f"\n  by suite / expected answer ({src}):")
            P((100 * e).round(1).to_string())
            P("  n per cell:", r[(r.source == src) & (r.horizon == 0)].groupby(["suite", "expected"]).size().to_dict())
            c = r[r.source == src].pivot_table(index=["suite", "condition", "expected"], columns="horizon", values="correct", aggfunc="mean")
            c["n"] = r[(r.source == src) & (r.horizon == 0)].groupby(["suite", "condition", "expected"]).size()
            P(f"\n  per condition ({src}):")
            P((100 * c.drop(columns='n')).round(0).assign(n=c.n).to_string())
            d = r[(r.source == src)].groupby("horizon").decided.mean()
            P("  fraction with a detected stop / threshold hit inside the horizon:", d.round(3).to_dict())
    r9 = rep[(rep.test == "pair") & (rep.horizon == 9)]
    P("\n===== pair: HELD-OUT, 9 frames (one chunk), every rule =====")
    P((100 * r9.pivot_table(index="rule", columns="source", values="correct", aggfunc="mean")).round(1).to_string())
    P("  worst condition x expected cell per rule (cotracker):",
      (100 * r9[r9.source == src].groupby(["rule", "condition", "expected"]).correct.mean().groupby("rule").min()).round(0).to_dict())
    json.dump(summary, open(os.path.join(out_dir, "judge_summary.json"), "w"), indent=1)
    open(os.path.join(out_dir, "judge_report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
