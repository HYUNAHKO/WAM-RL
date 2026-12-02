"""Report for final/6 (on-policy RWR rounds on moved objects) -> results/final/6_onpolicy_position/REPORT.md"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
W = os.environ["WAM_ROOT"]
F = f"{W}/results/final/6_onpolicy_position"
T = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv").set_index("original_task")
out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*", "*.npz")) + glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        r = T.loc[str(z["original_task"])]
        names = [str(n) for n in z["obj_names"]]
        moved = np.linalg.norm(z["obj_pos"] - z["obj_pos"][0], axis=-1) > 0.02
        first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
        tch = min(first, key=first.get) if first else None
        beh = "none" if tch is None else "instructed" if tch == r.first_reach_instructed else "original" if tch == r.first_reach_original else "other"
        rows.append(dict(original_task=str(z["original_task"]), init=int(z["init_idx"]), success=bool(z["success"]), orig=bool(z["orig_success"]), beh=beh))
    return pd.DataFrame(rows)


pct = lambda x: round(100 * float(np.mean(x)), 1)
agg = dict(n=("success", "size"), success=("success", pct), instructed_first=("beh", lambda v: pct(v == "instructed")),
           original_first=("beh", lambda v: pct(v == "original")), original_task_done=("orig", pct))
P("# On-policy RWR rounds on the Object suite with moved objects (no injection)\n")
m = pd.read_csv(f"{W}/results/final/4_position/place_meta.csv")
rows, bybin = [], {}
for k in range(10):
    d = load(f"{F}/round{k}")
    if not len(d):
        break
    d = d.merge(m[["original_task", "init", "bin"]], on=["original_task", "init"])
    rows.append(dict(policy=f"round {k}" + (" (original model)" if k == 0 else ""), n=len(d), success=pct(d.success),
                     instructed_first=pct(d.beh == "instructed"), original_first=pct(d.beh == "original"), original_task_done=pct(d.orig)))
    bybin[f"round {k}"] = d.groupby("bin", sort=False).agg(success=("success", pct), instructed_first=("beh", lambda v: pct(v == "instructed")))
P("## Training placements (5-20 cm from the training position, 120 episodes): the policy of each round, rolled out on-policy\n")
P(pd.DataFrame(rows).set_index("policy").to_string())
if bybin:
    P("\nBy distance bin (success % / instructed-first %):\n")
    P(pd.concat(bybin, axis=1).to_string())
for lg in sorted(glob.glob(f"{W}/logs/final/train_p6_round*.log")):
    for line in open(lg, errors="ignore"):
        if line.startswith("reward counts"):
            P(f"\n{os.path.basename(lg)}: {line.strip()}")
hm = f"{F}/heldout/place_meta.csv"
if os.path.exists(hm):
    hmeta = pd.read_csv(hm)
    rows = []
    for name in ("base", "final"):
        d = load(f"{F}/heldout_{name}")
        if len(d):
            d = d.merge(hmeta[["original_task", "init", "bin"]], on=["original_task", "init"])
            rows.append(dict(policy={"base": "original model", "final": "after the last round"}[name], n=len(d), success=pct(d.success),
                             instructed_first=pct(d.beh == "instructed"), original_first=pct(d.beh == "original"), original_task_done=pct(d.orig)))
    if rows:
        P("\n## Held-out placements (new positions, initial states 24-35)\n")
        P(pd.DataFrame(rows).set_index("policy").to_string())
open(f"{F}/REPORT.md", "w").write("\n".join(out) + "\n")
