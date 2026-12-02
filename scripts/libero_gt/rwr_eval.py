"""Held-out comparison of rollouts (simulator behaviour only, no tracker): name=dir pairs."""
import glob
import os
import sys

import numpy as np
import pandas as pd

W = os.environ["WAM_ROOT"]
t = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv").set_index("original_task")
rows = []
for spec in sys.argv[1:]:
    name, d = spec.split("=")
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        r = t.loc[str(z["original_task"])]
        names = [str(n) for n in z["obj_names"]]
        moved = np.linalg.norm(z["obj_pos"] - z["obj_pos"][0], axis=-1) > 0.02
        first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
        tch = min(first, key=first.get) if first else None
        beh = "none" if tch is None else "instructed" if tch == r.first_reach_instructed else "original" if tch == r.first_reach_original else "other"
        rows.append(dict(run=name, task=str(z["original_task"]), init=int(z["init_idx"]), success=bool(z["success"]),
                         orig_success=bool(z["orig_success"]), beh=beh, n_steps=int(z["n_steps"])))
d = pd.DataFrame(rows)
pct = lambda x: round(100 * float(x.mean()), 1)
agg = dict(n=("success", "size"), changed_goal_success=("success", pct), orig_task_done=("orig_success", pct),
           touch_instructed=("beh", lambda x: pct(x == "instructed")), touch_original=("beh", lambda x: pct(x == "original")),
           touch_other=("beh", lambda x: pct(x == "other")), none=("beh", lambda x: pct(x == "none")))
order = [s.split("=")[0] for s in sys.argv[1:]]
print(d.groupby("run").agg(**agg).loc[order].to_string())
for col, lab in (("i", "touched the instructed object first"), ("success", "changed-goal success"), ("orig_success", "original task completed")):
    d["i"] = d.beh == "instructed"
    print(f"\nper condition: {lab} (count)")
    print(d.pivot_table(index="task", columns="run", values=col, aggfunc="sum", sort=False)[order].to_string())
print("\nn per condition:", d.groupby(["run", "task"]).size().unstack(0)[order].iloc[0].to_dict())
