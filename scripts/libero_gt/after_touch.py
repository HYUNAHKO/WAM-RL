"""What happens after the robot touches the instructed object? (simulator states of the rollouts, no tracker)
lift = max rise of the instructed object (cm); d0 / dmin / dend = horizontal distance object -> instructed destination at
start / closest / end; progress = 1 - dmin / d0."""
import glob, json, os, sys
import numpy as np, pandas as pd
W = os.environ["WAM_ROOT"]
t = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv").set_index("original_task")
rows = []
for spec in sys.argv[1:]:
    name, d = spec.split("=")
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f); r = t.loc[str(z["original_task"])]
        if r.suite != "libero_goal": continue
        names = [str(n) for n in z["obj_names"]]; P = z["obj_pos"]; O = json.loads(r.objects_json)
        obj = P[:, names.index(r.first_reach_instructed)]
        dn = r.instructed_destination
        if dn in names: dest = P[:, names.index(dn)]
        else:
            fx = [n for n in names if dn.startswith(n)]
            dest = (P[:, names.index(fx[0])] + np.array(O[dn]["xyz"]) - np.array(O[fx[0]]["xyz"])) if fx else np.tile(np.array(O[dn]["xyz"]), (len(P), 1))
        moved = np.linalg.norm(P - P[0], axis=-1) > 0.02
        first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
        tch = min(first, key=first.get) if first else None
        dxy = np.linalg.norm(obj[:, :2] - dest[:, :2], axis=1); lift = obj[:, 2] - obj[0, 2]
        g = np.asarray(z["gripper"]); ts = first.get(r.first_reach_instructed, -1)
        orig = P[:, names.index(r.first_reach_original)]
        rows.append(dict(run=name, task=str(z["original_task"]), init=int(z["init_idx"]), success=bool(z["success"]),
                         touched_inst=tch == r.first_reach_instructed, touch_step=ts, lift_max=100 * lift.max(), lift_end=100 * lift[-1],
                         d0=100 * dxy[0], dmin=100 * dxy.min(), dend=100 * dxy[-1], progress=1 - dxy.min() / dxy[0],
                         z_gap_at_dmin=100 * (obj[dxy.argmin(), 2] - dest[dxy.argmin(), 2]),
                         closed_after=float((g[ts:] > 0).mean()) if ts >= 0 else np.nan,
                         orig_moved=100 * np.linalg.norm(orig - orig[0], axis=1).max(), disp_end=100 * np.linalg.norm(obj[-1] - obj[0])))
d = pd.DataFrame(rows); d = d[d.touched_inst]
def cat(x):
    if x.success: return "5 success"
    if x.dmin < 5: return "4 reached destination (<5 cm) but no success"
    if x.lift_max >= 3 and x.progress >= 0.3: return "3 lifted and carried part way"
    if x.lift_max >= 3: return "2 lifted, not carried"
    return "1 touched / pushed, never lifted" if x.disp_end > 2 or x.lift_max < 3 else "?"
d["outcome"] = d.apply(cat, axis=1)
pd.set_option("display.width", 250)
for run, g in d.groupby("run", sort=False):
    print(f"\n=== {run}: episodes that touched the instructed object first: {len(g)}")
    print((100 * g.outcome.value_counts(normalize=True).sort_index()).round(1).to_string())
    print(g.pivot_table(index="task", columns="outcome", values="init", aggfunc="count", fill_value=0, sort=False).to_string())
    print(g.groupby("task", sort=False)[["touch_step", "lift_max", "lift_end", "d0", "dmin", "dend", "progress", "z_gap_at_dmin", "closed_after", "orig_moved"]].median().round(1).to_string())
d.to_csv(f"{W}/results/libero_gt/rwr/after_touch_rows.csv", index=False)
