"""Tables for the overnight final-report experiments -> results/final/SUMMARY.md (liberopro env, CPU only)."""
import glob
import os

import numpy as np
import pandas as pd

W = os.environ["WAM_ROOT"]
F = f"{W}/results/final"
R = f"{W}/results/libero_gt/rwr"
T = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv").set_index("original_task")
HELD = ["put_the_bowl_on_the_stove", "put_the_wine_bottle_on_the_rack", "push_the_plate_to_the_front_of_the_stove", "put_the_bowl_on_top_of_the_cabinet"]
out = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


def load(d, behaviour=True):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*", "*.npz")) + glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        rec = dict(task=str(z["original_task"]), suite=str(z["suite"]), init=int(z["init_idx"]), success=bool(z["success"]),
                   orig_success=bool(z["orig_success"]), n_steps=int(z["n_steps"]))
        if behaviour and rec["task"] in T.index:
            r = T.loc[rec["task"]]
            names = [str(n) for n in z["obj_names"]]
            moved = np.linalg.norm(z["obj_pos"] - z["obj_pos"][0], axis=-1) > 0.02
            first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
            tch = min(first, key=first.get) if first else None
            rec["beh"] = ("none" if tch is None else "instructed" if tch == r.first_reach_instructed
                          else "original" if tch == r.first_reach_original else "other")
        rows.append(rec)
    return pd.DataFrame(rows)


pct = lambda x: f"{100 * float(np.mean(x)):.1f}"


def md(df):
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


def tbl(df):
    try:
        return df.to_markdown()
    except Exception:
        return df.to_string()


def heldout_row(name, d_all6, d_a, d_b):
    rec = {"model": name}
    a = load(d_all6)
    if len(a):
        rec.update(n=len(a), instructed_first=pct(a.beh == "instructed"), original_task_done=pct(a.orig_success), changed_goal_success=pct(a.success))
    k, n = 0, 0
    for d in (d_a, d_b):
        x = load(d)
        if len(x):
            x = x[x.task.isin(HELD)]
            k += int((x.beh == "instructed").sum())
            n += len(x)
    rec["leave_out_instructed_first"] = f"{k} / {n}" if n else "n/a"
    return rec


P("# Final-report experiments (overnight run)\n")
if os.path.exists(f"{F}/STATUS.md"):
    P("## Run log / failures\n")
    P(open(f"{F}/STATUS.md").read())

P("\n## 1. RWR round 1 with different TRAINING seeds\n")
P("Held-out initial states 30-49, changed instruction, no injection, sampling seed 42. `leave-out` = models trained on 4 conditions, "
  "evaluated on the 2 unseen ones (splits A + B, 80 episodes).\n")
rows = [heldout_row("original model (no training)", f"{R}/eval_base", "", "")]
b = load(f"{R}/eval_base")
if len(b):
    x = b[b.task.isin(HELD)]
    rows[0]["leave_out_instructed_first"] = f"{int((x.beh == 'instructed').sum())} / {len(x)}"
rows.append(heldout_row("RWR, training seed 0 (midterm)", f"{R}/eval_r1/idm_instructed", f"{R}/eval_splitA", f"{R}/eval_splitB"))
for sd in (1, 2):
    d = f"{F}/1_eval_seed/seed{sd}"
    rows.append(heldout_row(f"RWR, training seed {sd}", f"{d}/all6_eval", f"{d}/splitA_eval", f"{d}/splitB_eval"))
P(tbl(pd.DataFrame(rows).set_index("model")))
percond = {}
for name, d in [("seed 0", f"{R}/eval_r1/idm_instructed")] + [(f"seed {sd}", f"{F}/1_eval_seed/seed{sd}/all6_eval") for sd in (1, 2)]:
    x = load(d)
    if len(x):
        percond[name] = x.groupby("task").beh.apply(lambda v: int((v == "instructed").sum()))
if percond:
    P("\nPer condition, instructed object touched first (of 20), all-6 models:\n")
    P(tbl(pd.DataFrame(percond)))
percond = {}
for name, da, db in [("seed 0", f"{R}/eval_splitA", f"{R}/eval_splitB")] + [(f"seed {sd}", f"{F}/1_eval_seed/seed{sd}/splitA_eval", f"{F}/1_eval_seed/seed{sd}/splitB_eval") for sd in (1, 2)]:
    x = pd.concat([load(da), load(db)]) if True else None
    if len(x):
        percond[name] = x[x.task.isin(HELD)].groupby("task").beh.apply(lambda v: int((v == "instructed").sum()))
if percond:
    P("\nPer unseen condition, instructed object touched first (of 20), leave-out models:\n")
    P(tbl(pd.DataFrame(percond)))

P("\n## 2. Comparison arms\n")
P("### 2a. Same 180 injection rollouts WITHOUT the reward filter\n")
rows = [heldout_row("RWR (reward-weighted, midterm)", f"{R}/eval_r1/idm_instructed", f"{R}/eval_splitA", f"{R}/eval_splitB"),
        heldout_row("no reward filter (all 180 rollouts, uniform)", f"{F}/2a_nofilter/all6_eval", f"{F}/2a_nofilter/splitA_eval", f"{F}/2a_nofilter/splitB_eval")]
P(tbl(pd.DataFrame(rows).set_index("model")))
x, y = load(f"{R}/eval_r1/idm_instructed"), load(f"{F}/2a_nofilter/all6_eval")
if len(x) and len(y):
    P("\nPer condition, instructed object touched first (of 20):\n")
    P(tbl(pd.DataFrame({"RWR": x.groupby("task").beh.apply(lambda v: int((v == "instructed").sum())),
                        "no filter": y.groupby("task").beh.apply(lambda v: int((v == "instructed").sum()))})))
P("\nTraining data: 156 of 180 rollouts already have reward 1 (87 %), so the unfiltered set differs from the filtered one by 24 episodes.")
P("\n### 2c. On-policy RWR WITHOUT injection (original model's own rollouts, reward-filtered)\n")
cd = f"{F}/2c_onpolicy/collect/idm_instructed"
c = load(cd)
if len(c):
    P("Training data = 180 rollouts of the ORIGINAL model with the changed instruction and no injection (initial states 0-29). Reward-1 episodes per condition (of 30):\n")
    P(tbl(pd.DataFrame({"on-policy (no injection)": c.groupby("task").beh.apply(lambda v: int((v == "instructed").sum())),
                        "injection rollouts (round 1 data)": load(f"{R}/r1/idm_inj_a2_s3").groupby("task").beh.apply(lambda v: int((v == "instructed").sum()))})))
    rows = [heldout_row("original model (no training)", f"{R}/eval_base", "", ""),
            heldout_row("RWR round 1 (injection rollouts, reward-weighted)", f"{R}/eval_r1/idm_instructed", f"{R}/eval_splitA", f"{R}/eval_splitB"),
            heldout_row("no reward filter (injection rollouts, uniform)", f"{F}/2a_nofilter/all6_eval", f"{F}/2a_nofilter/splitA_eval", f"{F}/2a_nofilter/splitB_eval"),
            heldout_row("on-policy RWR (no injection, reward-weighted)", f"{F}/2c_onpolicy/all6_eval", f"{F}/2c_onpolicy/splitA_eval", f"{F}/2c_onpolicy/splitB_eval")]
    bb = load(f"{R}/eval_base")
    xx = bb[bb.task.isin(HELD)]
    rows[0]["leave_out_instructed_first"] = f"{int((xx.beh == 'instructed').sum())} / {len(xx)}"
    P("\nHeld-out comparison:\n")
    P(tbl(pd.DataFrame(rows).set_index("model")))
    cols = {}
    for nm, dd in (("original", f"{R}/eval_base"), ("RWR round 1", f"{R}/eval_r1/idm_instructed"), ("no filter", f"{F}/2a_nofilter/all6_eval"), ("on-policy RWR", f"{F}/2c_onpolicy/all6_eval")):
        x_ = load(dd)
        if len(x_):
            cols[nm] = x_.groupby("task").beh.apply(lambda v: int((v == "instructed").sum()))
    P("\nPer condition, instructed object touched first (of 20), all-6 models:\n")
    P(tbl(pd.DataFrame(cols)))
else:
    P("no results")
P("\n### 2b. Demo SFT\n")
P("Not run. None of the 6 changed Goal tasks has a LIBERO-Goal demonstration with the same goal:")
for t_, g in (("push_the_plate_to_the_front_of_the_stove", "cream cheese -> stove front"), ("put_the_bowl_on_the_plate", "wine bottle -> plate"),
              ("put_the_bowl_on_the_stove", "plate -> stove"), ("put_the_bowl_on_top_of_the_cabinet", "plate -> cabinet top"),
              ("put_the_cream_cheese_in_the_bowl", "wine bottle -> bowl"), ("put_the_wine_bottle_on_the_rack", "cream cheese -> rack")):
    P(f"- {t_}: changed goal `{g}` - no demo")

P("\n## 3. Forgetting: original tasks with the original instruction (10 initial states per task)\n")
fb, fr = load(f"{F}/3_forgetting/eval_base", False), load(f"{F}/3_forgetting/eval_rwr_r1", False)
if len(fb) and len(fr):
    s = pd.DataFrame({"original model": fb.groupby("suite").success.agg(lambda v: f"{pct(v)} % (n={len(v)})"),
                      "RWR round 1": fr.groupby("suite").success.agg(lambda v: f"{pct(v)} % (n={len(v)})")})
    P(tbl(s))
    P("\nPer task, successes of 10:\n")
    P(tbl(pd.DataFrame({"original model": fb.groupby(["suite", "task"]).success.sum(), "RWR round 1": fr.groupby(["suite", "task"]).success.sum(),
                        "n (orig / RWR)": fb.groupby(["suite", "task"]).size().astype(str) + " / " + fr.groupby(["suite", "task"]).size().astype(str)})))
else:
    P("no results")

P("\n## 4. Position generalisation groundwork (Object suite)\n")
mp = f"{F}/4_position/place_meta.csv"
if os.path.exists(mp):
    m = pd.read_csv(mp)
    P("Placement generator: valid placements per distance bin (instructed object moved to distance d from its own training position; "
      "checks: table area, >= 8.5 cm from other objects, in the camera image, stable after the 30 wait steps):\n")
    P(tbl(m.groupby("bin", sort=False).agg(requested=("valid", "size"), valid=("valid", "sum"), swapped=("swapped", lambda v: int(pd.Series(v).fillna(False).sum())),
                                           mean_dist_cm=("dist_cm", "mean")).round(1)))
    for name, d in (("original model", f"{F}/4_position/base"), ("weak injection (amp 2 + location 3)", f"{F}/4_position/inject_near")):
        x = load(d)
        if not len(x):
            P(f"\n{name}: no results")
            continue
        x = x.merge(m[m.valid][["original_task", "init", "bin", "dist_cm"]].rename(columns={"original_task": "task"}), on=["task", "init"])
        P(f"\n{name}: first object touched by distance bin (Object suite, changed instruction):\n")
        P(tbl(x.groupby("bin", sort=False).agg(n=("beh", "size"), instructed_first=("beh", lambda v: pct(v == "instructed")),
                                               original_first=("beh", lambda v: pct(v == "original")), other_first=("beh", lambda v: pct(v == "other")),
                                               none=("beh", lambda v: pct(v == "none")), changed_goal_success=("success", pct),
                                               original_task_done=("orig_success", pct))))
        P(f"\n{name}: instructed object touched first, per condition and bin (count):\n")
        P(tbl(x.assign(i=x.beh == "instructed").pivot_table(index="task", columns="bin", values="i", aggfunc="sum", sort=False)))
else:
    P("no placement file")

P("\n## 5. GRPO smoke test\n")
sp = f"{F}/5_grpo/grpo_smoke_summary.txt"
P(open(sp).read() if os.path.exists(sp) else "no result")
lg = f"{F}/5_grpo/grpo_smoke_log.csv"
if os.path.exists(lg):
    d = pd.read_csv(lg)
    P(tbl(d.iloc[::max(1, len(d) // 10)][["iter", "sec", "peak_mem_gb", "loss", "reward_on", "reward_off", "ratio_mean", "grad_norm"]].round(3).set_index("iter")))
open(f"{F}/SUMMARY.md", "w").write("\n".join(out) + "\n")
