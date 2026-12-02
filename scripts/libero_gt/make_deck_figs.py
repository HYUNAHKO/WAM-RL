"""Figures and clips for the midterm deck (English labels, reference-deck look: white, Arial, blue / red)."""
import json, os, sys
import cv2, imageio
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = os.environ["WAM_ROOT"]; R = f"{W}/results/libero_gt"; OUT = sys.argv[1]
BLUE, RED, GREY, LG = "#1F4899", "#E03131", "#8A8F98", "#C9CED6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.spines.top": False, "axes.spines.right": False})

def lab(ax, bars, fmt="{:.1f}%"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, fmt.format(b.get_height()), ha="center", va="bottom", fontsize=20)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=100, facecolor="white", bbox_inches="tight"); plt.close(fig)

# 1 test-time methods
fig, ax = plt.subplots(figsize=(14, 7))
names = ["Original model\n(seed 42)", "Best of 16 seeds\n(pass@16)", "Text CFG 7", "Negative-prompt\nguidance, w = 5"]
b = ax.bar(names, [25.0, 28.7, 23.8, 27.8], color=[GREY, BLUE, BLUE, BLUE], width=0.6); lab(ax, b)
ax.set_ylim(0, 100); ax.set_ylabel("Future frames that go to\nthe instructed object (%)"); save(fig, "chart_testtime.png")

# 2 injection closed loop
fig, ax = plt.subplots(figsize=(14, 7)); x = np.arange(3); w = 0.26
for i, (n, v, c) in enumerate((("No injection", [20.0, 36.7, 10.0], GREY), ("Weak injection", [40.0, 90.0, 10.0], BLUE), ("Strong injection", [37.5, 90.0, 6.0], "#7FA3E0"))):
    lab(ax, ax.bar(x + (i - 1) * w, v, w, label=n, color=c))
ax.set_xticks(x); ax.set_xticklabels(["All 16 conditions", "Goal (6)", "Object (10)"]); ax.set_ylim(0, 108)
ax.set_ylabel("Instructed object touched first (%)"); ax.legend(frameon=False, loc="upper right"); save(fig, "chart_inject.png")

# 3 RWR rounds
fig, ax = plt.subplots(figsize=(14, 7)); x = np.arange(3)
for i, (n, v, c) in enumerate((("Original model", [40.0, 49.2, 3.3], GREY), ("RWR round 1", [94.2, 0.0, 3.3], BLUE), ("RWR round 2", [95.8, 0.0, 0.8], "#7FA3E0"))):
    lab(ax, ax.bar(x + (i - 1) * w, v, w, label=n, color=c))
ax.set_xticks(x); ax.set_xticklabels(["Instructed object\ntouched first", "Original task\ncompleted", "Changed-goal\nsuccess"]); ax.set_ylim(0, 112)
ax.set_ylabel("Held-out episodes (%)"); ax.legend(frameon=False, loc="upper right"); save(fig, "chart_rwr.png")

# 4 N1 scatter
t = pd.read_csv(f"{R}/gt_all24/gt_table_imagination_main16.csv")
b_ = pd.read_csv(f"{R}/bestofn/bestofn_rows.csv"); fa = b_[b_.cfg == 1].groupby("original_task").faithful.mean() * 100
O = {r.original_task: json.loads(r.objects_json) for r in t.itertuples()}
home = {}
for r in t.itertuples():
    home.setdefault((r.suite, r.first_reach_original), np.array(O[r.original_task][r.first_reach_original]["xyz"]))
fig, ax = plt.subplots(figsize=(11, 7))
for suite, c, m in (("libero_goal", RED, "s"), ("libero_object", BLUE, "o")):
    g = t[t.suite == suite]
    d = [100 * np.linalg.norm(np.array(O[r.original_task][r.first_reach_instructed]["xyz"])[:2] - home[(suite, r.first_reach_instructed)][:2]) for r in g.itertuples()]
    ax.scatter(d, [fa[r.original_task] for r in g.itertuples()], s=260, color=c, marker=m, alpha=0.8, label=suite.replace("libero_", "").capitalize() + " suite")
ax.set_xlabel("Distance of the instructed object from\nits own training position (cm)"); ax.set_ylabel("Future frames that go to\nthe instructed object (%)")
ax.set_ylim(-5, 108); ax.legend(frameon=False, loc="center right"); save(fig, "chart_position.png")

# 5 after-touch stacked
a = pd.read_csv(f"{R}/rwr/after_touch_rows.csv"); a = a[a.run == "rwr1_heldout"]
order = ["put_the_bowl_on_the_stove", "put_the_bowl_on_top_of_the_cabinet", "put_the_bowl_on_the_plate", "put_the_cream_cheese_in_the_bowl", "put_the_wine_bottle_on_the_rack", "push_the_plate_to_the_front_of_the_stove"]
nice = ["Plate onto\nthe stove", "Plate onto\nthe cabinet", "Wine bottle\nonto the plate", "Wine bottle\ninto the bowl", "Cream cheese\nonto the rack", "Push the\ncream cheese"]
cats = [("1", "Never lifted", RED), ("2", "Lifted, not carried", "#F4A261"), ("3", "Carried part way", "#7FA3E0"), ("4", "Reached goal, no success", LG), ("5", "Success", BLUE)]
fig, ax = plt.subplots(figsize=(15, 7)); bot = np.zeros(len(order))
for k, n, c in cats:
    v = np.array([(a[a.task == o].outcome.str.startswith(k)).sum() for o in order]); ax.bar(nice, v, bottom=bot, label=n, color=c, width=0.62); bot += v
ax.set_ylabel("Episodes that touched\nthe instructed object"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=19); ax.tick_params(axis="x", labelsize=17); save(fig, "chart_aftertouch.png")

# 6 clip: original vs RWR on held-out initial states
df = t.set_index("original_task"); F = cv2.FONT_HERSHEY_SIMPLEX
def pane(fr, pI, pO, text, col):
    im = cv2.resize(fr, (448, 448), interpolation=cv2.INTER_CUBIC)
    for p, c in ((pI, (40, 200, 60)), (pO, (230, 50, 50))): cv2.circle(im, (int(p[0] * 2), int(p[1] * 2)), 16, c, 2, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (448, 26), (255, 255, 255), -1); cv2.putText(im, text, (6, 19), F, 0.55, col, 2, cv2.LINE_AA); return im
rows = []
for task in ("put_the_bowl_on_the_stove", "put_the_bowl_on_top_of_the_cabinet", "put_the_wine_bottle_on_the_rack"):
    r = df.loc[task]; pI, pO = json.loads(r.first_reach_instructed_uv), json.loads(r.first_reach_original_uv)
    zb = np.load(f"{R}/rwr/eval_base/idm_instructed/libero_goal__{task}__init30.npz"); zr = np.load(f"{R}/rwr/eval_r1/idm_instructed/libero_goal__{task}__init30.npz")
    n = 60; fr = []
    for j in range(n):
        body = np.concatenate([pane(zb["frames"][min(j, len(zb["frames"]) - 1)], pI, pO, "Original model", (90, 90, 90)), np.full((448, 6, 3), 255, np.uint8),
                               pane(zr["frames"][min(j, len(zr["frames"]) - 1)], pI, pO, "After RWR (no injection)", (31, 72, 153))], 1)
        head = np.full((34, body.shape[1], 3), 255, np.uint8); cv2.putText(head, f'"{r.instruction}"', (6, 24), F, 0.62, (0, 0, 0), 2, cv2.LINE_AA)
        fr.append(np.concatenate([head, body], 0))
    rows.append(fr)
clip = [np.concatenate([np.concatenate([rows[k][j], np.full((rows[k][j].shape[0], 10, 3), 255, np.uint8)], 1) for k in range(3)], 1)[:, :-10] for j in range(60)]
clip = [np.pad(f, ((0, f.shape[0] % 2), (0, f.shape[1] % 2), (0, 0)), constant_values=255) for f in clip]
imageio.mimsave(os.path.join(OUT, "rwr_before_after.mp4"), clip + [clip[-1]] * 10, fps=10, quality=8)
imageio.imwrite(os.path.join(OUT, "rwr_before_after_still.png"), clip[-1])
# 7 still for the 4-case clip
rd = imageio.get_reader(f"{R}/demo/grid.mp4"); fr = [f for f in rd]; imageio.imwrite(os.path.join(OUT, "grid_still.png"), fr[min(60, len(fr) - 1)]); print("grid", fr[0].shape, len(fr), "clip", clip[0].shape)
