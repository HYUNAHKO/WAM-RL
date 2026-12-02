"""Qualitative figures from eval runs (eval_robofollow.py output dirs: shard*/results.json, videos/, traj/).

  mirage   <out.png> <normal_run> <other_run> [<third_run>] [--task NAME --round R]
           same seed => same first frame; rows = runs (instruction actually sent), cols = keyframes
  overlay  <out.png> <normal_run> <taxonomy.json>
           top-down EEF xy of the instructed arm for L1/T1 failures, with instructed object (star),
           old training-layout target position (X) and the object chosen (circle)
  blank    <out.png> <blank_run>
           blank-instruction episodes in which the policy still grasped an object
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v3 as iio

COLORS = {"large_red_cylinder": "#d62728", "small_red_cube": "#ff9896", "large_blue_cube": "#1f3fbf",
          "small_blue_cylinder": "#7fa6ff", "green_bowl": "#2ca02c", "yellow_bowl": "#dbb40c"}


def load(run):
    rows = []
    for f in sorted(Path(run).glob("shard*/results.json")):
        for r in json.loads(f.read_text()):
            r["_dir"] = f.parent
            rows.append(r)
    return rows


def keyframes(r, k=5):
    v = iio.imread(r["_dir"] / r["video"])
    idx = np.linspace(0, len(v) - 1, k).round().astype(int)
    return [v[i] for i in idx], idx


def mirage(out, runs, task=None, rnd=None):
    tables = [{(r["task"], r["round"]): r for r in load(run)} for run in runs]
    keys = sorted(set.intersection(*[set(t) for t in tables]))
    if task:
        keys = [k for k in keys if k[0] == task and (rnd is None or k[1] == int(rnd))]
    if not keys:
        raise SystemExit("no common episode")
    # prefer an episode where the normal run failed intent at L1 (the 'mirage' case), else first
    pick = next((k for k in keys if k[0].startswith("L1") and not tables[0][k]["intent_ok"]), keys[0])
    fig, axes = plt.subplots(len(runs), 5, figsize=(15, 2.9 * len(runs)))
    for i, t in enumerate(tables):
        r = t[pick]; frames, idx = keyframes(r)
        for j, (fr, ix) in enumerate(zip(frames, idx)):
            ax = axes[i, j]; ax.imshow(fr); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{r.get('lang_mode', 'normal')}\nIS={100 * r['intent_score']:.0f}", fontsize=9)
            ax.set_title(f"t={ix}", fontsize=8)
        axes[i, 2].set_xlabel(f"sent: \"{r.get('policy_instruction', r['instruction'])}\"", fontsize=9)
    fig.suptitle(f"{pick[0]} round {pick[1]} (seed {tables[0][pick]['seed']}); true: \"{tables[0][pick]['instruction']}\"", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); print("wrote", out, pick)
    return pick


def overlay(out, run, tax_json, n=6):
    rows = {f"{r['task']}_r{r['round']}_s{r['seed']}": r for r in load(run)}
    tax = json.loads(Path(tax_json).read_text())
    eps = [e for e in tax["episodes"] if e["category"].startswith("i_positional")][:n]
    eps += [e for e in tax["episodes"] if e["category"] == "ii_other_distractor"][: max(0, n - len(eps))]
    if not eps:
        raise SystemExit("no positional/distractor episodes")
    cols = min(3, len(eps)); nrow = int(np.ceil(len(eps) / cols))
    fig, axes = plt.subplots(nrow, cols, figsize=(4.2 * cols, 4 * nrow), squeeze=False)
    ref = tax["l0_reference_xy"]
    for ax, e in zip(axes.flat, eps):
        r = rows[f"{e['task']}_r{e['round']}_s{e['seed']}"]
        z = np.load(r["_dir"] / r["traj"]); names = [str(s) for s in z["obj_names"]]
        arm = r["task_meta"]["arm"]
        for i, nm in enumerate(names):
            p = z["obj_pos"][i, 0]
            ax.scatter(p[0], p[1], s=260 if "bowl" in nm else 140, c=COLORS.get(nm, "gray"), alpha=0.85,
                       marker="o" if "bowl" in nm else "s", edgecolors="k")
        src = names.index(e["instructed"]); ps = z["obj_pos"][src, 0]
        ax.scatter(ps[0], ps[1], marker="*", s=380, c="lime", edgecolors="k", zorder=5, label="instructed (now)")
        old = ref.get(r["base_task_type"])
        if old is not None:
            ax.scatter(old[0], old[1], marker="X", s=260, c="k", zorder=5, label="instructed (train layout)")
        ee = z[f"ee_{arm}"]
        ax.plot(ee[:, 0], ee[:, 1], "-", c="m", lw=1.6, label=f"{arm} EEF")
        if e.get("t") is not None:
            ax.scatter(ee[e["t"], 0], ee[e["t"], 1], marker="o", s=90, facecolors="none", edgecolors="m", lw=2, zorder=6, label="first close")
        ax.set_title(f"{e['task'][:38]}\n{e['category']} (chose {e.get('chosen')})", fontsize=8)
        ax.set_aspect("equal"); ax.set_xlim(-0.30, 0.25); ax.set_ylim(-0.25, 0.15); ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(eps):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Top-down EEF paths (x, y in m)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=130); print("wrote", out)


def blank(out, run, n=3):
    sys.path.insert(0, str(Path(__file__).parent))
    from l1_taxonomy import chosen_object
    rows = load(run); picks = []
    for r in rows:
        name, info = chosen_object(r)
        if name is not None and info.get("rule") == "first_close":
            picks.append((r, name))
        if len(picks) >= n:
            break
    if not picks:
        raise SystemExit("no blank episode with a grasp")
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 2.9 * len(picks)), squeeze=False)
    for i, (r, name) in enumerate(picks):
        frames, idx = keyframes(r)
        for j, (fr, ix) in enumerate(zip(frames, idx)):
            ax = axes[i, j]; ax.imshow(fr); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"t={ix}", fontsize=8)
        axes[i, 0].set_ylabel(f"{r['task'][:28]}\nr{r['round']}", fontsize=8)
        axes[i, 2].set_xlabel(f"instruction sent: \"\" (blank) -> closed gripper on {name}", fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=130); print("wrote", out)


if __name__ == "__main__":
    cmd, out, *rest = sys.argv[1:]
    kw = {}
    if "--task" in rest:
        i = rest.index("--task"); kw["task"] = rest[i + 1]; rest = rest[:i] + rest[i + 2:]
    if "--round" in rest:
        i = rest.index("--round"); kw["rnd"] = rest[i + 1]; rest = rest[:i] + rest[i + 2:]
    {"mirage": lambda: mirage(out, rest, **kw), "overlay": lambda: overlay(out, *rest),
     "blank": lambda: blank(out, *rest)}[cmd]()
