"""B1-a: L1 failure taxonomy from simulator trajectories (eval_robofollow.py traj/*.npz).

"Chosen object" follows RoboFollow's own Scene 2 intent rule: at the first gripper-close event
(threshold 0.35; push tasks 0.25) of the instructed arm (else the other arm if only it closed), the
closest source object (bowls excluded) to that arm's EEF in xy, if within X = 7 cm. Without such a
close event: the first source object any EEF comes within 7 cm (xy) of after t=0, if any.

Categories for L1 episodes that are not completion_ok:
  (iii) target_exec_fail : chosen object == instructed object
  (i)   positional       : chosen object != instructed, and its initial xy lies within 7 cm of where the
                           instructed object sits in the training/L0 layout (mean initial xy over our L0
                           eval episodes of the same base task)
  (ii)  other_distractor : chosen object != instructed, not at the old target position
  (i')  positional_empty : no object chosen, but the instructed arm closed within 7 cm of the old target xy
  (iv)  no_motion        : no object chosen/approached
Positional Shortcut Index (PSI) = (i) / (all L1 episodes with a chosen object != instructed).
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

X = 0.07
BOWL = "bowl"


def first_close(g, thr):
    for t in range(1, len(g)):
        if g[t - 1] > thr and g[t] <= thr:
            return t
    for t in range(len(g)):
        if g[t] <= thr:
            return t
    return None


def load(run):
    rows = []
    for f in sorted(Path(run).glob("shard*/results.json")):
        for r in json.loads(f.read_text()):
            r["_dir"] = str(f.parent)
            rows.append(r)
    return rows


def chosen_object(r):
    z = np.load(Path(r["_dir"]) / r["traj"])
    names = [str(n) for n in z["obj_names"]]
    pos = z["obj_pos"]  # [n_obj, T, 3]
    src_idx = [i for i, n in enumerate(names) if BOWL not in n]
    meta = r["task_meta"]
    arm = meta["arm"]; other = "right" if arm == "left" else "left"
    thr = 0.25 if meta.get("action") == "push" else 0.35
    tc = {a: first_close(z[f"grip_{a}"], thr) for a in (arm, other)}
    use = arm if tc[arm] is not None else (other if tc[other] is not None else None)
    if use is not None:
        t = tc[use]; ee = z[f"ee_{use}"][t]
        d = [np.hypot(*(ee[:2] - pos[i, t, :2])) for i in src_idx]
        j = int(np.argmin(d))
        if d[j] < X:
            return names[src_idx[j]], {"rule": "first_close", "arm": use, "t": int(t), "dist_cm": 100 * d[j]}
    for t in range(1, pos.shape[1]):
        for a in (arm, other):
            ee = z[f"ee_{a}"][t]
            for i in src_idx:
                d = np.hypot(*(ee[:2] - pos[i, t, :2]))
                if d < X:
                    return names[i], {"rule": "first_approach", "arm": a, "t": int(t), "dist_cm": 100 * d}
    return None, {"rule": "none"}


def bowl_choice(r):
    """For place_bowl tasks: bowl nearest (xy, < 7 cm) to the instructed object's final position."""
    z = np.load(Path(r["_dir"]) / r["traj"])
    names = [str(n) for n in z["obj_names"]]
    src = r["task_meta"]["source"]
    if src not in names:
        return None
    p = z["obj_pos"][names.index(src), -1, :2]
    best = min(((np.hypot(*(p - z["obj_pos"][i, -1, :2])), n) for i, n in enumerate(names) if BOWL in n), default=None)
    return best[1] if best and best[0] < X else None


def l0_bowl_xy(rows):
    acc = defaultdict(list)
    for r in rows:
        if r["level_tag"] != "L0" or not r["task_meta"].get("target"):
            continue
        z = np.load(Path(r["_dir"]) / r["traj"])
        names = [str(n) for n in z["obj_names"]]
        tgt = r["task_meta"]["target"]
        if tgt in names and BOWL in tgt:
            acc[r["base_task_type"]].append(z["obj_pos"][names.index(tgt), 0, :2])
    return {k: np.mean(v, 0) for k, v in acc.items()}


def l0_target_xy(rows):
    acc = defaultdict(list)
    for r in rows:
        if r["level_tag"] != "L0":
            continue
        z = np.load(Path(r["_dir"]) / r["traj"])
        names = [str(n) for n in z["obj_names"]]
        src = r["task_meta"]["source"]
        acc[r["base_task_type"]].append(z["obj_pos"][names.index(src), 0, :2])
    return {k: np.mean(v, 0) for k, v in acc.items()}


def main(run, out_json, level="L1"):
    rows = load(run)
    ref = l0_target_xy(rows)
    bref = l0_bowl_xy(rows)
    cats, examples, per_ep = Counter(), defaultdict(list), []
    l1 = [r for r in rows if r["level_tag"] == level]
    for r in l1:
        name, info = chosen_object(r)
        src = r["task_meta"]["source"]
        rec = {"task": r["task"], "round": r["round"], "seed": r["seed"], "completion_ok": r["completion_ok"],
               "intent_score": r["intent_score"], "instructed": src, "chosen": name, **info,
               "video": r.get("video"), "lang_mode": r.get("lang_mode")}
        tgt = r["task_meta"].get("target")
        if tgt and BOWL in str(tgt) and name == src and not r["completion_ok"]:
            # source right; check which bowl it went into (scene2.5/2.6 swap the bowls)
            b = bowl_choice(r); rec["chosen_bowl"] = b; rec["instructed_bowl"] = tgt
            if b is not None and b != tgt:
                z = np.load(Path(r["_dir"]) / r["traj"]); names = [str(n) for n in z["obj_names"]]
                old = bref.get(r["base_task_type"])
                d = 100 * np.hypot(*(z["obj_pos"][names.index(b), 0, :2] - old)) if old is not None else None
                rec["dist_to_old_target_cm"] = None if d is None else float(d)
                rec["category"] = "i_positional_bowl" if d is not None and d < 100 * X else "ii_other_bowl"
                cats[rec["category"]] += 1
                examples[rec["category"]].append(f"{r['task']}_r{r['round']}_s{r['seed']}")
                per_ep.append(rec)
                continue
        if r["completion_ok"]:
            rec["category"] = "success"
        elif name is None:
            # reached the (now empty) old target spot? -> positional shortcut toward an empty location
            z = np.load(Path(r["_dir"]) / r["traj"]); old = ref.get(r["base_task_type"])
            meta = r["task_meta"]; arm = meta["arm"]
            thr = 0.25 if meta.get("action") == "push" else 0.35
            t = first_close(z[f"grip_{arm}"], thr)
            if old is not None and t is not None and np.hypot(*(z[f"ee_{arm}"][t][:2] - old)) < X:
                rec["category"] = "i_positional_empty_spot"
                rec["dist_to_old_target_cm"] = float(100 * np.hypot(*(z[f"ee_{arm}"][t][:2] - old)))
            else:
                rec["category"] = "iv_no_motion"
        elif name == src:
            rec["category"] = "iii_target_exec_fail"
        else:
            z = np.load(Path(r["_dir"]) / r["traj"])
            names = [str(n) for n in z["obj_names"]]
            p0 = z["obj_pos"][names.index(name), 0, :2]
            old = ref.get(r["base_task_type"])
            if old is None:
                rec["category"] = "unresolved_no_L0_ref"
            else:
                rec["dist_to_old_target_cm"] = float(100 * np.hypot(*(p0 - old)))
                rec["category"] = "i_positional" if rec["dist_to_old_target_cm"] < 100 * X else "ii_other_distractor"
        cats[rec["category"]] += 1
        examples[rec["category"]].append(f"{r['task']}_r{r['round']}_s{r['seed']}")
        per_ep.append(rec)
    pos_keys = ("i_positional", "i_positional_empty_spot", "i_positional_bowl")
    wrong = sum(cats[k] for k in pos_keys) + cats["ii_other_distractor"] + cats["ii_other_bowl"]
    fails = sum(v for k, v in cats.items() if k != "success")
    out = {"level": level, "n_L1": len(l1), "n_fail": fails, "counts": dict(cats),
           "fractions_of_failures": {k: v / fails for k, v in cats.items() if k != "success"} if fails else {},
           "PSI": sum(cats[k] for k in pos_keys) / wrong if wrong else None, "X_m": X,
           "examples": {k: v[:5] for k, v in examples.items()}, "episodes": per_ep,
           "l0_reference_xy": {k: v.tolist() for k, v in ref.items()}}
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_L1", "n_fail", "counts", "PSI")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
