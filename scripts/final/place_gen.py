"""final/4: randomised object placements for the Object-suite conditions (liberopro env, CPU only).

For each of the 10 Object conditions the INSTRUCTED object is moved to a point at distance d from its own training
position ("home" = where that object sits in its own original task, same initial-state index). d is drawn per bin
0-5, 5-10, ..., 25-30 cm, N placements per bin (initial state k -> bin k // N).
Checks: inside the table area used by the suite, >= MIN_GAP from every other object (one blocking object may be
swapped to the instructed object's old spot), visible in the agentview image, and after the 30 wait steps the moved
objects stay where they were put (not toppled / not pushed) and nothing else moved.
Output: <out>/place.json {original_task: {init: {object: [x, y]}}}, <out>/place_meta.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.environ["WAM_ROOT"], "scripts/libero_gt"))
from lp_common import (DUMMY_ACTION, ENV_SEED, NUM_STEPS_WAIT, WAM_ROOT, camera_params, load_init_states, make_env,
                       project_world_to_model)

BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30)]
MIN_GAP, BASKET_GAP = 0.085, 0.17


def settle(env, state, place=None):
    e = env.env
    env.seed(ENV_SEED)
    env.reset()
    env.set_init_state(state)
    if place:
        for nm, xy in place.items():
            j = e.objects_dict[nm].joints[0]
            q = e.sim.data.get_joint_qpos(j).copy()
            q[:2] = xy
            e.sim.data.set_joint_qpos(j, q)
        e.sim.forward()
    before = {n: e.sim.data.body_xpos[b].copy() for n, b in e.obj_body_id.items()}
    for _ in range(NUM_STEPS_WAIT):
        env.step(DUMMY_ACTION)
    after = {n: e.sim.data.body_xpos[b].copy() for n, b in e.obj_body_id.items()}
    return before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-bin", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bins", default=None, help="e.g. 5-10,10-15,15-20 (default: the six 5-cm bins up to 30 cm)")
    ap.add_argument("--init-start", type=int, default=0, help="first initial-state index to use")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    from libero.libero import get_libero_path
    t = pd.read_csv(os.path.join(WAM_ROOT, "results/libero_gt/gt_all24/gt_table_imagination_main16.csv"))
    t = t[t.suite == "libero_object"].reset_index(drop=True)
    global BINS
    if args.bins:
        BINS = [tuple(int(v) for v in b.split("-")) for b in args.bins.split(",")]
    n_init = len(BINS) * args.per_bin
    KS = list(range(args.init_start, args.init_start + n_init))
    # home position of every object = its position in its OWN original task, per initial state
    home, allxy = {}, []
    for r in t.itertuples():
        own = r.first_reach_original                      # the object this task was trained to pick
        env = make_env(os.path.join(get_libero_path("bddl_files"), "libero_object", r.original_task + ".bddl"))
        st = load_init_states(os.path.join(get_libero_path("init_states"), "libero_object", r.original_task + ".pruned_init"))
        for k in KS:
            _, a = settle(env, st[k])
            home[(own, k)] = a[own][:2].copy()
            allxy += [v[:2] for n, v in a.items() if "basket" not in n]
        env.close()
    allxy = np.array(allxy)
    lo, hi = allxy.min(0) - 0.02, allxy.max(0) + 0.02      # table area the suite actually uses (+2 cm)
    print("table area x", lo[0], hi[0], "y", lo[1], hi[1], flush=True)
    place, meta = {}, []
    for r in t.itertuples():
        env = make_env(os.path.join(WAM_ROOT, r.bddl_file))
        e = env.env
        st = load_init_states(os.path.join(WAM_ROOT, r.init_file))
        inst = r.first_reach_instructed
        place[r.original_task] = {}
        for k in KS:
            b0, b1 = BINS[(k - args.init_start) // args.per_bin]
            _, cur = settle(env, st[k])
            old = cur[inst][:2].copy()
            ok = None
            for _try in range(300):
                d, th = rng.uniform(b0, b1) / 100, rng.uniform(0, 2 * np.pi)
                xy = home[(inst, k)] + d * np.array([np.cos(th), np.sin(th)])
                if (xy < lo).any() or (xy > hi).any():
                    continue
                u, v, _, _ = project_world_to_model(camera_params(e.sim), np.array([xy[0], xy[1], cur[inst][2]]))
                if not (12 < u[0] < 212 and 12 < v[0] < 212):
                    continue
                near = [n for n, p in cur.items() if n != inst and np.linalg.norm(p[:2] - xy) < (BASKET_GAP if "basket" in n else MIN_GAP)]
                pl = {inst: xy.tolist()}
                if len(near) == 1 and "basket" not in near[0] and np.linalg.norm(old - xy) >= MIN_GAP:
                    if any(np.linalg.norm(p[:2] - old) < MIN_GAP for n, p in cur.items() if n not in (inst, near[0])):
                        continue
                    pl[near[0]] = old.tolist()             # swap the blocking object into the freed spot
                elif near:
                    continue
                if np.linalg.norm(old - xy) < 0.005 and len(pl) == 1:
                    pl = {inst: old.tolist()}
                before, after = settle(env, st[k], pl)
                good = all(np.linalg.norm(after[n][:2] - np.array(p)) < 0.015 and abs(after[n][2] - cur[n][2]) < 0.015 for n, p in pl.items())
                good = good and all(np.linalg.norm(after[n] - cur[n]) < 0.01 for n in cur if n not in pl)
                if good:
                    ok = (pl, float(np.linalg.norm(after[inst][:2] - home[(inst, k)])), _try)
                    break
            if ok is None:
                print("[skip]", r.original_task, k, "no valid placement in bin", (b0, b1), flush=True)
                meta.append(dict(original_task=r.original_task, init=k, bin=f"{b0}-{b1}", valid=False))
                continue
            place[r.original_task][str(k)] = ok[0]
            meta.append(dict(original_task=r.original_task, init=k, bin=f"{b0}-{b1}", valid=True, dist_cm=100 * ok[1], swapped=len(ok[0]) > 1,
                             tries=ok[2] + 1, baseline_dist_cm=100 * float(np.linalg.norm(old - home[(inst, k)])), instructed=inst))
            print("[ok]", r.original_task, k, (b0, b1), round(100 * ok[1], 1), "swap" if len(ok[0]) > 1 else "", flush=True)
        env.close()
    json.dump(place, open(os.path.join(args.out, "place.json"), "w"))
    m = pd.DataFrame(meta)
    m.to_csv(os.path.join(args.out, "place_meta.csv"), index=False)
    print(m.groupby("bin").valid.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
