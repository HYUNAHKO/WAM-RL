"""final/6: on-policy RWR rounds on the Object suite with moved objects (no injection anywhere).

Setting  10 Object conditions, changed instruction, instructed object placed 5-20 cm from its training position
         (placements of final/4, initial states 4-15 = 12 per condition, 120 episodes per round).
Round k  roll out the CURRENT policy on the 120 training placements (this is also its on-policy evaluation), reward
         1 = changed goal achieved, 0.5 = instructed object touched first, 0 otherwise; train the video cross-attention
         with reward-weighted regression on the rollouts of all rounds so far (+ original-instruction replay), starting
         from the current weights.
Final    original model vs last policy on 120 held-out placements (new positions, initial states 24-35).
"""
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from orch import LOG, W, note, run_jobs, train, wait_train

F = f"{W}/results/final/6_onpolicy_position"
PL = f"{W}/results/final/4_position/place.json"
ROUNDS = 3


def main():
    note("night4 (6: on-policy RWR rounds, Object suite, moved objects) start")
    t = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv")
    obj = list(t[t.suite == "libero_object"].original_task)
    try:   # replay data: original instruction, default layout
        run_jobs([dict(name="replay", xattn=None, out=f"{F}/replay", inits=[0, 1, 2, 3], arm="idm_original", conditions=obj, nclients=8,
                       lite=False, extra=["--full-until", "260"])], "p6_replay", port0=6900)
    except Exception as e:
        note(f"FAILED 6 replay collection: {e!r}")
    weights = None
    for k in range(ROUNDS + 1):
        try:
            run_jobs([dict(name=f"round{k}", xattn=weights, out=f"{F}/round{k}", inits=list(range(4, 16)), arm="idm_instructed", conditions=obj,
                           nclients=8, lite=False, extra=["--place", PL, "--full-until", "260"])], f"p6_r{k}", port0=6910 + k)
        except Exception as e:
            note(f"FAILED 6 round {k} rollouts: {e!r}")
            break
        if k == ROUNDS:
            break
        out = f"{F}/round{k}_train"
        dirs = " ".join(f"{F}/round{j}/idm_instructed" for j in range(k + 1))
        args = (f"--rwr {dirs} --replay {F}/replay/idm_original --graded --steps 1000 --save-every 1000 --seed {k}"
                + (f" --init {weights}" if weights else ""))
        ok = wait_train({f"p6_round{k}": (train(f"p6_round{k}", out, args, 0), f"{out}/xattn_step1000.pt")})
        if not ok:
            break
        weights = f"{out}/xattn_step1000.pt"
    hp = f"{F}/heldout/place.json"
    t0 = time.time()
    while not os.path.exists(hp) and time.time() - t0 < 2 * 3600:
        time.sleep(30)
    if os.path.exists(hp) and weights:
        try:
            jobs = [dict(name=n, xattn=x, out=f"{F}/heldout_{n}", inits=list(range(24, 36)), arm="idm_instructed", conditions=obj, nclients=5,
                         extra=["--place", hp]) for n, x in (("base", None), ("final", weights))]
            run_jobs(jobs, "p6_held", port0=6920)
        except Exception as e:
            note(f"FAILED 6 held-out eval: {e!r}")
    else:
        note("FAILED 6 held-out eval: no held-out placements or no trained weights")
    subprocess.run(["bash", "-c", f"cd {W} && source scripts/libero_gt/env.sh && $LPY scripts/final/report6.py > {LOG}/report6.log 2>&1"], timeout=3600)
    note("night4 end")
    open(f"{W}/results/final/night4.done", "w").write("done\n")


if __name__ == "__main__":
    main()
