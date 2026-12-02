"""Overnight part 2 (final-report experiments 4 and 5); started after night1 has finished.

4  Object-suite conditions with the instructed object moved to distance bins 0-30 cm from its training position
   (placements from place_gen.py): original model on all bins; weak attention injection on the near bins (0-10 cm)
5  GRPO smoke test (grpo_smoke.py)
"""
import os
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from orch import LOG, W, note, run_jobs, sh

F = f"{W}/results/final"


def main():
    note("night2 start")
    t0 = time.time()
    while not os.path.exists(f"{F}/4_position/place.json") and time.time() - t0 < 3 * 3600:
        time.sleep(30)
    if os.path.exists(f"{F}/4_position/place.json"):
        try:
            t = pd.read_csv(f"{W}/results/libero_gt/gt_all24/gt_table_imagination_main16.csv")
            obj = list(t[t.suite == "libero_object"].original_task)
            pl = ["--place", f"{F}/4_position/place.json"]
            jobs = [dict(name="pos_base", xattn=None, out=f"{F}/4_position/base", inits=list(range(24)), arm="idm_instructed", conditions=obj, nclients=5, extra=pl),
                    dict(name="pos_inject", xattn=None, out=f"{F}/4_position/inject_near", inits=list(range(8)), arm="idm_inj_a2_s3", conditions=obj, nclients=5, extra=pl)]
            run_jobs(jobs, "pos", port0=6700)
        except Exception as e:
            note(f"FAILED 4_position rollouts: {e!r}")
    else:
        note("FAILED 4_position: placement generator did not produce place.json within 3 h (logs/final/place_gen.log)")
    try:
        cmd = (f"export PYTHONPATH=$PYTHONPATH:{W}/scripts/libero_gt && $FWPY -u scripts/final/grpo_smoke.py --out {F}/5_grpo --iters 60")
        p = sh(cmd, f"{LOG}/grpo_smoke.log", "scripts/fw_env.sh", {"CUDA_VISIBLE_DEVICES": "0"})
        p.wait(timeout=2 * 3600)
        if not os.path.exists(f"{F}/5_grpo/grpo_smoke_summary.txt"):
            note("FAILED 5_grpo: smoke test did not finish (logs/final/grpo_smoke.log)")
        else:
            note("done 5_grpo smoke test")
    except Exception as e:
        note(f"FAILED 5_grpo: {e!r}")
    try:
        subprocess.run(["bash", "-c", f"cd {W} && source scripts/libero_gt/env.sh && $LPY scripts/final/summarize.py > {LOG}/summarize.log 2>&1"], timeout=3600)
    except Exception as e:
        note(f"FAILED summary: {e!r}")
    note("night2 end")
    open(f"{F}/night2.done", "w").write("done\n")


if __name__ == "__main__":
    main()
