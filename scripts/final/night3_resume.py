"""Resume of final/2c after the host change on 12-02: only the held-out / leave-out evaluation was unfinished."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from night1 import G, HELD
from orch import LOG, W, note, run_jobs

F = f"{W}/results/final/2c_onpolicy"
note("night3 resume on the new host (1 GPU, EGL device 1): finishing the 2c evaluation; existing episodes are kept")
jobs = [dict(name=f"onpolicy_{k}", xattn=f"{F}/{k}_train/xattn_step1500.pt", out=f"{F}/{k}_eval", inits=list(range(30, 50)), arm="idm_instructed",
             conditions=G if k == "all6" else HELD[k], nclients=4 if k == "all6" else 2) for k in ("all6", "splitA", "splitB")]
try:
    run_jobs(jobs, "c_eval2", port0=6840)
except Exception as e:
    note(f"FAILED 2c eval (resume): {e!r}")
for k in ("splitA", "splitB"):
    n = sum(len(fs) for _, _, fs in os.walk(f"{F}/{k}_eval"))
    if n >= 40 and os.path.exists(f"{F}/{k}_train/xattn_step1500.pt"):
        os.remove(f"{F}/{k}_train/xattn_step1500.pt")
subprocess.run(["bash", "-c", f"cd {W} && source scripts/libero_gt/env.sh && $LPY scripts/final/summarize.py > {LOG}/summarize.log 2>&1"], timeout=3600)
note("night3 end")
open(f"{W}/results/final/night3.done", "w").write("done\n")
