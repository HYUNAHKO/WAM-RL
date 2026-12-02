"""final/2c: on-policy RWR WITHOUT injection. The original model rolls out with the changed instruction (initial states
0-29, no injection, 2-camera logging), the reward-1 episodes are used exactly like round 1 (same training settings),
then held-out + leave-out evaluation."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from night1 import G, HELD, TRAIN
from orch import LOG, W, note, run_jobs, train, wait_train

R = f"{W}/results/libero_gt/rwr"
F = f"{W}/results/final/2c_onpolicy"


def main():
    note("night3 (2c on-policy RWR) start")
    try:
        run_jobs([dict(name="collect", xattn=None, out=f"{F}/collect", inits=list(range(30)), arm="idm_instructed", conditions=G,
                       nclients=8, lite=False, extra=["--full-until", "200"])], "c_collect", port0=6800)
    except Exception as e:
        note(f"FAILED 2c collection: {e!r}")
    data = f"--rwr {F}/collect/idm_instructed --replay {R}/r1/idm_original --steps 1500 --save-every 1500 --seed 0"
    specs = [(f"onpolicy_{k}", f"{F}/{k}_train", f"{data} --tasks {' '.join(TRAIN[k])}") for k in ("all6", "splitA", "splitB")]
    trained = []
    for i in range(0, len(specs), 2):
        procs = {}
        for g, (name, out, args) in enumerate(specs[i:i + 2]):
            procs[name] = (train(name, out, args, g), f"{out}/xattn_step1500.pt")
        trained += wait_train(procs)
    note(f"2c trained: {trained}")
    jobs = []
    for name, out, _ in specs:
        if name in trained:
            k = name.split("_")[-1]
            jobs.append(dict(name=name, xattn=f"{out}/xattn_step1500.pt", out=out.replace("_train", "_eval"), inits=list(range(30, 50)),
                             arm="idm_instructed", conditions=G if k == "all6" else HELD[k], nclients=4 if k == "all6" else 2))
    try:
        run_jobs(jobs, "c_eval", port0=6820)
    except Exception as e:
        note(f"FAILED 2c eval: {e!r}")
    for name, out, _ in specs:
        if "split" in name and os.path.exists(f"{out}/xattn_step1500.pt"):
            os.remove(f"{out}/xattn_step1500.pt")
    subprocess.run(["bash", "-c", f"cd {W} && source scripts/libero_gt/env.sh && $LPY scripts/final/summarize.py > {LOG}/summarize.log 2>&1"], timeout=3600)
    note("night3 end")
    open(f"{W}/results/final/night3.done", "w").write("done\n")


if __name__ == "__main__":
    main()
