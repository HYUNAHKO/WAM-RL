"""Overnight part 1 (final-report experiments 1, 2a, 3). Results under results/final/<experiment>/.

1  RWR round-1 retrained with training seeds 1 and 2 (all 6 conditions, split A, split B)
2a control: the same 180 injection rollouts WITHOUT the reward filter (all 6, split A, split B)
2b demo SFT: not runnable (no LIBERO-Goal demo has the changed goal of any of the 6 conditions) -> recorded only
3  forgetting: original model vs RWR round 1 on the 10 LIBERO-Goal + 10 LIBERO-Object original tasks, original
   instruction, 10 initial states each
Evaluation of 1 / 2a: held-out initial states 30-49, changed instruction, no injection, sampling seed 42;
all-6 models on the 6 Goal conditions, split models on their 2 held-out conditions.
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from orch import W, note, run_jobs, train, wait_train

R = f"{W}/results/libero_gt/rwr"
F = f"{W}/results/final"
G = ["push_the_plate_to_the_front_of_the_stove", "put_the_bowl_on_the_plate", "put_the_bowl_on_the_stove",
     "put_the_bowl_on_top_of_the_cabinet", "put_the_cream_cheese_in_the_bowl", "put_the_wine_bottle_on_the_rack"]
HELD = {"splitA": ["put_the_bowl_on_the_stove", "put_the_wine_bottle_on_the_rack"],
        "splitB": ["push_the_plate_to_the_front_of_the_stove", "put_the_bowl_on_top_of_the_cabinet"]}
TRAIN = {k: [t for t in G if t not in v] for k, v in HELD.items()}
TRAIN["all6"] = G
DATA = f"--rwr {R}/r1/idm_inj_a2_s3 --replay {R}/r1/idm_original --steps 1500 --save-every 1500"


def orig20_table():
    """table of the 20 original tasks for the forgetting check (same columns imag_rollout.py reads)"""
    sys.path.insert(0, f"{W}/scripts/libero_gt")
    os.environ.setdefault("LIBERO_CONFIG_PATH", f"{W}/data/libero_pro/config")
    sys.path.insert(0, f"{W}/third_party/LIBERO-PRO")
    from libero.libero import get_libero_path
    from lp_common import parse_bddl
    rows = []
    for su in ("libero_goal", "libero_object"):
        for f in sorted(glob.glob(os.path.join(get_libero_path("bddl_files"), su, "*.bddl"))):
            task = os.path.basename(f)[:-5]
            lang = task.replace("_", " ")       # the training / official-eval instruction is the file-name string (task.language), not the BDDL sentence
            rows.append(dict(suite=su, original_task=task, bddl_file=f, instruction=lang, original_instruction=lang,
                             init_file=os.path.join(get_libero_path("init_states"), su, task + ".pruned_init")))
    out = f"{F}/3_forgetting/orig20_table.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main():
    note("night1 start")
    note("2b demo SFT NOT RUN: none of the 6 changed Goal tasks has a LIBERO-Goal demo with the same goal "
         "(cream cheese->stove front, wine bottle->plate, plate->stove, plate->cabinet top, wine bottle->bowl, cream cheese->rack)")
    # ---- forgetting eval starts first (needs no training); trainings run next to it, one per GPU
    import threading
    res = {}

    def forgetting():
        try:
            tab = orig20_table()
            jobs = [dict(name=n, xattn=x, out=f"{F}/3_forgetting/eval_{n}", inits=list(range(10)), arm="idm_original", table=tab, nclients=5)
                    for n, x in (("base", None), ("rwr_r1", f"{R}/r1_train/xattn_step1500.pt"))]
            res["forget"] = run_jobs(jobs, "forget", port0=6600)
        except Exception as e:
            note(f"FAILED 3_forgetting: {e!r}")
    th = threading.Thread(target=forgetting)
    th.start()

    specs = []       # (name, out dir, args)
    for sd in (1, 2):
        for k in ("all6", "splitA", "splitB"):
            specs.append((f"seed{sd}_{k}", f"{F}/1_train_seed/seed{sd}/{k}_train", f"{DATA} --seed {sd} --tasks {' '.join(TRAIN[k])}"))
    for k in ("all6", "splitA", "splitB"):
        specs.append((f"nofilter_{k}", f"{F}/2a_nofilter/{k}_train", f"{DATA} --seed 0 --no-filter --tasks {' '.join(TRAIN[k])}"))
    trained = []
    for i in range(0, len(specs), 2):
        procs = {}
        for g, (name, out, args) in enumerate(specs[i:i + 2]):
            try:
                procs[name] = (train(name, out, args, g), f"{out}/xattn_step1500.pt")
            except Exception as e:
                note(f"FAILED training {name}: {e!r}")
        trained += wait_train(procs)
        note(f"trained so far: {trained}")
    th.join()

    jobs = []
    for name, out, _ in specs:
        if name not in trained:
            continue
        k = name.split("_")[-1]
        jobs.append(dict(name=name, xattn=f"{out}/xattn_step1500.pt", out=out.replace("_train", "_eval"), inits=list(range(30, 50)),
                         arm="idm_instructed", conditions=G if k == "all6" else HELD[k], nclients=4 if k == "all6" else 2))
    try:
        run_jobs(jobs, "eval12", port0=6620)
    except Exception as e:
        note(f"FAILED eval of experiments 1 / 2a: {e!r}")
    for name, out, _ in specs:           # split checkpoints are re-trainable (13 min); remove them to save 2.3 GB each
        if "split" in name and os.path.exists(f"{out}/xattn_step1500.pt"):
            os.remove(f"{out}/xattn_step1500.pt")
    note("night1 end")
    open(f"{F}/night1.done", "w").write("done\n")


if __name__ == "__main__":
    main()
