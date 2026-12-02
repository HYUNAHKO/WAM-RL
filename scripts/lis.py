"""5c Language Influence Score (our auxiliary metric, open-loop, not from RoboFollow).

For saved first observations o (adapter obs0_*.npz from an eval run):
  num = mean over pairs i != j of d(a(o, l_i; eps0), a(o, l_j; eps0))      (instruction changes, same noise seed)
  den = mean over i of d(a(o, l_i; eps0), a(o, l_i; eps1))                  (noise seed changes, same instruction)
  LIS = E_o[num] / E_o[den]
d = mean L2 distance between denormalised 32-step joint-action chunks (14-D), plus the same for the chunk's final
joint target. Instructions l_i: the true instruction and K-1 instructions of other Scene 2 eval tasks of the same
arm/action with a different instructed object (configs/instruction_map_shuffled_scene2_table.json).
usage: lis.py <ckpt> <stats> <eval_run_dir> <out_json> [n_obs] [gpu]
"""
import os
import glob, json, random, sys
from pathlib import Path
import numpy as np

W = Path(os.environ["WAM_ROOT"])
sys.path.insert(0, str(W / "scripts"))


def main(ckpt, stats, run_dir, out_json, n_obs=60, K=3, seeds=(0, 1)):
    from fastwam_robofollow_policy import FastWAMRoboFollow
    pol = FastWAMRoboFollow(ckpt=ckpt, dataset_stats=stats)
    table = json.loads((W / "configs/instruction_map_shuffled_scene2_table.json").read_text())
    pool = {}
    for r in table:
        pool.setdefault((r["level"], r["instruction"]), set()).add(r["shuffled_instruction"])
    by_instr = {r["instruction"]: r for r in table}
    files = sorted(glob.glob(f"{run_dir}/**/obs0_*.npz", recursive=True))
    rng = random.Random(0); rng.shuffle(files)
    rows = []
    for f in files[: int(n_obs)]:
        z = np.load(f)
        true = str(z["instruction"])
        if true not in by_instr:
            continue
        level = by_instr[true]["level"]
        alts = sorted({r["instruction"] for r in table if r["level"] == level and r["source"] != by_instr[true]["source"]
                       and r["instruction"] != true})
        instrs = [true] + rng.sample(alts, min(K - 1, len(alts)))
        obs = {"observation": {"head_camera": {"rgb": z["head"]}, "left_camera": {"rgb": z["left"]},
                               "right_camera": {"rgb": z["right"]}},
               "joint_action": {"vector": z["state"]}}
        A = {}
        for s in seeds:
            pol.inner.seed = s
            for l in instrs:
                A[(l, s)] = pol.inner._infer_action_chunk(observation=obs, instruction=l)
        d = lambda a, b: float(np.linalg.norm(a - b, axis=-1).mean())
        dend = lambda a, b: float(np.linalg.norm(a[-1] - b[-1]))
        num = [d(A[(a, seeds[0])], A[(b, seeds[0])]) for i, a in enumerate(instrs) for b in instrs[i + 1:]]
        den = [d(A[(l, seeds[0])], A[(l, seeds[1])]) for l in instrs]
        numE = [dend(A[(a, seeds[0])], A[(b, seeds[0])]) for i, a in enumerate(instrs) for b in instrs[i + 1:]]
        denE = [dend(A[(l, seeds[0])], A[(l, seeds[1])]) for l in instrs]
        rows.append({"obs": Path(f).name, "level": level, "instructions": instrs, "num": float(np.mean(num)),
                     "den": float(np.mean(den)), "num_end": float(np.mean(numE)), "den_end": float(np.mean(denE))})
        print(rows[-1]["level"], round(rows[-1]["num"], 4), round(rows[-1]["den"], 4), flush=True)
    out = {"definition": __doc__, "n_obs": len(rows), "K": K, "seeds": list(seeds), "per_level": {}}
    for lv in sorted({r["level"] for r in rows}):
        rs = [r for r in rows if r["level"] == lv]
        out["per_level"][lv] = {"n": len(rs), "LIS": np.mean([r["num"] for r in rs]) / np.mean([r["den"] for r in rs]),
                                "LIS_endpoint": np.mean([r["num_end"] for r in rs]) / np.mean([r["den_end"] for r in rs])}
    out["LIS_all"] = np.mean([r["num"] for r in rows]) / np.mean([r["den"] for r in rows]) if rows else None
    out["rows"] = rows
    Path(out_json).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["per_level"], indent=1, default=float), "LIS_all", out["LIS_all"])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], *(int(x) for x in a[4:5]))
