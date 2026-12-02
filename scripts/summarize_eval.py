"""Merge sharded eval results; per-level IS/ES/CR (RoboFollow definitions) + Wilson 95% CIs.
IS/ES are means of fractional per-episode scores; we report a Wilson interval on the episode-level
full-intent rate (intent_ok) and a bootstrap 95% CI (2000 resamples, seed 0) on the mean scores."""
import json, math, sys, random
from collections import defaultdict
from pathlib import Path

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]

def boot(xs, B=2000, seed=0):
    r = random.Random(seed); n = len(xs)
    m = sorted(sum(xs[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [100 * m[int(0.025 * B)], 100 * m[int(0.975 * B)]]

def main(run_dir):
    run = Path(run_dir); rows = []
    for f in sorted(run.glob("shard*/results.json")):
        rows += json.loads(f.read_text())
    out = {"n_episodes": len(rows), "levels": {}}
    by = defaultdict(list)
    for r in rows: by[r["level_tag"]].append(r)
    for lv in sorted(by):
        rs = by[lv]; n = len(rs)
        tasks = defaultdict(list)
        for r in rs: tasks[r["task"]].append(r["completion_ok"])
        IS = [r["intent_score"] for r in rs]; ES = [r["exec_score"] for r in rs]
        k = sum(r["intent_ok"] for r in rs)
        out["levels"][lv] = {
            "n": n, "n_tasks": len(tasks),
            "IS": 100 * sum(IS) / n, "IS_boot95": boot(IS),
            "ES": 100 * sum(ES) / n, "ES_boot95": boot(ES),
            "CR_task_macro": 100 * sum(sum(v) / len(v) for v in tasks.values()) / len(tasks),
            "intent_full_rate": 100 * k / n, "intent_full_wilson95": wilson(k, n),
            "exec_full_rate": 100 * sum(r["exec_ok"] for r in rs) / n,
        }
    (run / "summary_ci.json").write_text(json.dumps(out, indent=1))
    for lv, v in out["levels"].items():
        print(f"{lv}: n={v['n']} IS={v['IS']:.1f} [{v['IS_boot95'][0]:.1f},{v['IS_boot95'][1]:.1f}] "
              f"ES={v['ES']:.1f} CR={v['CR_task_macro']:.1f} intent_full={v['intent_full_rate']:.1f}")

if __name__ == "__main__":
    main(sys.argv[1])
