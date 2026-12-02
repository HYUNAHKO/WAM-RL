"""Wrapper around robofollow.evaluate with identical seeds/scoring, plus:
  * sharding (--shard i --num-shards n) over the (task, round) list, for parallel sim workers
  * per-episode simulator trajectory dump (EEF xyz, gripper, object xyz per action) -> traj/*.npz
    (RoboFollow records these for scoring but does not save them; needed for the L1 failure taxonomy)
Upstream code is not modified: TrajectoryRecorder is subclassed and swapped in at import time.
Run from the RoboTwin root with the robotwin env.
"""
import argparse, json, os, sys, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RT = Path(os.environ["WAM_ROOT"]) / "third_party/RoboTwin"
sys.path.insert(0, str(RT))
ORIG_CWD = Path.cwd()
os.chdir(RT)

from robofollow.registry import SCENES, evaluation  # noqa: E402
from robofollow.runinfo import metadata, write_json  # noqa: E402
from robofollow.evaluate import summarize  # noqa: E402
import robofollow.evaluation.common as base  # noqa: E402

_LAST = {}


class DumpingRecorder(base.TrajectoryRecorder):
    def get_trajectory(self):
        t = super().get_trajectory()
        _LAST["traj"] = t
        return t


base.TrajectoryRecorder = DumpingRecorder


class LanguageCondition:
    """Diagnosis B1: replace the instruction the policy receives; the simulator/scorer keep the true task."""
    def __init__(self, policy, mode, mapping):
        self.policy, self.mode, self.mapping = policy, mode, mapping
        self.current_task, self.sent = None, None

    def reset(self):
        return self.policy.reset()

    def set_instruction(self, instruction):
        if self.mode == "normal":
            self.sent = instruction
        elif self.mode == "blank":
            self.sent = ""
        else:
            key = self.current_task
            if key not in self.mapping and key.startswith("T1_"):
                key = "L0_" + key[3:]  # T1 = L0 pickup task with moved target; same instruction -> same map
            self.sent = self.mapping[key]
        return self.policy.set_instruction(self.sent)

    def predict(self, obs):
        return self.policy.predict(obs)

    def close(self):
        return self.policy.close()


T1_SPOT = (-0.085, 0.06)  # empty, inside OPERATION_AREA, >=10 cm from every default object


def register_t1(module):
    """T1 (ours, not in RoboFollow): L0 pickup tasks with the instructed object moved to an empty spot.
    Old target location stays empty, so reaching it = positional shortcut without a confusable object."""
    import copy, dataclasses
    names = []
    for base in ["L0_pickup_red_cylinder", "L0_pickup_left_cube", "L0_pickup_right_cube", "L0_pickup_blue_cylinder"]:
        t = module.TASKS[base]
        var = f"scene2.T1_{t.source}"
        cfg = copy.deepcopy(module.SCENE_VARIANTS["default"]); cfg.name = var
        for o in cfg.objects:
            if o.name == t.source:
                o.position = T1_SPOT
        module.SCENE_VARIANTS[var] = cfg
        nt = dataclasses.replace(t, name=base.replace("L0_", "T1_"), scene=var, level_tag="T1", scenario_tag=var)
        module.TASKS[nt.name] = nt
        names.append(nt.name)
    return names


def task_meta(task):
    out = {}
    for k, v in vars(task).items():
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = repr(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene2")
    ap.add_argument("--levels", default="L0,L1,L2,L3")
    ap.add_argument("--tasks")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--actions-per-step", type=int, default=50)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--policy-factory")
    ap.add_argument("--policy-kwargs", default="{}")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--lang-mode", default="normal", choices=["normal", "blank", "shuffled"],
                    help="instruction actually sent to the policy; scoring always uses the true task")
    ap.add_argument("--lang-map", help="json {eval task name: instruction} for --lang-mode shuffled")
    args = ap.parse_args()
    levels = args.levels.split(",")
    module = evaluation(args.scene)
    if "T1" in levels:
        register_t1(module)
    names = args.tasks.split(",") if args.tasks else list(module.TASKS)
    tasks = [module.TASKS[n] for n in names if module.TASKS[n].level_tag in levels]
    trials = [(t, rd) for t in tasks for rd in range(1, args.rounds + 1)]
    trials = trials[args.shard::args.num_shards]
    out = (ORIG_CWD / args.output).resolve()
    (out / "traj").mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from robofollow.assets import require_installed
    require_installed(RT / "assets")
    from robofollow.policies import ValidatedPolicy, load_factory
    from robofollow.remote_policy import RemotePolicy
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    from robofollow.simulation import create_environment
    policy = ValidatedPolicy(load_factory(args.policy_factory, json.loads(args.policy_kwargs)) if args.policy_factory
                             else RemotePolicy(host="127.0.0.1", port=args.port, timeout=600.0))
    lang_map = json.loads((ORIG_CWD / args.lang_map).read_text()) if args.lang_map else {}
    policy = LanguageCondition(policy, args.lang_mode, lang_map)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else []
    done = {(r["task"], r["round"]) for r in results}
    run = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
           "arguments": {k: str(v) for k, v in vars(args).items()}, "n_trials": len(trials), **metadata()}
    write_json(out / "run.json", run)
    try:
        for task, rd in trials:
            if (task.name, rd) in done:
                continue
            seed = args.base_seed + rd * 100 + module._stable_hash32(task.name) % 1000
            env = None
            try:
                env = create_environment(args.scene, module, task, seed, runtime="fixed")
                policy.current_task = task.name
                result = module.run_once(env, policy, task, args.max_steps, args.actions_per_step)
                result["lang_mode"] = args.lang_mode
                result["policy_instruction"] = policy.sent
                frames = result.pop("frames")
                tag = f"{task.name}_r{rd}_s{seed}"
                if args.video:
                    import imageio.v2 as imageio
                    (out / "videos").mkdir(exist_ok=True)
                    imageio.mimsave(out / "videos" / f"{tag}.mp4", frames, fps=25)
                    result["video"] = f"videos/{tag}.mp4"
                t = _LAST.pop("traj")
                np.savez_compressed(out / "traj" / f"{tag}.npz",
                                    ee_left=np.asarray(t.ee["left"]), ee_right=np.asarray(t.ee["right"]),
                                    grip_left=np.asarray(t.grip["left"]), grip_right=np.asarray(t.grip["right"]),
                                    obj_names=np.asarray(list(t.obj_pos)),
                                    obj_pos=np.stack([np.asarray(t.obj_pos[k]) for k in t.obj_pos]))
                result.update(scene=args.scene, layout=task.scene, seed=seed, round=rd, level_tag=task.level_tag,
                              base_task_type=task.base_task_type, traj=f"traj/{tag}.npz", task_meta=task_meta(task))
                results.append(result)
                write_json(res_path, results)
                print(f"{task.name} r{rd}: intent={result['intent_score']:.3f} exec={result['exec_score']:.3f}", flush=True)
            finally:
                if env is not None:
                    env.close_env()
        run["status"] = "complete"
    except BaseException:
        run["status"] = "failed"
        run["error"] = traceback.format_exc()
        raise
    finally:
        run["completed_trials"] = len(results)
        write_json(out / "run.json", run)
        write_json(out / "summary.json", {"status": run["status"], "groups": summarize(results)})
        policy.close()


if __name__ == "__main__":
    main()
