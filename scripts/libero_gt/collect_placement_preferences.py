"""Record release-policy trajectories and exact conditioning for matched LIBERO preference pairs."""

import argparse
import hashlib
import json
from collections import defaultdict
from multiprocessing.connection import Client
from pathlib import Path
from time import monotonic

import numpy as np

from imag_rollout import quat2axisangle
from lp_common import load_init_states, make_env, parse_bddl, raw_to_model_image, restore
from plate_stove_rollout import publish_episode

CHECKPOINTS = {
    "original": (
        "libero_uncond_2cam224.pt",
        "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579",
    ),
    "optional-idm": (
        "libero_optional_idm_2cam224.pt",
        "26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4",
    ),
}
MODEL_REVISION = "8eaceeb24c3cc92ff2a9c9a9d266a4941b836705"
PROFILES = {
    "PP": "paper_i2v",
    "IDENTITY": "identity",
    "DENSE": "dense_ode",
    "FT": "trajectory_noise",
    "PPROI": "object_motion",
    "BPP": "paper_i2v",
    "BBASE": "identity",
    "TSA": "temporal_roi",
    "TSA0": "temporal_roi",
}


def digest_array(array):
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def model_inputs(obs):
    rgb = np.concatenate(
        [raw_to_model_image(obs[key]) for key in ("agentview_image", "robot0_eye_in_hand_image")], axis=1
    )
    proprio = np.concatenate(
        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
    ).astype(np.float32)
    return rgb, proprio


def replay_fork_prefix(env, obs, source, step, task, idx, bddl):
    """Restore only previously executed actions, then verify the actual branching observation."""
    if not 0 < step < 400:
        raise ValueError(
            "A fork must start between episode reset and the original 400-control deadline."
        )
    core = env.env
    with np.load(source, allow_pickle=False) as trace:
        if (
            str(trace["instruction"]) != task["language"]
            or int(trace["init_idx"]) != idx
            or str(trace["bddl_sha256"]) != hashlib.sha256(bddl.read_bytes()).hexdigest()
            or str(trace["model_kind"]) != "original"
            or str(trace["arm"]) != "native"
            or not np.array_equal(core.sim.get_state().flatten(), trace["initial_sim_state"])
        ):
            raise ValueError("The fork source task or initial physics does not match this environment.")
        steps = trace["replan_steps"]
        indices = np.flatnonzero(steps == step)
        if len(indices) != 1:
            raise ValueError("The fork must be a recorded native replan boundary.")
        actions, positions, goals = (
            trace["actions"][:step],
            trace["obj_pos"][: step + 1],
            trace["goal"][: step + 1],
        )
        names = trace["obj_names"].tolist()
        body_ids = [core.obj_body_id[n] for n in names]
        for t, action in enumerate(actions):
            if goals[t] or not np.array_equal(positions[t], core.sim.data.body_xpos[body_ids]):
                raise ValueError(f"Recorded physics diverged before fork action {t}.")
            obs, _, done, _ = env.step(action)
            if done or bool(core._check_success()) != goals[t + 1]:
                raise ValueError(f"Unexpected terminal state during fork replay at {t+1}.")
        rgb, proprio = model_inputs(obs)
        k = int(indices[0])
        if (
            not np.array_equal(positions[-1], core.sim.data.body_xpos[body_ids])
            or not np.array_equal(rgb, trace["replan_rgb"][k])
            or not np.array_equal(proprio, trace["replan_state"][k])
        ):
            raise ValueError(
                "Branch-point physical state, RGB, or proprioception differs from the source."
            )
    return obs, hashlib.sha256(source.read_bytes()).hexdigest()


def episode(env, init, task, args, conn, idx, seed):
    clock = monotonic()
    obs = restore(env, init)
    source_sha = ""
    if args.fork_source:
        obs, source_sha = replay_fork_prefix(
            env, obs, args.fork_source, args.fork_step, task, idx, args.bddl
        )
    limit = 400 - args.fork_step
    core = env.env
    sim = core.sim
    initial_sim = np.asarray(sim.get_state().flatten(), dtype=np.float64).copy()
    rgb, initial_proprio = model_inputs(obs)
    names = list(core.obj_body_id)
    ids = [core.obj_body_id[name] for name in names]
    target_name = task["goal"][0][1]
    target = core.objects_dict[target_name]
    fingers = core.robots[0].gripper.important_geoms
    data = defaultdict(list)
    actions = []

    def record_state():
        data["obj_pos"].append(sim.data.body_xpos[ids].copy())
        data["eef_xyz"].append(sim.data.site_xpos[core.robots[0].eef_site_id].copy())
        data["goal"].append(bool(core._check_success()))
        for key in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad"):
            data[key + "_contact"].append(bool(core.check_contact(fingers[key], target)))

    record_state()
    if data["goal"][0]:
        raise ValueError("A reset with the goal already true cannot supply a placement demonstration.")
    data["frames"].append(rgb)
    data["frame_steps"].append(0)
    while len(actions) < limit and not data["goal"][-1]:
        step = len(actions)
        rgb, state = model_inputs(obs)
        request = dict(
            rgb=rgb,
            state=state,
            text=task["language"],
            mode="original" if args.model_kind == "original" else "idm",
            seed=seed,
            release_schedule=args.policy != "author_schedule",
            record_action_margin=True,
        )
        if args.policy in ("head_reference", "head_trained", "head_multi"):
            request["preference_head"] = args.policy.removeprefix("head_")
        if args.policy in PROFILES:
            request["video_refinement"] = {"profile": PROFILES[args.policy]}
            if args.policy in ("FT", "BPP", "BBASE", "PPROI", "TSA", "TSA0"):
                from placement_video_geometry import spatial_condition

                touch = data["left_finger_contact"][-1] or data["right_finger_contact"][-1]
                target_idx = names.index(target_name)
                rise = data["obj_pos"][-1][target_idx, 2] - data["obj_pos"][0][target_idx, 2]
                extra, geometry = spatial_condition(env, task, rgb, touch and rise >= 0.03, args.policy)
                request.update(extra)
                data["placement_geometry_json"].append(json.dumps(geometry))
            request["want_video"] = step in (0, 40, 100, 200)
        if request["text"] != task["language"]:
            raise RuntimeError("Actor instruction diverged from the active BDDL.")
        data["actor_instructions"].append(request["text"])
        conn.send(request)
        rep = conn.recv()
        if "error" in rep:
            raise RuntimeError(rep["error"])
        checkpoint, ck_hash = CHECKPOINTS[args.model_kind]
        if rep["model_kind"] != args.model_kind or rep["checkpoint_name"] != checkpoint:
            raise RuntimeError("The inference service did not confirm the requested release.")
        wanted_head = request.get("preference_head", "reference")
        if rep.get("active_action_head", "reference") != wanted_head or bool(
            rep.get("action_head_sha256")
        ) != (wanted_head != "reference"):
            raise RuntimeError("Inference service did not confirm the selected native or trained head.")
        if args.policy in PROFILES and "video_refinement" not in rep.get("guidance", {}):
            raise RuntimeError("The requested video method was not present in the model response.")
        if args.policy in ("BPP", "BBASE") and "original_forecast_bridge" not in rep["guidance"]:
            raise RuntimeError("The original-checkpoint bridge was not applied.")
        chunk = np.asarray(rep["action"])
        if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
            raise ValueError("Invalid native action chunk.")
        data["replan_steps"].append(step)
        data["replan_rgb"].append(rgb)
        data["replan_state"].append(state)
        data["predicted_chunks"].append(chunk)
        if "continuous_grip" in rep:
            data["continuous_grip"].append(rep["continuous_grip"])
        if "video" in rep:
            data["prediction_steps"].append(step)
            data["predicted_videos"].append(rep["video"])
        data["guidance_json"].append(json.dumps(rep.get("guidance", {})))
        for a in chunk[: min(10, limit - step)]:
            obs, _, done, _ = env.step(a)
            actions.append(a.copy())
            record_state()
            if bool(done) != data["goal"][-1]:
                raise RuntimeError("LIBERO done disagrees with the active BDDL predicate.")
            if len(actions) % 4 == 0 or done:
                data["frames"].append(model_inputs(obs)[0])
                data["frame_steps"].append(len(actions))
            if done:
                break
    arr = {k: np.asarray(v) for k, v in data.items()}
    n = len(actions)
    arr.update(
        actions=np.asarray(actions),
        executed_prefix_lengths=np.diff(np.append(arr["replan_steps"], n)),
        initial_sim_state=initial_sim,
        initial_state_sha256=digest_array(initial_sim),
        initial_rgb=arr["frames"][0],
        initial_proprio=initial_proprio,
        source_init_sha256=digest_array(init),
        environment_seed=42,
        seed=seed,
        noise_seed=seed,
        init_idx=idx,
        max_steps=limit,
        horizon_from_reset=400,
        fork_origin_step=args.fork_step,
        fork_source_trajectory_sha256=source_sha,
        final_step_from_reset=args.fork_step + n,
        control_freq_hz=float(core.control_freq),
        n_steps=n,
        success=bool(arr["goal"][-1]),
        model_kind=args.model_kind,
        model_class=rep["model_class"],
        sigma_shift=np.nan if rep["sigma_shift"] is None else rep["sigma_shift"],
        action_head_sha256=rep.get("action_head_sha256", ""),
        active_action_head=rep.get("active_action_head", "reference"),
        reference_checkpoint_sha256=ck_hash,
        checkpoint_name=checkpoint,
        checkpoint_revision=MODEL_REVISION,
        arm=args.policy,
        task_variant=args.variant,
        scene_group_id=args.scene,
        split=args.split,
        original_target_id=args.original_target,
        official_target_id=target_name,
        official_goal=json.dumps(task["goal"]),
        instruction=task["language"],
        bddl_sha256=hashlib.sha256(args.bddl.read_bytes()).hexdigest(),
        init_file_sha256=hashlib.sha256(args.states.read_bytes()).hexdigest(),
        obj_names=np.asarray(names),
        elapsed_seconds=monotonic() - clock,
    )
    if args.shift_manifest is not None:
        arr["initial_placement_json"] = json.dumps(
            args.shift_manifest["validated"][str(idx)], sort_keys=True
        )
        arr["placement_config_sha256"] = args.shift_manifest["source_config_sha256"]
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fork-source", type=Path, help="verified full original native episode for a development suffix"
    )
    ap.add_argument("--fork-step", type=int, default=0)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--task-assets", type=Path, help="prepared assets from prepare_placement_tasks.py")
    ap.add_argument(
        "--sim-root", type=Path, default=Path(__file__).resolve().parents[2] / "third_party/LIBERO-PRO"
    )
    ap.add_argument("--bddl", type=Path)
    ap.add_argument("--states", type=Path)
    ap.add_argument("--scene")
    ap.add_argument("--original-target")
    ap.add_argument("--split", required=True, choices=("train", "dev", "test"))
    ap.add_argument("--model-kind", required=True, choices=CHECKPOINTS)
    ap.add_argument(
        "--policy",
        required=True,
        choices=("native", "author_schedule", "head_reference", "head_trained", "head_multi", *PROFILES),
    )
    ap.add_argument("--inits", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()
    if bool(args.fork_source) != bool(args.fork_step):
        ap.error("--fork-source and a positive --fork-step must be supplied together.")
    if args.fork_source and (
        args.model_kind != "original" or args.policy not in ("native", "head_reference")
    ):
        ap.error("The development suffix uses the original native actor with the original head.")
    if args.task_assets:
        if any((args.bddl, args.states, args.scene, args.original_target)):
            ap.error("Choose prepared task assets or explicit scene paths.")
        manifest = json.loads(Path(__file__).with_name("placement_task_assets.json").read_text())
        if args.variant not in manifest["variants"]:
            ap.error("Unknown prepared task variant.")
        entry = manifest["variants"][args.variant]
        root = args.sim_root if entry["bddl_root"] == "sim" else args.task_assets
        args.bddl = root / entry["bddl"]
        args.states = args.task_assets / entry["states"]
        args.scene, args.original_target = entry["scene"], entry["original_target"]
    elif not all((args.bddl, args.states, args.scene, args.original_target)):
        ap.error("Supply --task-assets or the BDDL, states, scene, and original target.")
    if args.policy in ("BPP", "BBASE") and args.model_kind != "original":
        ap.error("The two-pass forecast bridge applies only to original FastWAM.")
    if args.policy == "author_schedule" and args.model_kind != "optional-idm":
        ap.error("The per-scheduler author control applies only to Optional-IDM.")
    states = load_init_states(args.states)
    if any(i < 0 or i >= len(states) for i in args.inits):
        ap.error("An initialization index is outside this task's state archive.")
    task = parse_bddl(args.bddl)
    args.shift_manifest = None
    geometry = args.states.with_name("geometry.json")
    if args.states.name == "initial_states.pruned_init" and geometry.is_file():
        args.shift_manifest = json.loads(geometry.read_text())
        if args.shift_manifest["target"] != task["goal"][0][1] or any(
            str(i) not in args.shift_manifest["validated"] for i in args.inits
        ):
            ap.error("This target or requested initial state lacks a physically validated translation.")
    env = make_env(args.bddl)
    try:
        with Client(("127.0.0.1", args.port), authkey=b"imag") as conn:
            for idx in args.inits:
                for seed in args.seeds:
                    dest = (
                        args.out
                        / args.variant
                        / args.model_kind
                        / args.policy
                        / f"init{idx:02}"
                        / f"seed{seed:02}.npz"
                    )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() or dest.is_symlink():
                        raise FileExistsError(dest)
                    result = episode(env, states[idx], task, args, conn, idx, seed)
                    publish_episode(dest, result)
                    print(
                        f"{dest} goal={result['success']} controls={result['n_steps']} seconds={result['elapsed_seconds']:.1f}",
                        flush=True,
                    )
    finally:
        env.close()


if __name__ == "__main__":
    main()
