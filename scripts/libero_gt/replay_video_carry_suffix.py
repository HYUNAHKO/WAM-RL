"""Continue a measured J3 lift with the released Optional-IDM, using only current feedback."""

import argparse
from collections import defaultdict
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from collect_placement_preferences import model_inputs
from lp_common import WAM_ROOT, load_init_states, make_env, parse_bddl, restore
from placement_video_geometry import spatial_condition
from plate_stove_rollout import PLATE, STOVE, SITE, TASK, publish_episode


def run(env, init, task, source, conn, policy, fork):
    obs = restore(env, init)
    e = env.env
    sim = e.sim
    names = source["obj_names"].tolist()
    body_ids = [e.obj_body_id[n] for n in names]
    target = e.objects_dict[PLATE]
    site = sim.model.site_name2id(SITE)
    body = e.obj_body_id[PLATE]
    fingers = e.robots[0].gripper.important_geoms
    plate_geoms = {sim.model.geom_name2id(n) for n in target.contact_geoms}
    table = sim.model.geom_name2id("table_collision")
    robot = {i for i in range(sim.model.ngeom) if (sim.model.geom_id2name(i) or "").startswith(("gripper0_", "robot0_"))}
    trace = defaultdict(list)
    initial_sim = sim.get_state().flatten().copy()
    start_height = float(sim.data.body_xpos[body, 2])
    historical_actions = source["actions"][:fork]
    positions = source["obj_pos"][: fork + 1]
    goals = source["goal"][: fork + 1]
    recorded_frames = source["frames"]
    reference_frames = dict(zip(source["frame_steps"], recorded_frames))
    expected = np.asarray(historical_actions)
    actions = []
    chunk = None
    for step in range(401):
        pose = sim.data.body_xpos[body_ids].copy()
        goal = bool(e._check_success())
        if step <= fork and (not np.array_equal(positions[step], pose) or goal != goals[step]):
            raise ValueError(f"J3 physics diverged at {step}.")
        trace["obj_pos"].append(pose)
        trace["stove_site_xyz"].append(sim.data.site_xpos[site].copy())
        trace["goal"].append(goal)
        for key in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad"):
            trace[key + "_contact"].append(bool(e.check_contact(fingers[key], target)))
        trace["stove_contact"].append(bool(e.check_contact(e.fixtures_dict[STOVE], target)))
        partners = set()
        for c in sim.data.contact[:sim.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if a in plate_geoms and b not in plate_geoms:
                partners.add(b)
            if b in plate_geoms and a not in plate_geoms:
                partners.add(a)
        trace["has_scene_support"].append(bool(partners - robot))
        trace["has_table_support"].append(table in partners)
        if step % 4 == 0 or step == fork or goal:
            rgb, _ = model_inputs(obs)
            trace["frames"].append(rgb)
            trace["frame_steps"].append(step)
            if step <= fork and step in reference_frames and not np.array_equal(rgb, reference_frames[step]):
                raise ValueError(f"J3 camera replay diverged at {step}.")
        if step == 400 or goal:
            break
        if step < fork:
            action = historical_actions[step]
        else:
            if (step - fork) % 10 == 0:
                rgb, state = model_inputs(obs)
                acquired = bool((trace["left_finger_contact"][-1] or trace["right_finger_contact"][-1])
                                and sim.data.body_xpos[body, 2] - start_height >= .03)
                if step == fork and (not acquired or trace["has_scene_support"][-1]):
                    raise ValueError("Expected a physically lifted plate with finger contact at fork.")
                if step == fork == 300 and not (trace["left_fingerpad_contact"][-1] and trace["right_fingerpad_contact"][-1]):
                    raise ValueError("The t300 comparison requires simultaneous contact on both physical pads.")
                request = dict(rgb=rgb, state=state, text=task["language"], mode="idm", release_schedule=True,
                               record_action_margin=True, seed=42, want_video=step in (fork, fork+20, fork+80))
                if policy == "PP":
                    request["video_refinement"] = {"profile":"paper_i2v"}
                if policy == "FT":
                    fields, _ = spatial_condition(env, task, rgb, acquired, "FT")
                    request.update(fields)
                conn.send(request)
                rep = conn.recv()
                if "error" in rep:
                    raise RuntimeError(rep["error"])
                if (rep["model_class"], rep["checkpoint_name"], rep["sigma_shift"]) != (
                    "FastWAMOptionalIDM", "libero_optional_idm_2cam224.pt", 1.):
                    raise ValueError("Unexpected checkpoint or shift.")
                audit = rep.get("guidance", {}).get("video_refinement", {})
                if policy != "native" and audit.get("profile") != request["video_refinement"]["profile"]:
                    raise ValueError("Server did not apply the requested video method.")
                chunk = np.asarray(rep["action"])
                if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
                    raise ValueError("Invalid executable action sequence.")
                trace["replan_steps"].append(step)
                trace["replan_rgb"].append(rgb)
                trace["replan_state"].append(state)
                trace["predicted_chunks"].append(chunk)
                trace["continuous_grip"].append(rep["continuous_grip"])
                trace["acquired"].append(acquired)
                trace["guidance_json"].append(json.dumps(audit))
                if request["want_video"]:
                    trace["prediction_steps"].append(step)
                    trace["predicted_videos"].append(rep["video"])
                print(policy, step, "held", acquired, flush=True)
            action = chunk[(step - fork) % 10]
        obs, _, done, _ = env.step(action)
        if done != bool(e._check_success()):
            raise ValueError("The simulator terminal flag disagrees with BDDL.")
        actions.append(np.asarray(action).copy())
    assert np.array_equal(actions[:fork], expected)
    result = {k: np.asarray(v) for k,v in trace.items()}
    result.update(actions=np.asarray(actions), initial_sim_state=initial_sim, fork_step=fork, prefix_policy="archived_J",
                  suffix_policy=policy, goal_instruction=task["language"], n_steps=len(actions), success=goal,
                  init_idx=3, noise_seed=42, model_class="FastWAMOptionalIDM", checkpoint_name=rep["checkpoint_name"],
                  sigma_shift=1., obj_names=np.asarray(names))
    return result


def verify_physics(env, init, trace):
    obs = restore(env, init)
    e = env.env
    sim = e.sim
    names = trace["obj_names"].tolist()
    bodies = [e.obj_body_id[n] for n in names]
    source_pos, source_goal, actions = trace["obj_pos"], trace["goal"], trace["actions"]
    reference = dict(zip(trace["frame_steps"],trace["frames"]))
    plate_names = set(e.objects_dict[PLATE].contact_geoms)
    first_support, first_step, final_support = [], None, []
    for i in range(len(actions)+1):
        if not np.array_equal(source_pos[i],sim.data.body_xpos[bodies]) or bool(e._check_success()) != source_goal[i]:
            raise ValueError(f"Independent full-reset physical replay failed at state {i}.")
        if i in reference and not np.array_equal(model_inputs(obs)[0], reference[i]):
            raise ValueError(f"Independent camera replay diverged at {i}.")
        if i >= int(trace["fork_step"]):
            contacts = set()
            for pair in sim.data.contact[:sim.data.ncon]:
                a,b = (sim.model.geom_id2name(j) or "" for j in (pair.geom1,pair.geom2))
                if a in plate_names and b not in plate_names:
                    contacts.add(b)
                if b in plate_names and a not in plate_names:
                    contacts.add(a)
            scene = sorted(k for k in contacts if not k.startswith(("gripper0_", "robot0_")))
            if scene and first_step is None:
                first_step, first_support = i, scene
            final_support = scene
        if i<len(actions):
            obs,_,_,_=env.step(actions[i])
    return dict(all_body_poses_every_state_exact=True, all_recorded_rgb_exact=True, all_official_goals_exact=True,
                controls_replayed=len(actions), frames_replayed=len(reference), first_postfork_scene_contact_step=first_step,
                first_scene_contact_geoms=first_support, final_support_geoms=final_support)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--verify", type=Path, help="Verify a saved full physical branch from reset instead of contacting a model.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int)
    p.add_argument("--policy", choices=("native","PP","FT"))
    p.add_argument("--fork", type=int, choices=(190,300), default=190)
    opts = p.parse_args()
    if not opts.verify and not all((opts.source,opts.port,opts.policy)):
        p.error("A native suffix run requires source, port and policy.")
    if opts.out.exists() or opts.out.is_symlink():
        raise FileExistsError(opts.out)
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    bddl = base / "bddl_files/libero_goal_task" / f"{TASK}.bddl"
    init = load_init_states(base / "init_files/libero_goal_task" / f"{TASK}.pruned_init")[3]
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    env = make_env(bddl)
    try:
        if opts.verify:
            with np.load(opts.verify, allow_pickle=False) as trace:
                report = verify_physics(env,init,trace)
            with opts.out.open("x") as stream:
                json.dump(report,stream,indent=2)
            return
        with np.load(opts.source, allow_pickle=False) as source, Client(("127.0.0.1", opts.port), authkey=b"imag") as conn:
            if str(source["arm"]) != "J" or int(source["init_idx"]) != 3 or int(source["n_steps"]) != 400:
                raise ValueError("Expected the original full J3 trajectory.")
            result = run(env, init, parse_bddl(bddl), source, conn, opts.policy, opts.fork)
        result["source_sha256"] = hashlib.sha256(opts.source.read_bytes()).hexdigest()
        publish_episode(opts.out, result)
        print(opts.out, result["success"], result["n_steps"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
