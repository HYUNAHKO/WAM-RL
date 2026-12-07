"""Evaluate intact and localized Optional-IDM on the modified wine-bottle-on-plate task."""

import argparse
import hashlib
import json
from collections import defaultdict
from multiprocessing.connection import Client
from pathlib import Path
from time import monotonic

import numpy as np

from imag_rollout import quat2axisangle
from lp_common import (
    WAM_ROOT,
    camera_params,
    load_init_states,
    make_env,
    parse_bddl,
    project_world_to_model,
    raw_to_model_image,
    restore,
)
from plate_stove_rollout import publish_episode


STEM = Path("libero_goal_task/put_the_bowl_on_the_plate")
BOTTLE = "wine_bottle_1"
PLATE = "plate_1"
INSTRUCTION = "Put the wine bottle on the plate"
ASSETS = {
    "bddl_files": (".bddl", "f00c9a34c2af8e88a4819acc215e410abe9176484ebedf35bd13c99b52bcc560"),
    "init_files": (".pruned_init", "4a236e9601a35f9dc46f4abd7471d047c411a53288950a8c5af4d597b531c6d6"),
}


def load_scene(root):
    paths = {}
    for key, (suffix, digest) in ASSETS.items():
        path = root / key / STEM.with_suffix(suffix)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected LIBERO-Pro file at {path}")
        paths[key] = path
    task = parse_bddl(paths["bddl_files"])
    if task["language"].casefold() != INSTRUCTION.casefold() or task["goal"] != [["on", BOTTLE, PLATE]]:
        raise ValueError(f"Unexpected modified task: {task}")
    return make_env(paths["bddl_files"]), load_init_states(paths["init_files"])


def bottle_contact_partners(core, object_ids):
    """Current MuJoCo collision partners, excluding contacts among the bottle's own geoms."""
    sim = core.sim
    out = set()
    for contact in sim.data.contact[:sim.data.ncon]:
        a, b = int(contact.geom1), int(contact.geom2)
        if (a in object_ids) != (b in object_ids):
            other_id = b if a in object_ids else a
            out.add(sim.model.geom_id2name(other_id) or f"unnamed_geom_{other_id}")
    return sorted(out)


def episode(env, initial, init_id, arm, conn, limit=400):
    start = monotonic()
    obs = restore(env, initial)
    e = env.env
    names = list(e.obj_body_id)
    ids = [e.obj_body_id[name] for name in names]
    bottle = e.objects_dict[BOTTLE]
    plate = e.objects_dict[PLATE]
    geoms = e.robots[0].gripper.important_geoms
    data = defaultdict(list)
    actions = []
    with_goal = arm in ("goal", "direct_goal", "palm_goal")
    if with_goal:
        from wine_plate_goal_guidance import choose, destination_fields, native_cost, other_contacts

        bottle_geoms = {e.sim.model.geom_name2id(name) for name in bottle.contact_geoms}
        hand_geoms = {
            e.sim.model.geom_name2id(name)
            for side in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad")
            for name in geoms[side]
        }
        pad_ids = [e.sim.model.geom_name2id(geoms[key][0]) for key in ("left_fingerpad", "right_fingerpad")]

    def state():
        xyz = e.sim.data.body_xpos[ids].copy()
        b, p = xyz[names.index(BOTTLE)], xyz[names.index(PLATE)]
        touch = bool(e.check_contact(bottle, plate))
        goal = bool(e._check_success())
        explicit = p[2] <= b[2] and touch and np.linalg.norm((p - b)[:2]) < 0.03
        if goal != explicit:
            raise ValueError("Modified On predicate disagrees with contact and object positions.")
        data["obj_pos"].append(xyz)
        data["bottle_plate_contact"].append(touch)
        data["goal"].append(goal)
        if arm == "palm_goal":
            partners = bottle_contact_partners(e, bottle_geoms)
            data["bottle_contact_partners_json"].append(json.dumps(partners))
            data["bottle_scene_contact"].append(
                any(not name.startswith(("robot0_", "gripper0_")) for name in partners)
            )
        for side in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad"):
            data[side + "_contact"].append(bool(e.check_contact(geoms[side], bottle)))

    def rgb():
        return np.concatenate(
            [raw_to_model_image(obs[name]) for name in ("agentview_image", "robot0_eye_in_hand_image")],
            axis=1,
        )

    state()
    data["frames"].append(rgb())
    data["frame_steps"].append(0)
    while len(actions) < limit and not data["goal"][-1]:
        step = len(actions)
        p = data["obj_pos"][-1][names.index(BOTTLE)]
        u, v, _, _ = project_world_to_model(camera_params(e.sim), p)
        uv = [float(np.clip(u[0], 0, 223)), float(np.clip(v[0], 0, 223))]
        proprio = np.concatenate(
            [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
        ).astype(np.float32)
        req = dict(rgb=rgb(), state=proprio, text=INSTRUCTION, mode="idm", seed=42)
        if arm == "local":
            req["inject"] = dict(words="wine bottle", amp=2, spatial=3, uv=uv, radius=1)
        use_goal = False
        if with_goal:
            initial_z = data["obj_pos"][0][names.index(BOTTLE), 2]
            hand_touch = any(
                data[side + "_contact"][-1]
                for side in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad")
            )
            external_contact = (
                data["bottle_scene_contact"][-1]
                if arm == "palm_goal"
                else other_contacts(e, bottle_geoms, hand_geoms)
            )
            use_goal = hand_touch and p[2] - initial_z >= 0.03 and not external_contact
        if use_goal:
            target = data["obj_pos"][-1][names.index(PLATE)]
            pads = e.sim.data.geom_xpos[pad_ids]
            if arm in ("direct_goal", "palm_goal"):
                fields, actor = destination_fields(e, p, target, pads)
                terms = [{"word": key, "field": field} for key, field in fields.items()]
                conn.send(dict(req, inject={"terms": terms}, action_video_field=actor))
                reply = conn.recv()
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                diagnostic = {
                    "selected": "destination",
                    "candidates": {"destination": native_cost(reply["action"], p, target, initial_z)},
                }
            else:
                reply, diagnostic = choose(conn, req, e, p, target, pads, initial_z)
        else:
            conn.send(req)
            reply = conn.recv()
            diagnostic = {"selected": "default", "candidates": {}}
        if with_goal:
            data["goal_guidance_json"].append(json.dumps(diagnostic))
        if "error" in reply:
            raise RuntimeError(reply["error"])
        chunk = np.asarray(reply["action"])
        if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
            raise ValueError("Expected 32 seven-dimensional native IDM actions.")
        data["predicted_chunks"].append(chunk)
        data["replan_steps"].append(step)
        data["bottle_uv"].append(uv)
        for action in chunk[: min(10, limit - step)]:
            obs, _, done, _ = env.step(action)
            actions.append(action.copy())
            state()
            if bool(done) != data["goal"][-1]:
                raise RuntimeError("Environment termination disagrees with the official goal.")
            if len(actions) % 4 == 0 or done or len(actions) == limit:
                data["frames"].append(rgb())
                data["frame_steps"].append(len(actions))
            if done:
                break
    n = len(actions)
    out = {k: np.asarray(v) for k, v in data.items()}
    out.update(
        arm=arm,
        init_idx=init_id,
        instruction=INSTRUCTION,
        action_infer_mode="idm",
        seed=42,
        obj_names=np.array(names),
        n_steps=n,
        success=bool(data["goal"][-1]),
        actions=np.asarray(actions),
        elapsed_seconds=monotonic() - start,
        control_freq_hz=float(e.control_freq),
        max_steps=limit,
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inits", type=int, nargs="+", required=True)
    ap.add_argument("--arms", choices=("plain", "local", "goal", "direct_goal", "palm_goal"), nargs="+", required=True)
    args = ap.parse_args()
    env, states = load_scene(Path(WAM_ROOT) / "data/libero_pro/root")
    try:
        with Client(("127.0.0.1", args.port), authkey=b"imag") as conn:
            for i in args.inits:
                for a in args.arms:
                    dest = args.out / a / f"init{i:02d}.npz"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() or dest.is_symlink():
                        raise FileExistsError(dest)
                    completed = episode(env, states[i], i, a, conn)
                    publish_episode(dest, completed)
                    print(a, i, completed["n_steps"], completed["success"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
