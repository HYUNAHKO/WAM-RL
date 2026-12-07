"""Same-observation causal control for released original FastWAM and Optional-IDM."""

import argparse
from hashlib import sha256
import json
from multiprocessing.connection import Client
from pathlib import Path
from time import monotonic

import numpy as np


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def make_current(init, prefix, step, bddl=None, states=None):
    from plate_stove_rollout import TASK, WAM_ROOT
    from collect_placement_preferences import model_inputs
    from lp_common import load_init_states, make_env, parse_bddl, restore
    from placement_video_geometry import spatial_condition
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    bddl = bddl or base / "bddl_files/libero_goal_task" / f"{TASK}.bddl"
    states = states or base / "init_files/libero_goal_task" / f"{TASK}.pruned_init"
    task = parse_bddl(bddl)
    env = make_env(bddl)
    try:
        obs = restore(env, load_init_states(states)[init])
        e = env.env
        object_name = task["goal"][0][1]
        body = e.obj_body_id[object_name]
        initial_height = float(e.sim.data.body_xpos[body, 2])
        if step:
            with np.load(prefix, allow_pickle=False) as archive:
                controls = archive["actions"][:step]
                if len(controls) != step:
                    raise ValueError("The source trajectory ends before the requested observation.")
                for control in controls:
                    obs, _, _, _ = env.step(control)
                if "plate_xyz" in archive and object_name == "plate_1":
                    archived = archive["plate_xyz"][step]
                else:
                    names = archive["obj_names"].tolist()
                    archived = archive["obj_pos"][step, names.index(object_name)]
                if not np.allclose(e.sim.data.body_xpos[body], archived, atol=1e-7, rtol=0):
                    raise ValueError("Physical prefix did not match its source archive.")
        fingers = e.robots[0].gripper.important_geoms
        touch = any(e.check_contact(fingers[k], e.objects_dict[object_name]) for k in ("left_finger", "right_finger"))
        acquired = touch and e.sim.data.body_xpos[body, 2] - initial_height >= .03
        rgb, state = model_inputs(obs)
        fields, geometry = spatial_condition(env, task, rgb, acquired, "TSA")
        return rgb, state, fields["video_refinement"], geometry
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--kind", choices=["original","optional-idm"], required=True)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--init", type=int, default=3)
    p.add_argument("--bddl", type=Path)
    p.add_argument("--states", type=Path)
    p.add_argument("--reuse-reference", type=Path,
                   help="Reuse a measured identity run only after matching the current RGB, proprio and geometry.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profiles", nargs="+", default=["native","identity","paper_i2v"])
    a = p.parse_args()
    if bool(a.bddl) != bool(a.states) or (a.step and a.prefix is None) or a.step < 0:
        p.error("Supply BDDL and states together, and a physical prefix for a nonzero step.")
    if a.out.is_symlink() or a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    rgb, state, temporal, geometry = make_current(a.init, a.prefix, a.step, a.bddl, a.states)
    roi = {k: temporal[k] for k in ("target_mask", "hand_mask")}
    target, dest = geometry["target_uv"], geometry["destination_uv"]
    payload = dict(rgb=rgb,state=state,text=geometry["language"],seed=42,
                   mode="original" if a.kind=="original" else "idm",release_schedule=True,want_video=True,
                   record_action_margin=True)
    results, arrays = {}, {"rgb":rgb,"proprio":state,**roi}
    if a.reuse_reference:
        cached = json.loads((a.reuse_reference / "comparison.json").read_text())
        if (cached["observation_sha256"], cached["proprio_sha256"], cached["geometry"],
            cached["init"], cached["step"]) != (digest(rgb), digest(state), geometry, a.init, a.step):
            raise ValueError("Cached observation or geometry differs from this replay.")
        baseline = cached["profiles"]["identity"]
        expected_checkpoint = "libero_uncond_2cam224.pt" if a.kind == "original" else "libero_optional_idm_2cam224.pt"
        if baseline["checkpoint"] != expected_checkpoint or baseline["metadata"]["video_refinement"]["extra_video_nfe"]:
            raise ValueError("Cached reference must be the native identity path of the chosen checkpoint.")
        with np.load(a.reuse_reference / "actual.npz", allow_pickle=False) as ref:
            arrays.update({k: ref[k] for k in ref.files if k.startswith("identity_")})
        if digest(arrays["identity_action"]) != baseline["action_sha256"] or digest(arrays["identity_video"]) != baseline["video_sha256"]:
            raise ValueError("Cached reference checksums do not match its recorded tensors.")
        results["identity"] = baseline
    conn = Client(("127.0.0.1",a.port),authkey=b"imag")
    try:
        for name in a.profiles:
            req = dict(payload)
            if name != "native":
                if name == "trajectory_noise":
                    from video_trajectory_noise import make_trajectory_spec
                    req["video_refinement"] = make_trajectory_spec(roi["target_mask"],roi["hand_mask"],target,dest,geometry["acquired"])
                elif name in ("temporal_roi", "temporal_roi_zero"):
                    req["video_refinement"] = {**temporal, "gain": 0. if name.endswith("_zero") else 2.}
                else:
                    req["video_refinement"] = dict(profile=name.split("-")[0])
                if name=="object_motion":
                    req["video_refinement"].update(target_mask=roi["target_mask"],target_uv=target,input_rgb=rgb)
                if "-bridge" in name:
                    req["base_video_bridge"] = dict(roi, zero=name.endswith("zero"))
            start = monotonic()
            conn.send(req)
            rep=conn.recv()
            if "error" in rep: raise RuntimeError(rep["error"])
            expected = ("FastWAM", "libero_uncond_2cam224.pt", 5.) if a.kind=="original" else (
                "FastWAMOptionalIDM", "libero_optional_idm_2cam224.pt", 1.)
            observed = (rep["model_class"],rep["checkpoint_name"],float(rep["sigma_shift"]))
            if rep.get("model_kind") != a.kind or observed != expected:
                raise RuntimeError(f"Unexpected model release or inference scheduler: {observed}.")
            audit=rep.get("guidance",{})
            if name!="native" and "video_refinement" not in audit:
                raise RuntimeError("Server did not apply requested video profile.")
            if "-bridge" in name and "original_forecast_bridge" not in audit:
                raise RuntimeError("Server lacks the requested bridge handler.")
            act=rep["action"]; arrays[name+"_action"]=act
            video=rep.get("video")
            if video is not None: arrays[name+"_video"]=video
            if "joint_action_comparator" in rep: arrays[name+"_joint_action"]=rep["joint_action_comparator"]
            if "continuous_grip" in rep: arrays[name+"_continuous_grip"]=rep["continuous_grip"]
            results[name]=dict(action_sha256=digest(act),video_sha256=digest(video) if video is not None else None,
                               closed_first10=int((act[:10,-1]>0).sum()),metadata=audit,model=rep["model_class"],
                               checkpoint=rep["checkpoint_name"],shift=rep["sigma_shift"],
                               request_wall_seconds_including_queue=monotonic()-start)
            if name != a.profiles[0] or a.reuse_reference:
                comp="identity" if name!="identity" and "identity_action" in arrays else a.profiles[0]
                previous=arrays[comp+"_action"]
                results[name].update(compare=comp, native_all32_equal=np.array_equal(previous,act),
                    first10_xyz_max_abs=float(np.abs(act[:10,:3]-previous[:10,:3]).max()),
                    all32_max_abs=float(np.abs(act-previous).max()))
                if comp+"_video" in arrays and video is not None:
                    difference=np.abs(video.astype(float)-arrays[comp+"_video"].astype(float))
                    results[name]["framewise_mae255"]=difference.mean(axis=(1,2,3)).tolist()
                    for key, mask in roi.items():
                        if mask.any():
                            results[name][key+"_mae255_at_observed_pixels"]=difference[:,:,:224][:,mask].mean(axis=(1,2)).tolist()
            print(name,results[name]["action_sha256"],results[name].get("all32_max_abs"),flush=True)
    finally:
        conn.close()
        with (a.out/"actual.npz").open("xb") as f: np.savez_compressed(f,**arrays)
        with (a.out/"comparison.json").open("x") as f:
            json.dump(dict(init=a.init,step=a.step,geometry=geometry,observation_sha256=digest(rgb),proprio_sha256=digest(state),
                           target_mask_pixels=int(roi["target_mask"].sum()),gripper_mask_pixels=int(roi["hand_mask"].sum()),profiles=results),f,indent=2)


if __name__=="__main__":
    main()
