"""Recover original B previews missing after B and C executed different actions.

Replays B's recorded executable commands. Newly inferred actions are checked
against the original 32-step chunks, then discarded. No new policy is evaluated.
"""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np


def replay(folder, init, port, dest):
    from imag_rollout import quat2axisangle
    from lp_common import (WAM_ROOT, load_init_states, make_env, raw_to_model_image,
                           raw_to_model_labels, restore, segmentation_labels)
    from plate_stove_rollout import INSTRUCTION, PLATE, TASK, publish_episode

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    name=f"init{init:02d}.npz"
    with np.load(folder/"B"/name,allow_pickle=False) as b,np.load(folder/"C"/name,allow_pickle=False) as c:
        executed=b["actions"]
        common=min(len(executed),len(c["actions"]))
        divergent=np.flatnonzero((executed[:common]!=c["actions"][:common]).any(1))
        first=int(divergent[0]) if len(divergent) else common
        queries=np.flatnonzero(b["replan_steps"]>first)
        if not len(queries):
            print(f"init {init} already covered by identical-trajectory C previews",flush=True)
            return
        stored_steps=b["frame_steps"]; stored_frames=b["frames"]; chunks=b["predicted_chunks"]
        planning_steps=b["replan_steps"]
        terms=[json.loads(value) for value in b["guidance_json"]]
        expected_positions=b["plate_xyz"]
    query_step={int(planning_steps[q]):q for q in queries}
    frame_indices={int(t):i for i,t in enumerate(stored_steps)}
    base=Path(WAM_ROOT)/"data/libero_pro/root"
    stem=Path("libero_goal_task")/TASK
    states=load_init_states(base/"init_files"/stem.with_suffix(".pruned_init"))
    env=make_env(base/"bddl_files"/stem.with_suffix(".bddl"))
    conn=Client(("127.0.0.1",port),authkey=b"imag")
    selected={key:[] for key in ("steps","rgb","masks","plate_uv","predicted_agentview")}
    try:
        obs=restore(env,states[init])
        body=env.env.obj_body_id[PLATE]
        for step in range(max(query_step)+1):
            if not np.allclose(env.env.sim.data.body_xpos[body],expected_positions[step],rtol=0,atol=1e-12):
                raise RuntimeError(f"Physical B replay at init {init}, step {step} diverged from recorded plate coordinates")
            if step in frame_indices or step in query_step:
                rgb=np.concatenate([raw_to_model_image(obs[k]) for k in ("agentview_image","robot0_eye_in_hand_image")],axis=1)
                if step in frame_indices and not np.array_equal(rgb,stored_frames[frame_indices[step]]):
                    raise RuntimeError(f"Physical B replay at init {init}, step {step} diverged from recorded images")
            if step in query_step:
                q=query_step[step]
                info=terms[q]
                labels,owners=segmentation_labels(env)
                mask=raw_to_model_labels(labels)==owners.index(PLATE)
                state=np.concatenate((obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"]),obs["robot0_gripper_qpos"])).astype(np.float32)
                conn.send(dict(rgb=rgb,state=state,text=INSTRUCTION,mode="idm",seed=42,want_video=True,
                               local_guidance=dict(arm="B",plate_uv=info["plate_uv"],stove_uv=info["stove_uv"])))
                rep=conn.recv()
                if not np.array_equal(rep["action"],chunks[q]):
                    raise RuntimeError(f"Init {init}, step {step}: regenerated B action differs from recorded chunk")
                for key,value in (("steps",step),("rgb",rgb[:,:224]),("masks",mask),("plate_uv",info["plate_uv"]),
                                  ("predicted_agentview",rep["video"][:,:,:224])):
                    selected[key].append(value)
            if step<max(query_step):
                obs,_,_,_=env.step(executed[step])
    finally:
        conn.close()
        env.close()
    publish_episode(dest,{k:np.asarray(v) for k,v in selected.items()})
    print(f"init {init}: {len(queries)} recovered B previews verified against the original action chunks; {dest}",flush=True)


def summarize_diagnostics(records):
    from local_guidance import cell,motion_centers

    accepted=[]
    crossed=[]
    color=[]
    consensus=[]
    features=[]
    actual=[]
    errors=[]
    baseline_changes=stable_changes=0
    for track,current,following in records:
        raw=motion_centers(track,current)
        stable=motion_centers(track,current,2.)
        baseline_changes+=int(any(cell(p)!=cell(current) for p in raw))
        stable_changes+=int(any(cell(p)!=cell(current) for p in stable))
        for slot,window in enumerate((range(1,5),range(5,9)),1):
            if sum(track["accepted"][i] for i in window)>=3:
                displacement=float(np.linalg.norm(np.asarray(raw[slot])-current))
                accepted.append(displacement)
                if cell(raw[slot])!=cell(current):
                    crossed.append(displacement)
        for j in range(1,9):
            if track["accepted"][j]:
                color.append(track["color_agreement"][j])
                consensus.append(track["inlier_fraction"][j])
                features.append(track["retained_points"][j])
        if following is not None and current is not None:
            actual.append(float(np.linalg.norm(np.asarray(following)-current)))
            if track["accepted"][2] and track["accepted"][3]:
                pred=(np.asarray(track["frame_uv"][2])+track["frame_uv"][3])*.5
                errors.append(float(np.linalg.norm(pred-following)))
    def stats(a):
        return dict(n=len(a),median=float(np.median(a)),maximum=float(np.max(a)),minimum=float(np.min(a))) if a else dict(n=0)
    return dict(plans=len(records),plans_switching_cell_without_threshold=baseline_changes,
                plans_switching_cell_with_2px_threshold=stable_changes,accepted_slots=stats(accepted),
                accepted_slots_at_least_2px=int(sum(v>=2. for v in accepted)),crossed_cell_displacements_px=stats(crossed),
                accepted_frame_color_agreement=stats(color),accepted_frame_inliers_fraction_of_initial_features=stats(consensus),
                accepted_frame_retained_features=stats(features),physical_next_replan_motion_px=stats(actual),
                physical_next_replans_moving_at_least_2px=int(sum(v>=2 for v in actual)),forecast_at_next_replan_error_px=stats(errors))


def audit(rollouts,archives,dest):
    from local_guidance import track_plate

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    b_records=[]; c_records=[]
    reused=regenerated=0
    per_init=[]
    for cp in sorted((rollouts/"C").glob("init*.npz")):
        with np.load(cp,allow_pickle=False) as c,np.load(rollouts/"B"/cp.name,allow_pickle=False) as b:
            init=int(b["init_idx"]); bs=b["replan_steps"]; cs=c["replan_steps"]
            ba=b["actions"]; ca=c["actions"]; common=min(len(ba),len(ca))
            divergent=np.flatnonzero((ba[:common]!=ca[:common]).any(1))
            first=int(divergent[0]) if len(divergent) else common
            bp=[json.loads(x) for x in b["guidance_json"]]; cp_plans=[json.loads(x) for x in c["guidance_json"]]
            if not np.array_equal(b["frames"][0],c["frames"][0]) or not np.array_equal(b["obj_pos"][0],c["obj_pos"][0]):
                raise ValueError("B/C initial physical observations differ")
        track_by_step={int(s):p["tracking"] for s,p in zip(cs,cp_plans)}
        for i,p in enumerate(cp_plans):
            following=cp_plans[i+1]["plate_uv"] if i+1<len(cp_plans) else None
            c_records.append((p["tracking"],p["plate_uv"],following))
        requested=[int(s) for s in bs if s>first]
        originals={}
        if requested:
            with np.load(archives/f"original_B_preview_init{init:02d}.npz",allow_pickle=False) as o:
                if requested!=o["steps"].tolist():
                    raise ValueError("Saved original B preview steps differ from the required range.")
                for step,rgb,mask,uv,vid in zip(o["steps"],o["rgb"],o["masks"],o["plate_uv"],o["predicted_agentview"]):
                    originals[int(step)]=track_plate(rgb,mask,uv.tolist(),vid)
        per_init.append(dict(init=init,B_plans=len(bs),C_plans=len(cs),B_regenerated=len(originals),
                             B_carried_from_C_on_identical_action_prefix=len(bs)-len(originals),
                             first_diverging_action_index=first if len(divergent) else None))
        for i,(s,p) in enumerate(zip(bs,bp)):
            if int(s) in originals:
                trace=originals[int(s)]; regenerated+=1
            else:
                trace=track_by_step[int(s)]; reused+=1
            following=bp[i+1]["plate_uv"] if i+1<len(bp) else None
            b_records.append((trace,p["plate_uv"],following))
    if not c_records:
        raise ValueError("Missing completed C rollouts")
    result=dict(diagnostic="2px minimum reliable per-latent median plate displacement; no new policy actions executed",
                B=summarize_diagnostics(b_records),C_pilot=summarize_diagnostics(c_records),per_initial_state=per_init,
                original_B_reused_matching_C_pilot=reused,original_B_regenerated_and_action_verified=regenerated,
                units="All displacements and threshold in 224x224 external image pixels. accepted_slots summarizes median tracked displacement per reliable slot. Consensus measures are empirical checks, not calibrated uncertainty bounds.",
                scope="B distinct from C-trajectory B-conditioned pilots. After the first different action, replay only the recorded B commands; regenerate and byte-compare original B action chunks; discard the new actions. Diagnostic threshold changes no reported outcomes.")
    with dest.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write("\n")
    print(json.dumps({key:result[key]["plans_switching_cell_with_2px_threshold"] for key in ("B","C_pilot")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts",type=Path)
    parser.add_argument("--init",type=int)
    parser.add_argument("--port",type=int)
    parser.add_argument("--audit",type=Path,metavar="PREVIEW_ARCHIVES",
                        help="Analyze original B and C paths after collecting any missing original B previews.")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    if args.audit:
        audit(args.rollouts,args.audit,args.out)
    else:
        if args.init is None or args.port is None:
            parser.error("Recovering previews requires --port and --init.")
        replay(args.rollouts,args.init,args.port,args.out)
