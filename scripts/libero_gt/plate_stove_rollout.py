"""Run released FastWAM policies in the modified LIBERO-Pro plate-on-stove task."""
import argparse
import json
import os
from collections import defaultdict
from multiprocessing.connection import Client
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np

from imag_rollout import quat2axisangle
from lp_common import (WAM_ROOT, camera_params, load_init_states, make_env, project_world_to_model,
                       raw_to_model_image, raw_to_model_labels, restore, segmentation_labels)


TASK = "put_the_bowl_on_the_stove"
INSTRUCTION = "Put the plate on the stove"
SITE = "flat_stove_1_cook_region"
PLATE = "plate_1"
BOWL = "akita_black_bowl_1"
STOVE = "flat_stove_1"
RELEASE_VIDEO = {"PP": "paper_i2v", "PP0": "identity", "DENSE": "dense_ode", "PPROI": "object_motion", "FT": "trajectory_noise", "BPP": "paper_i2v"}
RELEASE_ARMS = ("BASE", "IDM", *RELEASE_VIDEO)
STATIC_PLATE_BIASES = {"W": (2, 3), "S": (5, 6)}
POLICY_ARMS = ("A", "B", "C", "W", "S", "P", "R", "H", "G", "KG", "KR", "J", "T", "E", "U", "V", "Z", "D", "Q", "F", "L", *RELEASE_ARMS)


def run_episode(env, state, arm, init, conn, limit=400, record_predictions=False, model_kind='optional-idm'):
    if ((arm in ('BASE', 'BPP') and model_kind != 'original') or
            (model_kind == 'original' and arm not in ('BASE', 'PP', 'PP0', 'BPP', 'FT'))):
        raise ValueError(f'Policy {arm} is incompatible with model {model_kind}.')
    mode = 'original' if model_kind == 'original' else 'idm'
    clock = monotonic()
    obs = restore(env, state)
    e = env.env
    names = list(e.obj_body_id)
    bodies = [e.obj_body_id[name] for name in names]
    sim = e.sim
    initial_sim_state = np.asarray(sim.get_state().flatten(), dtype=np.float64).copy()
    site = sim.model.site_name2id(SITE)
    plate = e.objects_dict[PLATE]
    fingers = e.robots[0].gripper.important_geoms
    plate_id = e.obj_body_id[PLATE]
    plate_geoms = {sim.model.geom_name2id(name) for name in plate.contact_geoms}
    finger_geoms = {sim.model.geom_name2id(name) for side in ('left_finger', 'right_finger', 'left_fingerpad', 'right_fingerpad') for name in fingers[side]}
    pad_ids = [sim.model.geom_name2id(fingers[side][0]) for side in ('left_fingerpad', 'right_fingerpad')]
    robot_geoms = {i for i in range(sim.model.ngeom) if (sim.model.geom_id2name(i) or '').startswith(('robot0_', 'gripper0_'))}
    table_id = sim.model.geom_name2id('table_collision')
    data = defaultdict(list)
    actions = []
    previous_phase = None
    action_mask_verified = False
    step = 0
    success = False

    def record_state():
        data['obj_pos'].append(sim.data.body_xpos[bodies].copy())
        data['eef_xyz'].append(sim.data.site_xpos[e.robots[0].eef_site_id].copy())
        data['stove_site_xyz'].append(sim.data.site_xpos[site].copy())
        data['left_contact'].append(bool(e.check_contact(fingers['left_finger'], plate)))
        data['right_contact'].append(bool(e.check_contact(fingers['right_finger'], plate)))
        data['left_pad_contact'].append(bool(e.check_contact(fingers['left_fingerpad'], plate)))
        data['right_pad_contact'].append(bool(e.check_contact(fingers['right_fingerpad'], plate)))
        data['stove_contact'].append(bool(e.check_contact(e.fixtures_dict[STOVE], plate)))
        data['goal'].append(bool(e._check_success()))
        partners = set()
        for contact in sim.data.contact[:sim.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first in plate_geoms and second not in plate_geoms:
                partners.add(second)
            elif second in plate_geoms and first not in plate_geoms:
                partners.add(first)
        pads = sim.data.geom_xpos[pad_ids].copy()
        data['plate_table_contact'].append(table_id in partners)
        data['plate_has_nonfinger_support'].append(bool(partners - finger_geoms))
        data['plate_has_scene_support'].append(bool(partners - robot_geoms - finger_geoms))
        data['pad_xyz'].append(pads)
        data['pad_span_m'].append(np.linalg.norm(pads[0] - pads[1]))
        data['midpad_plate_distance_m'].append(np.linalg.norm(pads.mean(axis=0) - sim.data.body_xpos[plate_id]))
        data['plate_quat_wxyz'].append(sim.data.body_xquat[plate_id].copy())
        data['plate_normal_xyz'].append(sim.data.body_xmat[plate_id].reshape(3, 3)[:, 2].copy())

    def cameras():
        return np.concatenate([raw_to_model_image(obs[name]) for name in ('agentview_image', 'robot0_eye_in_hand_image')], axis=1)

    def record_frame():
        data['frames'].append(cameras())
        data['frame_steps'].append(step)

    record_state()
    record_frame()
    while step < limit and not success:
        cam = camera_params(sim)
        def uv(xyz):
            u, v, _, _ = project_world_to_model(cam, xyz)
            return [float(u[0]), float(v[0])]

        plate_uv = uv(sim.data.body_xpos[e.obj_body_id[PLATE]])
        stove_uv = uv(sim.data.site_xpos[site])
        proprio = np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos'])).astype(np.float32)
        request = dict(rgb=cameras(), state=proprio, text=INSTRUCTION, mode=mode, seed=42)
        info = dict(arm=arm, plate_uv=plate_uv, stove_uv=stove_uv)
        policy = arm
        if arm == 'G':
            touched = any(data['left_contact']) or any(data['right_contact'])
            policy = 'R' if touched else 'W'
        if arm in RELEASE_ARMS:
            request['release_schedule'] = True
            if arm in RELEASE_VIDEO:
                request['video_refinement'] = {'profile': RELEASE_VIDEO[arm]}
                if arm in ('FT', 'BPP', 'PPROI'):
                    labels, owners = segmentation_labels(env)
                    labels = raw_to_model_labels(labels)
                    target = labels == owners.index(PLATE)
                    from video_trajectory_noise import current_gripper_mask
                    hand = current_gripper_mask(env)
                    if arm == 'FT':
                        from video_trajectory_noise import make_trajectory_spec
                        acquired = (data['left_contact'][-1] or data['right_contact'][-1]) and (
                            data['obj_pos'][-1][names.index(PLATE), 2] - data['obj_pos'][0][names.index(PLATE), 2] >= 0.03)
                        request['video_refinement'] = make_trajectory_spec(target, hand, plate_uv, stove_uv, acquired)
                    elif arm == 'PPROI':
                        request['video_refinement'].update(target_mask=target, target_uv=plate_uv, input_rgb=request['rgb'])
                    else:
                        request['base_video_bridge'] = {'target_mask': target, 'hand_mask': hand, 'zero': False}
                info.update(phase=arm)
            else:
                info.update(phase='native')
            data['replan_state'].append(proprio.copy())
            data['replan_rgb'].append(request['rgb'])
        elif arm == 'L':
            from lift_rescue_guidance import make_l_request
            request, info = make_l_request(request, env, data, names, step, plate_uv, stove_uv)
        elif arm == 'F':
            from tilt_grasp_guidance import make_f_request
            request, info = make_f_request(request, env, data, names, step, plate_uv, stove_uv)
        elif arm == 'D':
            from dual_pad_guidance import make_dual_pad_request
            request, info = make_dual_pad_request(request, env, data, names, step, plate_uv, stove_uv)
        elif arm == 'E':
            from transport_plate_selector import make_e_request
            request, info = make_e_request(request, env, data, names, step, plate_uv, stove_uv)
        elif arm in ('J', 'T', 'U', 'V', 'Z', 'Q'):
            from action_video_guidance import make_j_request
            request, info = make_j_request(request, env, data, names, step, plate_uv, stove_uv)
        elif arm in ('KG', 'KR'):
            from adaptive_plate_pickup import make_pickup_request
            request, info = make_pickup_request(request, env, data, names, step, arm, plate_uv, stove_uv)
        elif policy in STATIC_PLATE_BIASES:
            global_bias, spatial = STATIC_PLATE_BIASES[policy]
            request['inject'] = dict(words='plate', amp=global_bias, spatial=spatial, uv=plate_uv, radius=1)
            info.update(global_amp=global_bias, spatial=spatial, phase='reach', model_passes=1)
        elif policy in ('A', 'B', 'C'):
            if policy == 'C':
                labels, owners = segmentation_labels(env)
                info['plate_mask'] = raw_to_model_labels(labels) == owners.index(PLATE)
            request['local_guidance'] = info
        else:
            from adaptive_plate_guidance import make_simulator_guidance
            profile = 'R' if policy == 'H' else policy
            request['local_guidance'] = make_simulator_guidance(env, data, names, profile, step, plate_uv, stove_uv, previous_phase)
            info = request['local_guidance']
        current_phase = info.get('phase', 'reach')
        want = record_predictions and (mode == 'idm' or arm in RELEASE_VIDEO) and (step in (0, 20, 40, 60, 100, 200, 300, 390) or current_phase != previous_phase)
        request['want_video'] = want
        previous_phase = current_phase
        if arm == 'L':
            from lift_rescue_guidance import run_l
            audit = 'action_video_field' in request and not action_mask_verified
            rep = run_l(request, conn, env, data, names, step, first_probe=audit)
            if audit:
                action_mask_verified = True
        elif arm == 'F':
            from tilt_grasp_guidance import run_f
            rep = run_f(request, conn, env, data, names, step)
        elif arm == 'D':
            from dual_pad_guidance import run_dual_pad
            rep = run_dual_pad(request, conn, env, data, names, step)
        elif arm in ('J', 'T', 'E', 'U', 'V', 'Z', 'Q'):
            from action_video_guidance import run_j
            audit = 'action_video_field' in request and not action_mask_verified
            if arm == 'Q':
                from query_attention_search import run_basis_control
                rep = run_basis_control(request, conn, env, data, names, step, first_probe=audit)
            elif arm == 'Z':
                from adaptive_transport_bank import run_z
                rep = run_z(request, conn, env, data, names, step, first_probe=audit)
            elif arm in ('U', 'V'):
                from adaptive_transport_bank import run_u, run_v
                search = run_u if arm == 'U' else run_v
                rep = search(request, conn, env, data, names, step, first_probe=audit)
            elif arm in ('T', 'E'):
                from transport_plate_selector import run_t
                rep = run_t(request, conn, env, data, names, step, first_probe=audit)
            else:
                rep = run_j(request, conn, first_probe=audit)
            if audit:
                action_mask_verified = True
        elif arm == 'H':
            from adaptive_plate_selector import select_idm_candidate
            rep = select_idm_candidate(request, conn, env, data, names, step)
        else:
            conn.send(request)
            rep = conn.recv()
        if 'error' in rep:
            raise RuntimeError(rep['error'])
        if arm in RELEASE_ARMS and rep.get('model_kind') != model_kind:
            raise RuntimeError('The model server did not confirm the requested release.')
        if arm in RELEASE_VIDEO and 'video_refinement' not in rep.get('guidance', {}):
            raise RuntimeError('The service did not confirm the requested physical video refinement path.')
        if arm == 'BPP' and 'original_forecast_bridge' not in rep.get('guidance', {}):
            raise RuntimeError('The service did not confirm the original-checkpoint forecast bridge.')
        if want:
            video = np.asarray(rep['video'])
            if video.shape != (9, 224, 448, 3) or video.dtype != np.uint8:
                raise ValueError('Optional-IDM returned an unexpected decoded video.')
            data['prediction_steps'].append(step)
            data['predicted_videos'].append(video)
            if 'guidance_fields' in rep:
                for word in ('plate', 'stove'):
                    field = np.asarray(rep['guidance_fields'][word])
                    if field.shape != (3, 7, 14) or not np.isfinite(field).all():
                        raise ValueError('Invalid applied attention bias field.')
                    data['prediction_'+word+'_logit_bias'].append(field)
        chunk = np.asarray(rep['action'])
        if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
            raise ValueError('Expected 32 finite, executable 7D model actions.')
        metadata = rep.get('guidance', info)
        if arm in ('J', 'T', 'E', 'U', 'V', 'Z', 'Q'):
            metadata = dict(metadata, diagnostic_requested_phase=info['phase'], diagnostic_arm=arm,
                            action_video_gain=info.get('action_video_gain', 0.0), model_prompt=request['text'])
        if arm in ('KG', 'KR'):
            metadata = dict(metadata, diagnostic_requested_phase=info['phase'], model_prompt=info['model_prompt'],
                            diagnostic_arm=arm, perturbation_words=info['perturbation_words'])
        if arm == 'G':
            metadata = dict(metadata, executed_policy=policy, diagnostic='W until first observed plate finger contact, then R')
        data['guidance_json'].append(json.dumps(metadata))
        data['replan_steps'].append(step)
        data['predicted_chunks'].append(chunk.copy())
        prefix = int(metadata.get('execution_prefix', 10)) if arm in ('D', 'Z') else 10
        allowed_prefixes = (10, 20) if arm == 'D' else (4, 10)
        if prefix not in allowed_prefixes:
            raise ValueError(f'Invalid executed prefix {prefix} for policy {arm}.')
        for action in chunk[:min(prefix, limit-step)]:
            obs, _, done, _ = env.step(action)
            actions.append(action.copy())
            step += 1
            record_state()
            success = data['goal'][-1]
            if bool(done) != success:
                raise RuntimeError(f'Simulator done diverged from the changed BDDL at step {step}.')
            if step % 4 == 0 or success or step == limit:
                record_frame()
            if success:
                break
        if step % 50 == 0 or success or step == limit:
            print(f'arm={arm} init={init} step={step} success={success} seconds={monotonic()-clock:.1f}', flush=True)
    result = {key: np.asarray(values) for key, values in data.items()}
    xyz = result['obj_pos']
    result.update(arm=arm, init_idx=init, instruction=INSTRUCTION, action_infer_mode=mode, seed=42,
                  n_steps=step, success=success, obj_names=np.array(names), actions=np.stack(actions),
                  gripper_command=np.array(actions)[:, -1], action_steps=np.arange(1, step+1),
                  state_steps=np.arange(step+1), plate_xyz=xyz[:, names.index(PLATE)], bowl_xyz=xyz[:, names.index(BOWL)],
                  elapsed_seconds=monotonic()-clock, control_freq_hz=float(e.control_freq), max_steps=limit, action_horizon=32, actions_per_replan=10)
    result['executed_prefix_lengths'] = np.diff(np.append(result['replan_steps'], step))
    if arm in RELEASE_ARMS:
        result.update(initial_sim_state=initial_sim_state, initial_proprio=result['replan_state'][0])
        for key in ('model_kind', 'model_class', 'sigma_shift', 'checkpoint_name'):
            result[key] = rep[key]
        result['active_action_head'] = rep.get('active_action_head', 'reference')
        result['action_head_sha256'] = rep.get('action_head_sha256', '')
    return result


def publish_episode(dest, result):
    # Keep partial output available for diagnosis while readers see only a
    # complete episode. Hard links share storage and never replace a prior run.
    archive = dest.parent / '.saved'
    archive.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=archive, prefix=dest.stem+'-', suffix='.npz', delete=False) as stream:
        np.savez_compressed(stream, **result)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(stream.name, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--arms', nargs='+', choices=POLICY_ARMS, default=list('ABC'))
    p.add_argument('--max-steps', type=int, default=400)
    p.add_argument('--record-predictions', action='store_true')
    p.add_argument('--model-kind', choices=('original', 'optional-idm'), default='optional-idm')
    p.add_argument('--inits', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.max_steps <= 400:
        raise ValueError('Expected a horizon between one and 400 controls.')
    base = Path(WAM_ROOT) / 'data/libero_pro/root'
    states = load_init_states(base/'init_files/libero_goal_task'/f'{TASK}.pruned_init')
    for idx in args.inits:
        if not 0 <= idx < len(states):
            raise ValueError(f'Unknown initial state {idx}')
    conn = Client(('127.0.0.1', args.port), authkey=b'imag')
    env = make_env(base/'bddl_files/libero_goal_task'/f'{TASK}.bddl')
    try:
        for idx in args.inits:
            for arm in args.arms:
                dest = args.out/arm/f'init{idx:02d}.npz'
                dest.parent.mkdir(exist_ok=True, parents=True)
                if dest.is_symlink():
                    raise ValueError(f'Expected an episode file, found a symbolic link at {dest}')
                if dest.exists():
                    with np.load(dest, allow_pickle=False) as existing:
                        if (str(existing['arm']) != arm or int(existing['init_idx']) != idx or
                                str(existing['instruction']) != INSTRUCTION or
                                str(existing['action_infer_mode']) != ('original' if args.model_kind == 'original' else 'idm') or
                                (arm in RELEASE_ARMS and str(existing['model_kind']) != args.model_kind) or
                                int(existing['seed']) != 42 or int(existing['max_steps']) != args.max_steps or
                                (args.record_predictions and args.model_kind == 'optional-idm' and 'predicted_videos' not in existing) or
                                int(existing['n_steps']) != len(existing['actions']) or
                                not (bool(existing['success']) or int(existing['n_steps']) == args.max_steps)):
                            raise ValueError(f'Incomplete previous episode at {dest}')
                    print(f'Reusing completed episode {dest}', flush=True)
                    continue
                result = run_episode(env, states[idx], arm, idx, conn, args.max_steps, args.record_predictions, args.model_kind)
                publish_episode(dest, result)
                print(f'Saved {dest}', flush=True)
    finally:
        env.close()
        conn.close()


if __name__ == '__main__':
    main()
