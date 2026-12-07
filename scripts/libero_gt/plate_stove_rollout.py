"""Run paired Optional-IDM policies in the modified LIBERO-Pro plate-on-stove task."""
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


def run_episode(env, state, arm, init, conn, limit=400):
    clock = monotonic()
    obs = restore(env, state)
    e = env.env
    names = list(e.obj_body_id)
    bodies = [e.obj_body_id[name] for name in names]
    sim = e.sim
    site = sim.model.site_name2id(SITE)
    plate = e.objects_dict[PLATE]
    fingers = e.robots[0].gripper.important_geoms
    data = defaultdict(list)
    actions = []
    step = 0
    success = False

    def record_state():
        data['obj_pos'].append(sim.data.body_xpos[bodies].copy())
        data['eef_xyz'].append(sim.data.site_xpos[e.robots[0].eef_site_id].copy())
        data['stove_site_xyz'].append(sim.data.site_xpos[site].copy())
        data['left_contact'].append(bool(e.check_contact(fingers['left_finger'], plate)))
        data['right_contact'].append(bool(e.check_contact(fingers['right_finger'], plate)))
        data['stove_contact'].append(bool(e.check_contact(e.fixtures_dict[STOVE], plate)))
        data['goal'].append(bool(e._check_success()))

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

        guidance = dict(arm=arm, plate_uv=uv(sim.data.body_xpos[e.obj_body_id[PLATE]]), stove_uv=uv(sim.data.site_xpos[site]))
        if arm == 'C':
            labels, owners = segmentation_labels(env)
            guidance['plate_mask'] = raw_to_model_labels(labels) == owners.index(PLATE)
        proprio = np.concatenate((obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos'])).astype(np.float32)
        conn.send(dict(rgb=cameras(), state=proprio, text=INSTRUCTION, mode='idm', seed=42,
                       want_video=False, local_guidance=guidance))
        rep = conn.recv()
        chunk = np.asarray(rep['action'])
        if chunk.shape != (32, 7) or not np.isfinite(chunk).all():
            raise ValueError('Expected 32 finite, executable 7D Optional-IDM actions.')
        data['guidance_json'].append(json.dumps(rep['guidance']))
        data['replan_steps'].append(step)
        data['predicted_chunks'].append(chunk.copy())
        for action in chunk[:min(10, limit-step)]:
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
    result.update(arm=arm, init_idx=init, instruction=INSTRUCTION, action_infer_mode='idm', seed=42,
                  n_steps=step, success=success, obj_names=np.array(names), actions=np.stack(actions),
                  gripper_command=np.array(actions)[:, -1], action_steps=np.arange(1, step+1),
                  state_steps=np.arange(step+1), plate_xyz=xyz[:, names.index(PLATE)], bowl_xyz=xyz[:, names.index(BOWL)],
                  elapsed_seconds=monotonic()-clock, control_freq_hz=float(e.control_freq), max_steps=limit, action_horizon=32, actions_per_replan=10)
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
    p.add_argument('--arms', nargs='+', choices=list('ABC'), default=list('ABC'))
    p.add_argument('--inits', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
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
                                str(existing['instruction']) != INSTRUCTION or str(existing['action_infer_mode']) != 'idm' or
                                int(existing['seed']) != 42 or int(existing['max_steps']) != 400 or
                                int(existing['n_steps']) != len(existing['actions']) or
                                not (bool(existing['success']) or int(existing['n_steps']) == 400)):
                            raise ValueError(f'Incomplete previous episode at {dest}')
                    print(f'Reusing completed episode {dest}', flush=True)
                    continue
                result = run_episode(env, states[idx], arm, idx, conn)
                publish_episode(dest, result)
                print(f'Saved {dest}', flush=True)
    finally:
        env.close()
        conn.close()


if __name__ == '__main__':
    main()
