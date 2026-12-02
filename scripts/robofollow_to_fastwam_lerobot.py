"""Convert raw RoboFollow training episodes into a LeRobot v2.1 dataset readable by FastWAM.

Follows RoboFollow's own lerobot_convert.py semantics:
  * state[t] = joint_action[t], action[t] = joint_action[t+1]  (robofollow.episodes.joint_pairs)
  * cameras cam_head->cam_high, cam_left_wrist, cam_right_wrist (robofollow.convert.CAMERAS)
  * one LeRobot episode per (source episode, seen instruction variant)  (all_instructions=True)
  * fps 17 (RoboFollow default, nominal 250/15)
Space saving (not a protocol change): frames are stored at native resolution and the mp4 of each
camera is written once per source episode; the other instruction copies are symlinks to it.

Run with the FastWAM env python; RoboTwin root is put on sys.path for robofollow helpers.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

RT = Path(os.environ["WAM_ROOT"]) / "third_party/RoboTwin"
sys.path.insert(0, str(RT))
from data.decode_image_bit import decode_image_bit  # noqa: E402
from robofollow.episodes import validate_episode, joint_pairs, camera_buffers, discover_episodes  # noqa: E402
from robofollow.registry import training  # noqa: E402

CAMERAS = {"cam_head": "cam_high", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
FPS = 17
NAMES = [*[f"left_joint_{i}" for i in range(6)], "left_gripper",
         *[f"right_joint_{i}" for i in range(6)], "right_gripper"]


def encode_mp4(frames, path):
    h, w = frames.shape[1:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", "2",
           str(path)]
    subprocess.run(cmd, input=frames.tobytes(), check=True)


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [len(x)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--scenes", default="scene1,scene2,scene3,scene4")
    args = ap.parse_args()
    out = args.output
    if out.exists() and any(out.iterdir()):
        sys.exit(f"output not empty: {out}")
    (out / "meta").mkdir(parents=True, exist_ok=True)
    scenes = set(args.scenes.split(","))
    sources = [s for s in discover_episodes(args.input) if s[1] in scenes]
    tasks, ep_rows, stat_rows, manifest = {}, [], [], []
    ep_idx, frame_total, shapes = 0, 0, {}
    for path, scene, task, index in sources:
        _, templates = training(scene)
        info = validate_episode(path, expected_instructions=templates[task], decode_images=False)
        with h5py.File(path, "r") as data:
            state, action = joint_pairs(data)
            images = {cam: np.stack([decode_image_bit(b) for b in camera_buffers(data, cam)])
                      for cam in CAMERAS}
        n = len(state)
        first_ep = None
        for instruction in info["instructions"]:
            if instruction not in tasks:
                tasks[instruction] = len(tasks)
            chunk = ep_idx // 1000
            for cam, key in CAMERAS.items():
                vpath = out / f"videos/chunk-{chunk:03d}/observation.images.{key}/episode_{ep_idx:06d}.mp4"
                if first_ep is None:
                    encode_mp4(images[cam], vpath)
                    shapes[key] = list(images[cam].shape[1:])
                else:
                    src = out / f"videos/chunk-{first_ep // 1000:03d}/observation.images.{key}/episode_{first_ep:06d}.mp4"
                    vpath.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(os.path.relpath(src, vpath.parent), vpath)
            df = pd.DataFrame({
                "observation.state": list(state.astype(np.float32)),
                "action": list(action.astype(np.float32)),
                "timestamp": (np.arange(n) / FPS).astype(np.float32),
                "frame_index": np.arange(n, dtype=np.int64),
                "episode_index": np.full(n, ep_idx, dtype=np.int64),
                "index": np.arange(frame_total, frame_total + n, dtype=np.int64),
                "task_index": np.full(n, tasks[instruction], dtype=np.int64),
            })
            ppath = out / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
            ppath.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(ppath)
            ep_rows.append({"episode_index": ep_idx, "tasks": [instruction], "length": n})
            st = {"observation.state": stats(state), "action": stats(action)}
            for cam, key in CAMERAS.items():
                im = images[cam][::10].astype(np.float64) / 255.0  # per-channel, subsampled frames
                st[f"observation.images.{key}"] = {
                    "min": im.min((0, 1, 2)).reshape(3, 1, 1).tolist(), "max": im.max((0, 1, 2)).reshape(3, 1, 1).tolist(),
                    "mean": im.mean((0, 1, 2)).reshape(3, 1, 1).tolist(), "std": im.std((0, 1, 2)).reshape(3, 1, 1).tolist(),
                    "count": [len(im)]}
            stat_rows.append({"episode_index": ep_idx, "stats": st})
            manifest.append({"episode_index": ep_idx, "source": str(path.relative_to(args.input)), "scene": scene,
                             "task": task, "source_episode": index, "instruction": instruction,
                             "video_owner": first_ep if first_ep is not None else ep_idx, "frames": n})
            if first_ep is None:
                first_ep = ep_idx
            ep_idx += 1
            frame_total += n
        print(f"{scene}/{task}/ep{index}: {n} frames x {len(info['instructions'])} instr", flush=True)
    features = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": NAMES},
        "action": {"dtype": "float32", "shape": [14], "names": NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for key, (h, w, c) in shapes.items():
        features[f"observation.images.{key}"] = {
            "dtype": "video", "shape": [h, w, c], "names": ["height", "width", "channels"],
            "info": {"video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": FPS, "video.channels": c, "has_audio": False}}
    info = {"codebase_version": "v2.1", "robot_type": "aloha_agilex", "total_episodes": ep_idx,
            "total_frames": frame_total, "total_tasks": len(tasks), "total_videos": ep_idx * len(CAMERAS),
            "total_chunks": ep_idx // 1000 + 1, "chunks_size": 1000, "fps": FPS,
            "splits": {"train": f"0:{ep_idx}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features}
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    with open(out / "meta/tasks.jsonl", "w") as f:
        for t, i in sorted(tasks.items(), key=lambda x: x[1]):
            f.write(json.dumps({"task_index": i, "task": t}) + "\n")
    with open(out / "meta/episodes.jsonl", "w") as f:
        for r in ep_rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "meta/episodes_stats.jsonl", "w") as f:
        for r in stat_rows:
            f.write(json.dumps(r) + "\n")
    (out / "robofollow_conversion.json").write_text(json.dumps(
        {"source_episodes": len(sources), "lerobot_episodes": ep_idx, "frames": frame_total, "fps": FPS,
         "scenes": sorted(scenes), "action_alignment": "state[t]=joint_action[t], action[t]=joint_action[t+1]",
         "episodes": manifest}, indent=1))
    print(f"DONE {len(sources)} source episodes -> {ep_idx} lerobot episodes, {frame_total} frames")


if __name__ == "__main__":
    main()
