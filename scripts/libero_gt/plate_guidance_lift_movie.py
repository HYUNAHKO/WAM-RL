"""Replay each real control step around the observed plate lift, with an external close-up."""

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lp_common import WAM_ROOT, load_init_states, make_env, raw_to_model_image, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output file.")
    with np.load(args.trace, allow_pickle=False) as z:
        arm = str(z["arm"])
        windows = {"J": (176, 200), "V": (184, 228)}
        if arm not in windows or int(z["init_idx"]) != 3:
            parser.error("Choose J or V on development start 3.")
        first, last = windows[arm]
        if int(z["n_steps"]) < last:
            parser.error("The episode ended before the requested window.")
        actions = z["actions"]
        xyz = z["obj_pos"]
        names = z["obj_names"]
        plate = z["plate_xyz"]
        stove = z["stove_site_xyz"]
        left = z["left_contact"]
        right = z["right_contact"]
        original = z["frames"]
        sampled = z["frame_steps"]
        hz = float(z["control_freq_hz"])
        uv = json.loads(z["guidance_json"][17])["plate_uv"]
    # One fixed 120-square source crop from the measured plate location at step 170.
    x = int(np.clip(round(uv[0]) - 60, 0, 104))
    y = int(np.clip(round(uv[1]) - 68, 0, 104))
    crop_size = 120
    if arm == "V":
        # This higher lift spans more of the external frame than the J trajectory.
        x, y, crop_size = 34, 49, 150
    task = "put_the_bowl_on_the_stove"
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    states = load_init_states(base / "init_files/libero_goal_task" / f"{task}.pruned_init")
    env = make_env(base / "bddl_files/libero_goal_task" / f"{task}.bddl")
    cams = ("agentview_image", "robot0_eye_in_hand_image")
    frames = []
    try:
        obs = restore(env, states[3])
        e = env.env
        body_ids = [e.obj_body_id[str(n)] for n in names]
        for step in range(last + 1):
            if step:
                obs, _, _, _ = env.step(actions[step - 1])
            if not np.array_equal(xyz[step], e.sim.data.body_xpos[body_ids]):
                raise ValueError(f"Simulator diverged at {step}")
            if step >= first or step % 4 == 0:
                ext, wrist = [raw_to_model_image(obs[cam]) for cam in cams]
                if step in sampled:
                    idx = int(np.where(sampled == step)[0][0])
                    rgb = np.concatenate([ext, wrist], axis=1)
                    if not np.array_equal(rgb, original[idx]):
                        raise ValueError(f"Camera diverged at {step}")
                if step >= first:
                    frames.append((ext, wrist))
    finally:
        env.close()
    width, height = 844, 490
    fonts = {s: ImageFont.truetype(str(args.font), s) for s in (16, 20, 25)}
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        "4",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for step, (ext, wrist) in enumerate(frames, first):
                frame = Image.new("RGB", (width, height), "#14232d")
                d = ImageDraw.Draw(frame)

                def text(x, y, t, size, color="#edf3f2"):
                    d.text((x, y), t, font=fonts[size], fill=color, anchor="lt")

                text(14, 10, "접시가 들렸다가 손끝을 떠난 순간", 25)
                text(
                    14,
                    49,
                    f"{arm} · 초기 상태 3   |   행동 {step} / 400 한도   |   시뮬레이터 {step/hz:.2f}초   |   5배 느린 재생",
                    16,
                    "#bdd0d9",
                )
                text(14, 83, "외부 원본", 16)
                text(261, 83, "외부 확대 · 같은 고정 영역", 16)
                text(590, 83, "손목 원본", 16)
                frame.paste(Image.fromarray(ext), (14, 110))
                d.rectangle(
                    (14 + x, 110 + y, 14 + x + crop_size - 1, 110 + y + crop_size - 1),
                    outline="#51e2c3",
                    width=2,
                )
                frame.paste(
                    Image.fromarray(ext[y : y + crop_size, x : x + crop_size]).resize(
                        (300, 300), Image.Resampling.LANCZOS
                    ),
                    (261, 110),
                )
                frame.paste(Image.fromarray(wrist), (590, 110))
                rise = 100 * (plate[step, 2] - plate[0, 2])
                dist = 100 * np.linalg.norm((plate[step] - stove[step])[:2])
                grip = "닫기" if actions[step - 1, -1] > 0 else "열기"
                touch = (
                    "양쪽"
                    if left[step] and right[step]
                    else "한쪽" if left[step] or right[step] else "없음"
                )
                text(
                    14,
                    429,
                    f"접시 높이 변화 {rise:+.2f}cm     ·     손가락 접촉 {touch}     ·     그리퍼 명령 {grip}     ·     목적지까지 {dist:.1f}cm",
                    20,
                )
                text(
                    14,
                    463,
                    f"매 행동의 실제 카메라와 물리 상태. 20Hz의 연속 {last-first+1}개 관측을 4fps로 표시.",
                    16,
                    "#bdd0d9",
                )
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed.")


if __name__ == "__main__":
    main()
