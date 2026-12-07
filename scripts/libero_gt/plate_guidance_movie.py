"""Show measured LIBERO camera streams and optional real IDM forecast clips from study traces."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 4
INK = "#edf3f2"
DIM = "#b1c8d2"
BG = "#14232d"


def load(path):
    with np.load(path, allow_pickle=False) as z:
        required = (
            "arm",
            "init_idx",
            "frames",
            "frame_steps",
            "plate_xyz",
            "eef_xyz",
            "bowl_xyz",
            "stove_site_xyz",
            "left_contact",
            "right_contact",
            "goal",
            "success",
            "n_steps",
            "control_freq_hz",
        )
        return {k: z[k] for k in (*required, "prediction_steps", "predicted_videos") if k in z}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--font", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--sheet", type=Path, help="Contact sheet of forecast and observed frames.")
    p.add_argument(
        "--preview-step", type=int, help="Compare one saved nine-frame forecast to simulator observations."
    )
    args = p.parse_args()
    if not (args.out or args.sheet) or args.sheet and args.preview_step is None:
        p.error("Choose an output movie or a specific forecast contact sheet.")
    for f in (args.out, args.sheet):
        if f and (f.exists() or f.is_symlink()):
            raise FileExistsError(f)
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
    data = [load(path) for path in args.traces]
    ini = int(data[0]["init_idx"])
    if len({int(z["init_idx"]) for z in data}) != 1 or any(
        not np.array_equal(data[0]["frames"][0], z["frames"][0]) for z in data
    ):
        p.error("A paired movie requires identical initial images.")
    width = 32 + len(data) * 464
    height = 590

    @lru_cache(maxsize=12)
    def font(size):
        return ImageFont.truetype(str(args.font), size)

    def canvas(wh):
        return Image.new("RGB", wh, BG)

    def label(img, x, y, string, size=17, color=INK):
        ImageDraw.Draw(img).text((x, y), string, font=font(size), fill=color, anchor="lt")

    def panel(img, rgb, x, y):
        img.paste(Image.fromarray(rgb), (x, y))

    def observed(z, t):
        k = int(np.searchsorted(z["frame_steps"], t, side="right") - 1)
        return int(z["frame_steps"][k]), z["frames"][k]

    if args.preview_step is None:
        times = sorted(set().union(*(set(z["frame_steps"]) for z in data)))

        def frame(i):
            t = times[i]
            im = canvas((width, height))
            label(im, 20, 16, "접시를 스토브에 놓기  |  실제 로봇 시뮬레이션", 29)
            label(
                im,
                20,
                65,
                f"초기 상태 {ini}  ·  개입별 같은 시작 관측  ·  시뮬레이터 20 Hz  ·  재생 4 fps",
                16,
                DIM,
            )
            for j, z in enumerate(data):
                x = 16 + 464 * j
                k, rgb = observed(z, t)
                hz = float(z["control_freq_hz"])
                arm = str(z["arm"])
                label(im, x, 115, f"{arm}   행동 {k}  ·  {k/hz:.2f}초", 22)
                label(im, x, 150, "외부 카메라                        손목 카메라", 17, DIM)
                panel(im, rgb, x, 178)
                rise = 100 * (z["plate_xyz"][k, 2] - z["plate_xyz"][0, 2])
                xy = 100 * np.linalg.norm((z["plate_xyz"][k] - z["stove_site_xyz"][k])[:2])
                both = z["left_contact"][k] and z["right_contact"][k]
                finger = bool(z["left_contact"][k] or z["right_contact"][k])
                contact = "양쪽" if both else "한쪽" if finger else "없음"
                label(im, x, 430, f"손가락–접시 접촉   {contact}", 18)
                label(im, x, 473, f"접시 높이 변화 {rise:+.2f}cm    ·    목적지까지 {xy:.1f}cm", 17)
                state = (
                    "목표 충족"
                    if z["goal"][k]
                    else "종료 · 목표 미충족" if k == z["n_steps"] else "실행 중"
                )
                label(im, x, 526, state, 19)
            return im

    else:
        if len(data) != 1:
            p.error("Select one trace to compare its generated future and its observed future.")
        z = data[0]
        t = args.preview_step
        if t not in z.get("prediction_steps", []) or t % 4:
            p.error("Choose a recorded prediction step divisible by four for exact RGB alignment.")
        k = int(np.flatnonzero(z["prediction_steps"] == t)[0])
        pred = z["predicted_videos"][k]
        if pred.shape != (9, 224, 448, 3):
            raise ValueError("Unexpected decoded RGB shape.")
        if t + 32 > int(z["n_steps"]):
            p.error("Complete 32-step future observations are required.")
        times = list(range(9))
        width, height = 976, 482

        def frame(i):
            step = t + 4 * i
            im = canvas((width, height))
            label(im, 20, 16, "FastWAM의 미래 영상과 IDM 행동을 실행한 실제 관측", 28)
            label(
                im,
                20,
                63,
                f"정책 {str(z['arm'])}  ·  초기 상태 {ini}  ·  재계획 시작 행동 {t}   →   행동 {step}",
                18,
                DIM,
            )
            for x, title in ((20, "처음 계획의 생성 RGB"), (508, "실제 시뮬레이터 RGB")):
                label(im, x, 111, title, 21)
                label(im, x, 146, "외부 카메라                        손목 카메라", 15, DIM)
            when, actual = observed(z, step)
            if when != step:
                raise ValueError("Simulator sample has a different timestamp.")
            panel(im, pred[i], 20, 172)
            panel(im, actual, 508, 172)
            if i <= 2:
                desc = "처음 10개 행동 실행 구간" if i else "같은 초기 관측 · 왼쪽은 VAE 복원"
            else:
                desc = "행동 10개 단위 재계획 이후 · 왼쪽은 처음 계획했던 미래"
            label(im, 20, 419, f"예측 프레임 {i}/8  ·  {desc}", 19)
            return im

        if args.sheet:
            picks = (0, 2, 4, 6, 8)
            sh = canvas((732, 5 * 362))
            for j, i in enumerate(picks):
                mini = frame(i).resize((732, 362), Image.Resampling.LANCZOS)
                sh.paste(mini, (0, j * 362))
            with args.sheet.open("xb") as f:
                sh.save(f, format="PNG")
    if args.out:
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
            str(FPS),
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
                for i in range(len(times)):
                    proc.stdin.write(frame(i).tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed.")


if __name__ == "__main__":
    main()
