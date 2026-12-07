"""Render the observed camera pair, official terminal predicate and physical target telemetry."""

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(trace, output, font_file, note=""):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with np.load(trace, allow_pickle=False) as z:
        frames, steps = z["frames"], z["frame_steps"]
        goal = z["goal"]
        names = z["obj_names"].tolist()
        name = str(z["official_target_id"])
        pos = z["obj_pos"][:, names.index(name)]
        rise = 100 * (pos[:, 2] - pos[0, 2])
        left, right = z["left_fingerpad_contact"], z["right_fingerpad_contact"]
        hz = float(z["control_freq_hz"])
        instruction = str(z["instruction"])
        pred = " ".join(json.loads(str(z["official_goal"]))[0])
        policy = str(z["model_kind"]) + " / " + str(z["arm"])
        init, seed = int(z["init_idx"]), int(z["seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    fonts = {n: ImageFont.truetype(str(font_file), n) for n in (16, 19, 25, 29)}
    canvas_size = (928, 626)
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
        "928x626",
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
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for rgb, step in zip(frames, steps):
            img = Image.new("RGB", canvas_size, "#13242a")
            d = ImageDraw.Draw(img)

            def label(x, y, text, size, color="#eaf2f4"):
                d.text((x, y), text, font=fonts[size], fill=color, anchor="lt")

            label(15, 13, instruction, 29)
            label(
                15,
                54,
                f"실제 시뮬레이터   ·   {policy}   ·   초기상태 {init}   ·   생성 시드 {seed}"
                + (f"   ·   {note}" if note else ""),
                19,
                "#bbdbdb",
            )
            label(15, 89, "외부 카메라", 16)
            label(463, 89, "손목 카메라", 16)
            img.paste(Image.fromarray(rgb).resize((896, 448), Image.Resampling.NEAREST), (15, 115))
            label(
                15,
                575,
                f"{step:3d} 제어 · {step/hz:.2f}초    높이 변화 {rise[step]:+.1f} cm    패드 접촉 좌/우 {int(left[step])}/{int(right[step])}",
                19,
            )
            status = "공식 성공" if goal[step] else "종료 · 목표 미달성" if step == steps[-1] else "실행 중"
            label(15, 604, status + "    " + pred, 16, "#a4edc6" if goal[step] else "#bccbd1")
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--note", default="", help="brief, verified scene description")
    args = ap.parse_args()
    render(args.trace, args.output, args.font, args.note)
