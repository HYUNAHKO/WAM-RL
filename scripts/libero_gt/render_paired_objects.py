"""Render two matched physical rollouts, with goal distance and official status computed from each trace."""

import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path):
    with np.load(path, allow_pickle=False) as z:
        names = list(z["obj_names"])
        xyz = z["obj_pos"]
        wine = str(z["instruction"]).lower() == "put the wine bottle on the plate"
        obj = xyz[:, names.index("wine_bottle_1" if wine else "plate_1")]
        dest = xyz[:, names.index("plate_1")] if wine else z["stove_site_xyz"]
        return dict(
            wine=wine,
            init=int(z["init_idx"]),
            arm=str(z["arm"]),
            frames=z["frames"],
            steps=z["frame_steps"],
            goal=z["goal"],
            hand=(
                (
                    z["left_finger_contact"]
                    | z["right_finger_contact"]
                    | z["left_fingerpad_contact"]
                    | z["right_fingerpad_contact"]
                )
                if wine
                else (
                    z["left_contact"] | z["right_contact"] | z["left_pad_contact"] | z["right_pad_contact"]
                )
            ),
            destination_contact=z["bottle_plate_contact"] if wine else z["stove_contact"],
            distance=100 * np.linalg.norm((obj - dest)[:, :2], axis=1),
            rise=100 * (obj[:, 2] - obj[0, 2]),
            end=int(z["n_steps"]),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("intervention", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--end-step", type=int)
    ap.add_argument("--caption", default="")
    args = ap.parse_args()
    a, b = load(args.base), load(args.intervention)
    if (
        a["init"] != b["init"]
        or a["wine"] != b["wine"]
        or not np.array_equal(a["frames"][0], b["frames"][0])
    ):
        raise ValueError("A paired movie requires the same task, initial state and initial camera images.")
    final = max(a["end"], b["end"]) if args.end_step is None else args.end_step
    if not 0 <= args.start_step <= final <= max(a["end"], b["end"]):
        ap.error("Invalid physical control range")
    ticks = [t for t in sorted(set(a["steps"]) | set(b["steps"])) if args.start_step <= t <= final]
    if not ticks:
        ap.error("The requested range has no recorded camera states")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fonts = {i: ImageFont.truetype(str(args.font), i) for i in (15, 18, 22, 27)}
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "958x540",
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
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in ticks:
            canvas = Image.new("RGB", (958, 540), "#12232c")
            d = ImageDraw.Draw(canvas)

            def text(x, y, s, size=18, color="#eef4f5"):
                d.text((x, y), s, fill=color, font=fonts[size], anchor="lt")

            title = "와인병을 접시에 놓기" if a["wine"] else "접시를 스토브에 놓기"
            text(15, 12, title + "   |   실제 시뮬레이터 관측", 27)
            text(
                15,
                56,
                f"같은 초기 상태 {a['init']}   ·   원본 20Hz, 4행동마다 RGB   ·   재생 4fps",
                15,
                "#b5c7cc",
            )
            if args.caption:
                text(425, 56, args.caption, 15, "#c3edce")
            for col, z in enumerate((a, b)):
                x = 16 + 478 * col
                k = int(np.searchsorted(z["steps"], t, side="right") - 1)
                st = int(z["steps"][k])
                goal = bool(z["goal"][st])
                label = {
                    "V": "V · 기존 운반 유도",
                    "D": "D · 양쪽 패드 유도",
                    "F": "F · 접촉 단계별 attention",
                    "Q": "Q · 고정 패드 attention",
                    "goal": "목표 접시 유도",
                    "plain": "기본 IDM",
                    "local": "병 위치 attention +2/+3",
                }.get(z["arm"], z["arm"])
                text(x, 99, label, 22)
                text(x, 138, "외부 카메라", 15, "#b5c7cc")
                text(x + 224, 138, "손목 카메라", 15, "#b5c7cc")
                canvas.paste(Image.fromarray(z["frames"][k]), (x, 162))
                text(x, 404, f"행동 {st}  ·  {st/20:.2f}초   |   물체 높이 {z['rise'][st]:+.2f}cm")
                text(x, 441, f"목적지까지   시작 {z['distance'][0]:.2f} → 현재 {z['distance'][st]:.2f}cm")
                hand = "있음" if z["hand"][st] else "없음"
                dest = "있음" if z["destination_contact"][st] else "없음"
                text(x, 473, f"손가락 접촉 {hand}   ·   목적지 접촉 {dest}", 15, "#b5c7cc")
                label = "공식 목표 달성" if goal else "종료 · 목표 미달성" if st == z["end"] else "실행 중"
                if st < t:
                    label += "  ·  마지막 관측 고정"
                text(x, 507, label, 18, "#a6ebce" if goal else "#cfdbdf")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed.")


if __name__ == "__main__":
    main()
