"""Side-by-side physical camera evidence for two policies on one matched basket placement."""

import argparse
from pathlib import Path
import subprocess
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path):
    with np.load(path, allow_pickle=False) as z:
        names = z["obj_names"].tolist()
        target = str(z["official_target_id"])
        xyz = z["obj_pos"]
        obj, basket = xyz[:, names.index(target)], xyz[:, names.index("basket_1")]
        return dict(
            frames=z["frames"],
            ticks=z["frame_steps"],
            goal=z["goal"],
            left=z["left_fingerpad_contact"],
            right=z["right_fingerpad_contact"],
            height=100 * (obj[:, 2] - obj[0, 2]),
            distance=100 * np.linalg.norm((obj - basket)[:, :2], axis=1),
            instruction=str(z["instruction"]),
            model=str(z["model_kind"]),
            policy=str(z["arm"]),
            state=str(z["initial_state_sha256"]),
            initial=z["initial_proprio"],
            idx=int(z["init_idx"]),
            hz=float(z["control_freq_hz"]),
        )


def render(a, b, out, font, title):
    s, t = load(a), load(b)
    if (
        s["state"] != t["state"]
        or s["instruction"] != t["instruction"]
        or not np.array_equal(s["frames"][0], t["frames"][0])
        or not np.array_equal(s["initial"], t["initial"])
    ):
        raise ValueError("Comparison requires identical physical reset, images, proprioception and prompt")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fonts = {n: ImageFont.truetype(str(font), n) for n in (15, 17, 23, 27)}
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
        "944x460",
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
        str(out),
    ]
    ticks = sorted(set(s["ticks"]) | set(t["ticks"]))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for tick in ticks:
            canvas = Image.new("RGB", (944, 460), "#13242a")
            d = ImageDraw.Draw(canvas)

            def put(x, y, txt, size=17, col="#e4efef"):
                d.text((x, y), txt, font=fonts[size], fill=col, anchor="lt")

            put(15, 12, title, 27)
            put(
                15,
                50,
                f'{s["instruction"]}  ·  같은 초기상태 {s["idx"]}  ·  실제 20 Hz, 재생 4 fps',
                15,
                "#b9cbd0",
            )
            for i, v in enumerate((s, t)):
                x = 15 + 464 * i
                k = np.searchsorted(v["ticks"], tick, side="right") - 1
                st = int(v["ticks"][k])
                ended = st == v["ticks"][-1]
                status = "공식 성공" if v["goal"][st] else "종료 · 실패" if ended else "실행 중"
                put(x, 84, v["model"] + " / " + v["policy"], 23)
                put(x, 120, "외부 카메라", 15)
                put(x + 224, 120, "손목 카메라", 15)
                canvas.paste(Image.fromarray(v["frames"][k]), (x, 145))
                put(x, 382, f'제어 {st} · {st/v["hz"]:.2f}초    바구니 중심까지 {v["distance"][st]:.1f} cm')
                put(
                    x,
                    414,
                    f'높이 변화 {v["height"][st]:+.1f} cm   ·   패드 좌/우 {int(v["left"][st])}/{int(v["right"][st])}',
                    15,
                )
                put(
                    x,
                    440,
                    status + (" · 마지막 관측 고정" if st < tick and ended else ""),
                    15,
                    "#a2ead1" if v["goal"][st] else "#d6e4df",
                )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "intervention", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--title", required=True)
    args = p.parse_args()
    render(args.baseline, args.intervention, args.output, args.font, args.title)
