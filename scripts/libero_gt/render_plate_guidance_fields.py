"""Show the spatial logit biases actually used by four policies on the same initial RGB."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from adaptive_plate_guidance import fields, make_simulator_guidance
from lp_common import WAM_ROOT, load_init_states, make_env, raw_to_model_image, restore
from plate_stove_rollout import TASK


def initial_maps(study, init):
    base = Path(WAM_ROOT) / "data/libero_pro/root"
    stem = Path("libero_goal_task") / TASK
    states = load_init_states(base / "init_files" / stem.with_suffix(".pruned_init"))
    env = make_env(base / "bddl_files" / stem.with_suffix(".bddl"))
    maps = {}
    try:
        obs = restore(env, states[init])
        rgb = np.concatenate(
            [raw_to_model_image(obs[k]) for k in ("agentview_image", "robot0_eye_in_hand_image")], axis=1
        )
        for arm in ("W", "S", "P", "R"):
            path = (
                study / ("screen" if arm in ("W", "S") else "development") / arm / f"init{init:02}.npz"
            )
            with np.load(path, allow_pickle=False) as episode:
                if not np.array_equal(rgb, episode["frames"][0]):
                    raise ValueError("Camera image differs from the original recorded initial RGB.")
                info = json.loads(episode["guidance_json"][0])
                if arm in ("W", "S"):
                    field = np.full((7, 14), float(info["global_amp"]), np.float32)
                    u, v = info["plate_uv"]
                    y, x = int(v // 32), int(u // 32)
                    field[max(0, y - 1) : min(7, y + 2), max(0, x - 1) : min(7, x + 2)] += info[
                        "spatial"
                    ]
                else:
                    keys = ("obj_pos", "stove_site_xyz", "eef_xyz", "left_contact", "right_contact")
                    data = {k: episode[k][:1] for k in keys}
                    current = make_simulator_guidance(
                        env,
                        data,
                        episode["obj_names"].tolist(),
                        arm,
                        0,
                        info["plate_uv"],
                        info["stove_uv"],
                        None,
                    )
                    shifts = {
                        camera: info["track"][camera]["accepted_slot_displacement"]
                        for camera in ("external", "wrist")
                    }
                    output, meta = fields(current, shifts)
                    if meta["cameras"] != info["cameras"] or current["phase"] != info["phase"]:
                        raise ValueError("Segmentation or phase differs from the executed intervention.")
                    field = output["plate"][1]
                maps[arm] = field
    finally:
        env.close()
    return rgb, maps


def colors(f):
    stops = np.array([-2.0, 0.0, 3.0, 6.0, 9.0, 11.0])
    rgb = [
        [55, 133, 208],
        [205, 215, 222],
        [255, 225, 154],
        [248, 148, 56],
        [210, 72, 29],
        [137, 31, 32],
    ]
    return np.stack([np.interp(f, stops, np.asarray(rgb)[:, c]) for c in range(3)], axis=-1)


def render(rgb, maps, output, font_path, language):
    ko = language == "ko"
    canvas = Image.new("RGB", (1030, 1048), "#111722")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, s, size, color="#e9f0f4"):
        draw.text((x, y), s, font=ImageFont.truetype(font_path, size), fill=color)

    label(
        28,
        16,
        "같은 장면에서 plate 단어에 더한 값" if ko else "Where each policy adds bias to the word plate",
        32,
    )
    label(
        28,
        71,
        (
            "실제 초기 관측 · 생성 프레임 1~4에 해당하는 구간 · 7×7 격자 · softmax 직전 logit 단위"
            if ko
            else "Recorded initial RGB  ·  future frames 1–4  ·  7×7 per view  ·  pre-softmax logit units"
        ),
        18,
        "#b8cbd9",
    )
    for i, s in enumerate(
        (("외부 카메라", "손목 카메라") if ko else ("External camera", "Wrist camera"))
    ):
        label(201 + 203 * i, 109, s, 18)
    for j, (arm, field) in enumerate(maps.items()):
        y = 151 + j * 203
        label(28, y + 35, arm, 29)
        choices = {
            "W": ("전역 +2", "접시 주변 +3", "Global +2", "plate area +3"),
            "S": ("전역 +5", "접시 주변 +6", "Global +5", "plate area +6"),
            "P": ("접시 표면", "그릇 위치 감쇠", "Plate surface", "suppress bowl"),
            "R": ("가까운 테두리", "그릇 위치 감쇠", "Near plate rim", "suppress bowl"),
        }
        a, b = choices[arm][:2] if ko else choices[arm][2:]
        label(28, y + 88, a, 17)
        label(28, y + 115, b, 17)
        for view in range(2):
            start = 224 * view
            base = rgb[:, start : start + 224].astype(float)
            values = field[:, view * 7 : (view + 1) * 7]
            px = values.repeat(32, axis=0).repeat(32, axis=1)
            heat = colors(px)
            opacity = 0.28 + 0.23 * np.minimum(np.abs(px) / 9, 1.0)
            overlay = (base * (1 - opacity[..., None]) + heat * opacity[..., None]).astype(np.uint8)
            img = Image.fromarray(overlay).resize((188, 188), Image.Resampling.BILINEAR)
            canvas.paste(img, (201 + 203 * view, y))
        panel = Image.fromarray(colors(field).astype(np.uint8)).resize(
            (364, 182), Image.Resampling.NEAREST
        )
        canvas.paste(panel, (635, y + 3))
        draw.line((817, y + 3, 817, y + 185), width=2, fill="#29314b")
        for row in range(7):
            for col in range(14):
                val = field[row, col]
                if (arm in ("P", "R") and (val < 0 or val >= 8)) or (
                    arm in ("W", "S") and (row, col) == (4, 3)
                ):
                    label(
                        635 + 26 * col + 4,
                        y + 1 + 26 * row,
                        f"{val:.0f}",
                        14,
                        "#101923" if val < 8 else "white",
                    )
    label(635, 109, "외부 · 손목 격자의 가산값" if ko else "External and wrist logit biases", 18)
    for i, value in enumerate((-2, 0, 3, 6, 9, 11)):
        left = 199 + 112 * i
        color = tuple(colors(np.asarray(value)).astype(int).tolist())
        draw.rectangle((left, 987, left + 26, 1008), fill=color)
        label(left + 32, 980, f"{value:+}", 19)
    label(28, 979, "logit" if ko else "Logit", 21)
    with output.open("xb") as stream:
        canvas.save(stream, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--init", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--font", required=True)
    parser.add_argument("--lang", choices=["ko", "en"], default="ko")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    render(*initial_maps(args.study, args.init), args.out, args.font, args.lang)
