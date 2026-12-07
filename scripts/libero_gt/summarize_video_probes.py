"""Export model-forward evidence and decoded paired-camera forecasts from matched physical observations."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def summarize(source, label):
    report = json.loads((source / "comparison.json").read_text())
    result = {k: report[k] for k in ("init", "step", "observation_sha256", "proprio_sha256",
                                      "target_mask_pixels", "gripper_mask_pixels")}
    result["geometry"] = report.get("geometry")
    result["profiles"] = {}
    with np.load(source / "actual.npz", allow_pickle=False) as raw:
        reference_name = "identity" if "identity_action" in raw else next(iter(report["profiles"]))
        for name, profile in report["profiles"].items():
            action = raw[name + "_action"]
            audit = profile["metadata"].get("video_refinement", {})
            item = {k: profile.get(k) for k in ("model", "checkpoint", "shift", "action_sha256", "video_sha256")}
            item["reference"] = reference_name
            difference = np.abs(action - raw[reference_name + "_action"])
            item.update(max_action_difference_all32=float(difference.max()),
                        max_xyz_difference_first10=float(difference[:10, :3].max()),
                        closed_first10=int((action[:10, -1] > 0).sum()))
            for k in ("observed_latent_sha256", "initial_video_noise_with_condition_sha256",
                      "initial_action_noise_sha256", "final_video_latents_sha256",
                      "final_observed_sha256", "native_video_k0_sha256", "native_actor_mask_shape",
                      "original_steps", "extra_video_nfe", "threshold", "one_based_plan",
                      "initial_trajectory_noise", "temporal_self_attention"):
                if k in audit:
                    item[k] = audit[k]
            if audit.get("steps"):
                item["update_proportions_two_future_slots"] = [s["future_fraction"] for s in audit["steps"]]
            if name + "_video" in raw and reference_name + "_video" in raw:
                diff = np.abs(raw[name + "_video"].astype(np.int16) - raw[reference_name + "_video"])
                item["paired_camera_frame_mae_255"] = diff.mean(axis=(1, 2, 3)).tolist()
            result["profiles"][name] = item
    result["description"] = label
    return result


def movie(source, output, font_path, ffmpeg):
    choices = [("rgb", "현재 시뮬레이터 관측"), ("native", "기본 모델"),
               ("paper_i2v", "같은 잡음 수준에서 영상 재예측 (P&P)"),
               ("dense_ode", "일반 영상 디노이징 15단계"),
               ("object_motion", "접시 영역만 영상 재예측 (P&P)"),
               ("trajectory_noise", "움직일 영역의 초기 잡음 이동 (FreeTraj)")]
    fonts = {s: ImageFont.truetype(str(font_path), s) for s in (19, 22, 30)}
    width, height = 1392, 702
    enc = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
           "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", "4",
           "-i", "-", "-an", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(output)]
    with np.load(source / "actual.npz", allow_pickle=False) as z:
        sequences = {name: z["rgb"] if name == "rgb" else z[name + "_video"] for name, _ in choices}
    with subprocess.Popen(enc, stdin=subprocess.PIPE) as process:
        for replay in range(3):
            for f in range(9):
                frame = Image.new("RGB", (width, height), (16, 23, 33))
                draw = ImageDraw.Draw(frame)
                draw.text((16, 7), "같은 현재 관측에서 모델이 예측한 접시와 그리퍼", font=fonts[30], fill="white")
                draw.text((16, 50), "Optional-IDM  ·  개발 초기상태 3  ·  시드 42  ·  각 칸 왼쪽은 외부 카메라, 오른쪽은 손목 카메라",
                          font=fonts[19], fill="#c7d5e4")
                draw.text((1117, 48), f"예측 +{f*4:02} 제어  |  반복 {replay+1}/3",
                          font=fonts[19], fill="#8fddd4")
                for i, (name, title) in enumerate(choices):
                    col, row = i % 3, i // 3
                    x, y = 14 + 461*col, 84 + 289*row
                    arr = sequences[name]
                    frame.paste(Image.fromarray(arr if name == "rgb" else arr[f]), (x, y + 31))
                    draw.text((x, y), title, fill="white", font=fonts[22])
                    if name == "rgb":
                        caption = "행동 실행 직전의 실제 입력 · 고정 영상"
                    else:
                        nfe = 15 if name in ("paper_i2v", "object_motion", "dense_ode") else 10
                        mae = abs(arr[f].astype(float) - sequences["native"][f]).mean()
                        caption = f"영상 모델 {nfe}회  ·  기본 대비 RGB 차이 {mae:.2f}/255"
                    draw.text((x, y + 258), caption, font=fonts[19], fill="#c7d5e4")
                draw.text((16, 672), "각 예측은 같은 시점에서 시작합니다. 실제 과제의 성공 여부는 별도의 시뮬레이터 롤아웃에서 판정합니다.",
                          font=fonts[19], fill="#8fddd4")
                process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg could not encode the forecast comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--movie", type=Path)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not (args.json or args.movie):
        parser.error("Choose an evidence JSON, a video, or both.")
    for path in (args.json, args.movie):
        if path is not None and (path.is_symlink() or path.exists()):
            raise FileExistsError(path)
    if args.movie:
        if not args.font or not args.ffmpeg:
            parser.error("Movie creation requires a Korean font and an H.264-capable FFmpeg.")
        movie(args.development / "idm_same_obs_3", args.movie, args.font, args.ffmpeg)
    if args.json:
        studies = {"base_same_obs_3": "Original action-only and joint prediction on plate reset.",
                   "base_bridge_3": "Independent original observed-image attention bridge.",
                   "idm_same_obs_3": "Released sequential IDM on plate reset.",
                   "idm_cheese_position_dev0": "Sequential IDM, altered cream-cheese position.",
                   "idm_carry_j3_t190_complete": "Replayed J3 actions 0..189; the plate was physically suspended at this observation."}
        results = {key: summarize(args.development / key, label) for key, label in studies.items()}
        bridge = args.development / "base_bridge_3"
        fields = json.loads((bridge / "plain_vs_refined_visual_field.json").read_text())
        fixed_bridge = json.loads((bridge / "unrefined_bridge_action.json").read_text())
        fixed_bridge["fields"] = {k: v for k, v in fields.items() if not isinstance(v, list)}
        output = dict(seed=42, environment_future_used=False, prediction_frame_control_offsets=list(range(0,33,4)),
                      action_shape=[32,7], action_prefix_length=10,
                      note="Same-observation model comparisons. Only physical closed-loop trials measure placement success.",
                      original_same_bridge_forecast_comparison=fixed_bridge, observations=results)
        with args.json.open("x") as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
