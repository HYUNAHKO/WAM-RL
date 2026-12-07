"""Compare the real external and wrist camera histories for one paired start."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


LABEL = {"A": "접시", "B": "접시 + 스토브", "C": "접시 + 스토브 · 예측 이동 추적"}
WIDTH, HEIGHT = 1424, 546
X = (24, 488, 952)
FPS = 4


def read(path, init, arm):
    with np.load(path, allow_pickle=False) as archive:
        if (str(archive["action_infer_mode"]) != "idm" or str(archive["arm"]) != arm or
                int(archive["init_idx"]) != init):
            raise ValueError(f"Incompatible rollout {path}")
        keys = ("frame_steps", "frames", "left_contact", "right_contact", "stove_contact", "goal",
                "plate_xyz", "stove_site_xyz", "n_steps", "success", "control_freq_hz", "obj_names", "obj_pos")
        data = {key:archive[key] for key in keys}
    if data["frames"].shape != (len(data["frame_steps"]), 224, 448, 3):
        raise ValueError("Expected aligned 224px external and wrist views.")
    return data


def focus_frame(data, index, init, font):
    step = int(data["frame_steps"][index])
    width, height = 1040, 714
    image = Image.new("RGB", (width, height), "#14232d")
    d = ImageDraw.Draw(image)
    def text(x, y, msg, size=19, color="#e4edf0"):
        d.text((x,y), msg, fill=color, anchor="lt", font=font(size))
    text(24,16, "접시만 강조한 A  |  지시한 물체에 닿았나?",31)
    hz = float(data["control_freq_hz"])
    text(24,67,f"초기 상태 {init}    ·    실제 시뮬레이터 행동 {step} / {int(data['n_steps'])}    ·    {step/hz:.2f}초",20)
    text(24,111,"외부 카메라");text(536,111,"손목 카메라")
    img = Image.fromarray(data["frames"][index]).resize((960,480),Image.Resampling.BILINEAR)
    image.paste(img.crop((0,0,480,480)), (24,141))
    image.paste(img.crop((480,0,960,480)), (536,141))
    positions=data["obj_pos"][:step+1]
    moved=np.linalg.norm(positions-positions[0],axis=-1)>.02
    hits=np.flatnonzero(moved.any(axis=1))
    event="아직 없음"
    if len(hits):
        ix=int(hits[0])
        names=[str(n) for n in data["obj_names"][moved[ix]]]
        korean={"akita_black_bowl_1":"그릇","plate_1":"접시"}
        event=f"{'·'.join(korean.get(n,n) for n in names)} (행동 {ix})"
    contact=bool((data["left_contact"][:step+1] | data["right_contact"][:step+1]).any())
    plate=data["plate_xyz"][:step+1]; rise=float(100*(plate[:,2]-plate[0,2]).max())
    xy=float(100*np.linalg.norm(plate[-1,:2]-data["stove_site_xyz"][step,:2]))
    text(24,642,f"처음 2cm 넘게 움직인 물체   {event}")
    text(536,642,f"지금까지 접시와 손가락 접촉   {'있음' if contact else '없음'}")
    text(24,676,f"접시의 최대 상승   {rise:.2f} cm    ·    조리 영역까지 수평거리   {xy:.1f} cm",18)
    text(790,676,f"목표 {'충족' if data['goal'][step] else '미충족'}",18)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--init", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--focus-a", action="store_true", help="Show A alone with first movement and plate contact history.")
    parser.add_argument("--font", required=True, type=Path, help="Korean TrueType or OpenType font.")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    arms = {arm:read(args.run/arm/f"init{args.init:02}.npz", args.init, arm) for arm in (("A",) if args.focus_a else LABEL)}
    hz = float(arms["A"]["control_freq_hz"])
    if hz <= 0 or any(float(d["control_freq_hz"]) != hz for d in arms.values()):
        raise ValueError("Simulator control frequencies differ.")
    if any(not np.array_equal(d["frames"][0], arms["A"]["frames"][0]) for d in arms.values()):
        raise ValueError("Arms do not share the same initial two-camera image.")
    # Align all native samples, including early terminal steps between two
    # regular captures. Each lane displays the timestamp of its actual frame.
    common = sorted(set().union(*(set(d["frame_steps"]) for d in arms.values())))
    @lru_cache(maxsize=12)
    def font(size):
        return ImageFont.truetype(str(args.font), size)

    def draw_image(t):
        if args.focus_a:
            i = int(np.searchsorted(arms["A"]["frame_steps"],t))
            return focus_frame(arms["A"], i, args.init, font)
        image = Image.new("RGB", (WIDTH, HEIGHT), "#14232d")
        draw = ImageDraw.Draw(image)
        def label(x, y, text, size=17, color="#e4edf0"):
            draw.text((x,y), text, font=font(size), fill=color, anchor="lt")
        label(24,18,"접시를 스토브 위에 놓기  |  실제 시뮬레이터 관측",31)
        label(24,68,f"동일 초기 상태 {args.init}  ·  시드 42  ·  IDM  ·  시뮬레이터 {hz:g} Hz  ·  영상은 {FPS} fps로 재생",21,"#bad1dc")
        for (arm, d), x in zip(arms.items(),X):
            index = int(np.searchsorted(d["frame_steps"], t, side="right")-1)
            step = int(d["frame_steps"][index])
            label(x,117,f"{arm}   {LABEL[arm]}",22)
            label(x,154,"외부 카메라",17,"#bad1dc")
            label(x+224,154,"손목 카메라",17,"#bad1dc")
            image.paste(Image.fromarray(d["frames"][index]), (x,182))
            status = ("성공" if bool(d["success"]) else "종료 · 목표 미충족") if step==int(d["n_steps"]) else "진행 중"
            label(x,424,f"행동 {step}  ·  {step/hz:.2f}초  ·  {status}",18)
            plate = d["plate_xyz"][step]
            z = 100*(plate[2]-d["plate_xyz"][0,2])
            xy = 100*np.linalg.norm(plate[:2]-d["stove_site_xyz"][step,:2])
            label(x,467,f"접시 높이 변화 {z:+.1f} cm   ·   목표 수평거리 {xy:.1f} cm",16)
            contacts = ("양쪽" if d["left_contact"][step] and d["right_contact"][step] else
                        "왼쪽" if d["left_contact"][step] else "오른쪽" if d["right_contact"][step] else "없음")
            stove = "있음" if d["stove_contact"][step] else "없음"
            label(x,504,f"접시 접촉   손가락 {contacts}   ·   스토브 {stove}",16,"#bad1dc")
        return image

    args.out.parent.mkdir(exist_ok=True, parents=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n",
           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1040x714" if args.focus_a else f"{WIDTH}x{HEIGHT}",
           "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            for t in common:
                process.stdin.write(draw_image(t).tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Movie encoding failed.")
    print(f"{args.out} ({len(common)} frames at {FPS} fps)")


if __name__ == "__main__":
    main()
