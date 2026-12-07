"""Compare the actual behavior after a verified, shared J3 lift in a specific developer reset."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def first(flag, start):
    ids = np.flatnonzero(flag[start:])
    return int(start + ids[0]) if len(ids) else None


def assess(file, baseline, source, probes):
    with np.load(file, allow_pickle=False) as z:
        fork = int(z["fork_step"])
        n = int(z["n_steps"])
        kind = str(z["suffix_policy"])
        if not np.array_equal(z["actions"][:fork], source["actions"][:fork]):
            raise ValueError("Executed prefix differs from J3.")
        if not np.array_equal(z["obj_pos"][:fork+1], source["obj_pos"][:fork+1]):
            raise ValueError("Physics prefix differs from J3.")
        for k in ("obj_pos", "goal", "has_scene_support", "left_fingerpad_contact","right_fingerpad_contact"):
            if not np.array_equal(z[k][:fork+1], baseline[k][:fork+1]):
                raise ValueError(f"Disagreeing pre-branch state: {k}.")
        for k in ("replan_rgb", "replan_state"):
            if not np.array_equal(z[k][0], baseline[k][0]):
                raise ValueError("Branch-point actor observation differs.")
        chunks = z["predicted_chunks"]
        steps = z["replan_steps"]
        if not np.array_equal(steps, np.arange(fork, n, 10)):
            raise ValueError("Missing policy update.")
        if not np.array_equal(z["actions"][fork:], np.concatenate([a[:min(10,n-s)] for s,a in zip(steps,chunks)])):
            raise ValueError("Executed actions differ from native model output.")
        probe = {"native": "identity", "PP": "paper_i2v", "FT":"trajectory_noise"}[kind]
        if probes is not None and not np.array_equal(probes[probe+"_action"], chunks[0]):
            raise ValueError("First actual branch proposal disagrees with previously measured same-state probe.")
        if z["goal"][:-1].any() or (not z["goal"][-1] and n != 400):
            raise ValueError("Invalid BDDL terminal condition.")
        xyz = z["obj_pos"][:,list(z["obj_names"]).index("plate_1")]
        d = 100*np.linalg.norm((xyz-z["stove_site_xyz"])[:,:2],axis=1)
        h = 100*(xyz[:,2]-xyz[0,2])
        l,r = z["left_fingerpad_contact"],z["right_fingerpad_contact"]
        finger = z["left_finger_contact"]|z["right_finger_contact"]
        airborne = (h>=3) & finger & ~z["has_scene_support"]
        let_go = first(~finger,fork+1)
        table = first(z["has_table_support"],fork+1)
        bilateral = airborne & l & r
        bilateral_loss = first(~bilateral,fork+1) if bilateral[fork] else None
        held_indices = np.flatnonzero(airborne & (np.arange(n+1) >= fork))
        bilateral_indices = np.flatnonzero(bilateral & (np.arange(n+1) >= fork))
        apertures = z["actions"][:, -1]
        return dict(method=kind, success=bool(z["goal"][-1]), horizon_from_reset=n,
                    historical_prefix_controls=fork, new_native_controls=n-fork,
                    first10_new_closed=int((apertures[fork:fork+10]>0).sum()),
                    first_new_open_command_at_action=int(fork + np.flatnonzero(apertures[fork:]<0)[0]) if np.any(apertures[fork:]<0) else None,
                    first_lost_both_finger_contacts=let_go, first_table_contact=table,
                    actual_command_leading_to_first_loss=None if let_go is None else float(apertures[let_go-1]),
                    last_contiguous_held_step=None if let_go is None else let_go-1,
                    distance_cm_last_contiguous_held_state=None if let_go is None else float(d[let_go-1]),
                    plate_height_rise_cm_at_fork=float(h[fork]), max_postfork_rise_cm=float(max(h[fork:])),
                    max_height_step=int(fork+np.argmax(h[fork:])), airborne_held_states_after_fork=int(airborne[fork:].sum()),
                    airborne_both_pads_states=int(len(bilateral_indices)),
                    **(dict(first_loss_of_bilateral_airborne_support=bilateral_loss,
                            closest_while_airborne_and_held_cm=float(d[held_indices].min()) if len(held_indices) else None,
                            closest_while_airborne_with_both_pads_cm=float(d[bilateral_indices].min()) if len(bilateral_indices) else None)
                       if fork == 300 else {}),
                    cook_region_distance_cm_at_fork=float(d[fork]), closest_cm=float(min(d[fork:])),
                    closest_step=int(fork + np.argmin(d[fork:])), final_cm=float(d[-1]),
                    stove_contacts=int(z["stove_contact"][fork:].sum()), current_lift_gate_replans=int(z["acquired"].sum()),
                    ft_held_object_and_gripper_replans=int(z["acquired"].sum()) if kind=="FT" else 0,
                    branch_rgb_sha256=hashlib.sha256(z["replan_rgb"][0].tobytes()).hexdigest(),
                    first32_same_as_matched_prior_model_probe=True if probes is not None else None,
                    source_sha256=str(z["source_sha256"]))


def render(branches, movie, font, methods, fork):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    sets = []
    for method, title in (("native", "기본 모델"), ("PP", "생성 영상 재예측 (P&P)"), ("FT", "이동 영역의 초기 잡음 (FreeTraj)")):
        if method not in methods:
            continue
        with np.load(branches / (method + ".npz"), allow_pickle=False) as z:
            xyz = z["obj_pos"][:, list(z["obj_names"]).index("plate_1")]
            sets.append(dict(title=title, ticks=z["frame_steps"], frames=z["frames"], goal=z["goal"],
                             l=z["left_fingerpad_contact"], r=z["right_fingerpad_contact"],
                             table=z["has_table_support"], h=(xyz[:,2]-xyz[0,2])*100,
                             distance=np.linalg.norm((xyz-z["stove_site_xyz"])[:,:2],axis=1)*100))
    ticks = sorted({int(t) for ds in sets for t in ds["ticks"] if t>=fork})
    width = 1392 if len(sets)==3 else 932
    fonts = {s:ImageFont.truetype(str(font),s) for s in (18,22,28)}
    args = [imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
            "-video_size",f"{width}x438","-framerate","4","-i","-","-an","-c:v","libx264","-threads","2",
            "-pix_fmt","yuv420p","-crf","19","-movflags","+faststart",str(movie)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in ticks:
            frame = Image.new("RGB",(width,438),"#152331")
            draw = ImageDraw.Draw(frame)
            draw.text((15,8),"들고 있던 접시를 화구까지 옮길 수 있었나?",font=fonts[28],fill="white")
            draw.text((15,50),f"실제 시뮬레이터  ·  동일한 {fork}개 행동 후 분기  ·  제어 {t}/400  ·  왼쪽은 외부, 오른쪽은 손목 카메라",
                      font=fonts[18],fill="#b9d9e3")
            for j,s in enumerate(sets):
                x = 15 + 461*j
                i = np.searchsorted(s["ticks"],t,side="right")-1
                st = int(s["ticks"][i])
                draw.text((x,85),s["title"],font=fonts[22],fill="white")
                frame.paste(Image.fromarray(s["frames"][i]),(x,120))
                draw.text((x,352),f'접시 높이 {s["h"][st]:+.1f} cm   ·   화구까지 {s["distance"][st]:.1f} cm',font=fonts[18],fill="white")
                state = "성공" if s["goal"][st] else "종료·실패" if st==400 else "진행 중"
                draw.text((x,385),f'패드 좌/우 {int(s["l"][st])}/{int(s["r"][st])}   ·   탁자 접촉 {"있음" if s["table"][st] else "없음"}   ·   {state}',
                          font=fonts[18],fill="#a3e2d5")
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Could not encode the physical comparison.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branches", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--probe", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--movie", type=Path)
    p.add_argument("--font", type=Path)
    a = p.parse_args()
    if a.out.is_symlink() or a.out.exists():
        raise FileExistsError(a.out)
    if a.movie is not None:
        if a.movie.is_symlink() or a.movie.exists():
            raise FileExistsError(a.movie)
        if a.font is None:
            p.error("The Korean film requires a Korean font.")
    with ExitStack() as stack:
        src = stack.enter_context(np.load(a.source, allow_pickle=False))
        base = stack.enter_context(np.load(a.branches/"native.npz", allow_pickle=False))
        fork = int(base["fork_step"])
        if fork not in (190,300) or (fork == 190 and not a.probe):
            p.error("Use the registered fork and provide its independent same-observation reference for 190.")
        probes = stack.enter_context(np.load(a.probe,allow_pickle=False)) if a.probe else None
        methods = ("native","PP","FT") if fork == 190 else ("native","PP")
        rows = [assess(a.branches/(m+".npz"),base,src,probes) for m in methods]
        if fork == 300 and not (base["left_fingerpad_contact"][fork] and base["right_fingerpad_contact"][fork]):
            raise ValueError("Bilateral contact absent in the registered t300 fork.")
    for item in rows:
        replay = a.branches / (item["method"] + "_replayed.json")
        if replay.is_file():
            item["full_reset_replay"] = json.loads(replay.read_text())
    report = dict(scope="One selected historical developer reset, matched physical prefix. Excluded from independent initial-state success estimates.",
                  task="Put the plate on the stove", init=3, seed=42,
                  held_at_fork=("both fingers, right pad only; no environmental support" if fork==190 else
                                "both fingers and both pads in live contact; no environmental support"),
                  policies=rows)
    if fork == 300:
        registration = json.loads((a.branches/"registration.json").read_text())
        if (registration["selected_step"], registration["methods"], registration["reference_file_sha256"]) != (
            fork, list(methods), rows[0]["source_sha256"]):
            raise ValueError("The saved preregistration differs from the completed branch.")
        report["selection"] = registration
    with a.out.open("x") as out:
        json.dump(report,out,allow_nan=False,indent=2)
        out.write("\n")
    if a.movie:
        render(a.branches,a.movie,a.font,methods,fork)


if __name__ == "__main__":
    main()
