"""Summarize plan C's predicted plate tracking against the next measured replan."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def summarize(paths):
    counts=dict(episodes=len(paths), plans=0, corrected_plans=0, two_pass_plans=0, fallback_plans=0,
                reused_pilot_plans=0, final_match_reliable=0, final_evaluable_slots=0,
                reliable_both_same_current=0, reliable_some_same_current=0, fallback_both_slots=0,
                evaluated_next_replans=0, eligible_next_replans=0)
    slots=[dict(slot=i, bins=[1,2,3,4] if i==1 else [5,6,7,8], plans=0,
                pilot_reliable=0, changed_cell=0, final_reliable=0, matched_given_final_reliable=0,
                changed_final_reliable=0, changed_matched_final_reliable=0)
           for i in (1,2)]
    errors=[]
    times=[]
    tracking_failures={}
    cases=[]
    episode_counts=[]
    slot_shifts=[[],[]]
    corrected_shifts=[]
    boundary_distances=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as episode:
            if str(episode["arm"])!="C":
                raise ValueError(f"Expected arm C at {path}")
            plans=[json.loads(s) for s in episode["guidance_json"]]
            steps=episode["replan_steps"]
            init=int(episode["init_idx"])
            success=bool(episode["success"])
            frame_steps=set(episode["frame_steps"].tolist())
            c_chunks=episode["predicted_chunks"]
        paired_path=path.parent.parent/"B"/path.name
        paired_chunks_equal=None
        if paired_path.is_file():
            with np.load(paired_path,allow_pickle=False) as paired:
                paired_chunks_equal=bool(np.array_equal(c_chunks,paired["predicted_chunks"]))
        since={k:counts[k] for k in ("plans","corrected_plans","fallback_plans","evaluated_next_replans")}
        for i,plan in enumerate(plans):
            counts["plans"]+=1
            track=plan["tracking"]
            counts["corrected_plans"]+=int(any(track["changed_slots"][1:]))
            counts["fallback_plans"]+=int(track["fallback"])
            counts["reused_pilot_plans"]+=int(plan["final_reused_preview"])
            counts["two_pass_plans"]+=int(plan["model_passes"]==2)
            times.append(plan["seconds"])
            for f in range(1,9):
                if not track["accepted"][f]:
                    reason=track["frame_reason"][f]
                    tracking_failures[reason]=tracking_failures.get(reason,0)+1
            final=plan["final_plate_tracking"]
            reliable_slots=0
            for j,record in enumerate(slots,start=1):
                record["plans"]+=1
                reliable=int(sum(track["accepted"][f] for f in record["bins"])>=3)
                record["pilot_reliable"]+=reliable
                reliable_slots+=reliable
                if reliable:
                    xy=np.asarray(plan["plate_uv"])
                    predicted_xy=np.asarray(track["centers"][j])
                    shift=float(np.linalg.norm(predicted_xy-xy))
                    slot_shifts[j-1].append(shift)
                    if track["changed_slots"][j]:
                        corrected_shifts.append(shift)
                        # Report distance to a boundary on the axis which changed.
                        axes=np.floor(xy/32)!=np.floor(predicted_xy/32)
                        phase=np.mod(xy[axes],32)
                        boundary_distances.append(float(np.minimum(phase,32-phase).min()))
                record["changed_cell"]+=int(track["changed_slots"][j])
                fin=int(plan["final_slot_track_reliable"][j])
                match=int(fin and plan["final_slot_cell_match"][j])
                record["final_reliable"]+=fin
                record["matched_given_final_reliable"]+=match
                if track["changed_slots"][j]:
                    record["changed_final_reliable"]+=fin
                    record["changed_matched_final_reliable"]+=match
                counts["final_evaluable_slots"]+=fin
                counts["final_match_reliable"]+=match
            if reliable_slots==0:
                counts["fallback_both_slots"]+=1
            if plan["final_reused_preview"]:
                counts["reliable_both_same_current"]+=int(reliable_slots==2)
                counts["reliable_some_same_current"]+=int(reliable_slots>0)
            if i+1>=len(plans) or int(steps[i+1]-steps[i])!=10:
                continue
            counts["eligible_next_replans"]+=1
            if plans[i+1]["plate_uv"] is None or plan["plate_uv"] is None or not (final["accepted"][2] and final["accepted"][3]):
                continue
            # 1 predicted video frame per 4 executable actions; interpolate 8 and
            # 12 for a diagnostic at the real replan after the first 10 actions.
            # The 12-action point is a prediction, never a future simulator input.
            expected=(np.asarray(final["frame_uv"][2])+np.asarray(final["frame_uv"][3]))*0.5
            now=np.asarray(plan["plate_uv"]); actual=np.asarray(plans[i+1]["plate_uv"])
            shift=float(np.linalg.norm(actual-now))
            error=float(np.linalg.norm(expected-actual))
            errors.append((error,shift))
            counts["evaluated_next_replans"]+=1
            if int(steps[i+1]) in frame_steps:
                cases.append(dict(init=init,success=success,step=int(steps[i]),next_step=int(steps[i+1]),
                                  previous_uv=now.tolist(),predicted_uv=expected.tolist(),observed_uv=actual.tolist(),
                                  measured_motion_px=shift,forecast_error_px=error,plate_cells=plan["plate_cells"],
                                  max_pilot_slot_shift_px=max(float(np.linalg.norm(np.asarray(c)-now)) for c in track["centers"])))
        episode_counts.append(dict(init=init,success=success,all_action_chunks_equal_paired_B=paired_chunks_equal,
                                   **{k:counts[k]-v for k,v in since.items()}))
    for record,shift in zip(slots,slot_shifts):
        record["reliable_pilot_median_center_displacement_px"]=(dict(
            n=len(shift),median=float(np.median(shift)),p95=float(np.percentile(shift,95)),maximum=float(max(shift))
        ) if shift else {"n":0})
    def comparison(pairs):
        if not pairs: return dict(n=0)
        prediction,persistence=np.asarray(pairs).T
        return dict(n=len(pairs),median_predicted_error_px=float(np.median(prediction)),
                    median_static_error_px=float(np.median(persistence)),
                    mean_predicted_error_px=float(np.mean(prediction)),
                    mean_static_error_px=float(np.mean(persistence)),
                    maximum_predicted_error_px=float(np.max(prediction)),
                    maximum_static_error_px=float(np.max(persistence)),
                    predicted_strictly_closer=int((prediction<persistence).sum()))
    def spread(observed):
        return (dict(n=len(observed),minimum=float(min(observed)),median=float(np.median(observed)),maximum=float(max(observed)))
                if observed else {"n":0})
    # Illustrative cases selected by an explicit rule. Overall error statistics
    # above use every eligible forecast, including those not rendered here.
    panel_cases=[]
    for success in (True,False):
        group=[c for c in cases if c["success"]==success]
        if group:
            selection=max(group,key=lambda c:c["measured_motion_px"])
            panel_cases.append(dict(selection,selection="Largest measured ten-action image-plane shift in this outcome"))
    if len(panel_cases)==1:
        remaining=[c for c in cases if c["init"]!=panel_cases[0]["init"]]
        changed=[c for c in cases if any(s!=c["plate_cells"][0] for s in c["plate_cells"][1:])
                 and (c["init"],c["step"])!=(panel_cases[0]["init"],panel_cases[0]["step"])]
        if changed:
            other_initial=[c for c in changed if c["init"]!=panel_cases[0]["init"]]
            panel_cases.append(dict(max(other_initial or changed,key=lambda c:c["max_pilot_slot_shift_px"]),
                                    selection="Largest pilot displacement that crossed a grid boundary, preferring a different initial state"))
        elif remaining:
            panel_cases.append(dict(max(remaining,key=lambda c:c["forecast_error_px"]),
                                    selection="Largest forecast error in another initial state"))
    return dict(counts=counts, slots=slots, per_episode=episode_counts, representative_cases=panel_cases,
                rejected_pilot_frames_by_reason=tracking_failures,
                corrected_slot_shift_px=spread(corrected_shifts),
                corrected_slot_current_distance_to_crossed_boundary_px=spread(boundary_distances),
                figure_case_eligibility="Only reliable final centers at forecast frames 2 and 3 and a recorded real RGB image at the exact next replan.",
                plan_seconds=dict(mean=float(np.mean(times)),median=float(np.median(times))) if times else {},
                next_replan_all=comparison(errors),
                next_replan_observed_movement_gt_2px=comparison([pair for pair in errors if pair[1]>2.]),
                alignment="For a ten-action executed prefix, linearly interpolate final predicted plate centers at video frames 2 and 3 (8/12 actions); compare with current physical body projection on the next real feedback. Only two reliable frame tracks enter. Static reference keeps the previous physical projection.",
                scope="Future slots use current segmentation only, prediction/projection in the 224px agentview. Cell matches conditioned on a reliable track in the final generated video. Terminal plans lack a next feedback point.")


def render_cases(rollouts, selected, output, font_path):
    """Draw final predicted coordinates on the actual next observation for the selected plans."""
    from PIL import Image, ImageDraw, ImageFont

    if not selected:
        raise ValueError("No sample has reliable forecast coordinates and an exactly aligned saved observation.")
    font=ImageFont.truetype(font_path,21)
    small=ImageFont.truetype(font_path,17)
    bold=ImageFont.truetype(font_path,31)
    width=1060
    header=136
    row_h=315
    canvas=Image.new("RGB",(width,header+row_h*len(selected)), "#101722")
    d=ImageDraw.Draw(canvas)
    d.text((30,12),"생성 영상에서 예측한 접시 위치와 다음 실제 관측",font=bold,fill="white")
    d.text((30,62),"조건 C  |  접시와 화구에 지역 +3, 미래 구간의 접시 위치를 생성 영상에서 추적",font=font,fill="#e6ebef")
    d.text((30,99),"왼쪽은 행동 10개 후의 실제 외부 카메라 영상입니다. 가운데는 흰색 상자 영역을 확대한 모습입니다.",font=small,fill="#aec3d5")
    colors=["#54b6ff","#ffb24c","#65f1b8"]
    for index,case in enumerate(selected):
        with np.load(rollouts/'C'/f"init{case['init']:02}.npz",allow_pickle=False) as data:
            j=int(np.flatnonzero(data["frame_steps"]==case["next_step"])[0])
            frame=Image.fromarray(data["frames"][j,:,:224])
        top=header+index*row_h
        positions=np.array([case[k] for k in ("previous_uv","predicted_uv","observed_uv")])
        center=positions.mean(axis=0)
        half=int(max(20,np.ceil(np.abs(positions-center).max()+10)))
        left=int(np.clip(np.floor(center[0]-half),0,max(0,224-2*half)))
        upper=int(np.clip(np.floor(center[1]-half),0,max(0,224-2*half)))
        crop=frame.crop((left,upper,left+2*half,upper+2*half)).resize((252,252),Image.Resampling.BICUBIC)
        photo=frame.resize((252,252),Image.Resampling.BICUBIC)
        sample=ImageDraw.Draw(photo)
        sample.rectangle((left*252/224,upper*252/224,(left+2*half)*252/224,(upper+2*half)*252/224),outline="white",width=2)
        canvas.paste(photo,(30,top))
        canvas.paste(crop,(300,top))
        for marker,(u,v) in enumerate(positions):
            x=300+(u-left+.5)*252/(2*half)
            y=top+(v-upper+.5)*252/(2*half)
            draw_marker(d,marker,x,y,colors[marker])
        tx=580
        d.text((tx,top),f"초기상태 {case['init']}   |   {'성공' if case['success'] else '실패'}",font=bold,fill="white")
        d.text((tx,top+48),f"실행 스텝 {case['step']} → {case['next_step']}",font=font,fill="#d9e1e8")
        d.text((tx,top+82),f"실제 접시 이동 거리   {case['measured_motion_px']:.2f} px",font=font,fill="#d9e1e8")
        d.text((tx,top+113),f"생성 영상의 예측 오차   {case['forecast_error_px']:.2f} px",font=font,fill="#d9e1e8")
        for marker,label in enumerate(("이전 실제 접시 중심","생성 영상에서 예측한 행동 10개 후 중심","새로 관측한 실제 접시 중심")):
            y=top+159+marker*30
            draw_marker(d,marker,tx+12,y+10,colors[marker])
            d.text((tx+34,y),label,font=small,fill=colors[marker])
        captions={"Largest measured":"실제 다음 RGB가 저장된 신뢰 추적 구간 중 이 결과군에서 실제 이동이 가장 컸던 사례",
                  "Largest pilot":"격자 경계를 넘은 예측 중 이동이 가장 컸던 사례 (다른 초기상태 우선)",
                  "Largest forecast":"다른 초기상태 중 생성 영상의 예측 오차가 가장 컸던 사례"}
        caption=next(v for k,v in captions.items() if case["selection"].startswith(k))
        d.text((30,top+258),caption+"  ·  224 × 224 모델 입력 기준",font=small,fill="#b7c2ce")
        cells=" → ".join(f"({r}, {c})" for r,c in case["plate_cells"])
        d.text((30,top+285),f"모델의 접시 강조 중심 (행, 열 / 0부터)    {cells}   |   예측 구간 중심의 최대 이동  {case['max_pilot_slot_shift_px']:.2f} px",font=small,fill="#d8e0e7")
    with output.open("xb") as stream:
        canvas.save(stream,format="PNG")


def draw_marker(draw,marker,x,y,color):
    for layer,width in (("#14202c",6),(color,3)):
        if marker==0:
            draw.ellipse((x-10,y-10,x+10,y+10),outline=layer,width=width)
        elif marker==1:
            for sign in (-1,1):
                draw.line((x-7,y-sign*7,x+7,y+sign*7),fill=layer,width=width)
        else:
            draw.ellipse((x-3,y-3,x+3,y+3),fill=layer)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts",type=Path,help="Directory containing per-arm C/initXX.npz.")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--figure",type=Path,help="Optional PNG with measured and predicted centers in selected cases.")
    parser.add_argument("--font",default=os.environ.get("WAM_KOREAN_FONT","NotoSansCJK-Regular.ttc"),
                        help="Korean TrueType/OpenType font for the optional figure.")
    args=parser.parse_args()
    if args.out.is_symlink() or args.out.exists():
        raise FileExistsError(args.out)
    if args.figure and (args.figure.is_symlink() or args.figure.exists() or args.figure.absolute()==args.out.absolute()):
        raise FileExistsError(args.figure)
    paths=sorted((args.rollouts/'C').glob('init*.npz'))
    if not paths:
        raise FileNotFoundError("No completed C episode.")
    result=summarize(paths)
    if args.figure:
        args.figure.parent.mkdir(parents=True,exist_ok=True)
        render_cases(args.rollouts,result["representative_cases"],args.figure,args.font)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(result["counts"]))


if __name__=="__main__":
    main()
