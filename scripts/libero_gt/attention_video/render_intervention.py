"""Show the same seeded IDM prediction before and after a measured text-attention intervention."""
import argparse
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render import latent_for_frame, word_winners

WIDTH, HEIGHT = 1440, 920
PANEL, TOP = 440, 185
COLUMN = (36, 500, 964)
INK, MUTED, PALE = "#152b39", "#435b67", "#e5eef1"
NEG = np.array([16, 82, 166])
NEUTRAL = np.array([244, 245, 235])
POS = np.array([191, 49, 8])
PZERO, PMAX = np.array([236, 246, 246]), np.array([4, 72, 103])
NAMES = ("base", "global", "weak", "spatial", "negative")
LABELS = {"base":"기본", "global":"전역 +2", "weak":"전역 +2 · 주변 +3", "spatial":"전역 0 · 주변 +3", "negative":"전역 −2 · 주변 +3"}
RGB_KEYS = {"base":"rgb", "global":"rgb_global", "weak":"rgb_injected",
            "spatial":"rgb_spatial", "negative":"rgb_negative"}


def analyse(bundle):
    m = json.loads(bundle["metadata"].item())
    intervention = m["intervention"]
    indices = intervention["positions"]
    slots = {"base": "probability", "global": "probability_global", "weak": "probability_injected",
             "spatial":"probability_spatial","negative":"probability_negative"}
    grid = {name: 100 * bundle[key][:, :, :7, :][..., indices].sum(-1) for name, key in slots.items()}
    if any(v.shape != (3,7,7) or not np.isfinite(v).all() for v in grid.values()):
        raise ValueError("Invalid three-latent agentview probabilities.")
    deltas = {name:grid[name] - grid["base"] for name in NAMES[1:]}
    delta = deltas["weak"]
    u, v = intervention["coordinate"]["uv"]
    cy, cx = int(v // 32), int(u // 32)
    rr, cc = np.indices((7,7))
    region = (abs(rr-cy) <= 1) & (abs(cc-cx) <= 1)
    winners = {}
    for name, key in slots.items():
        winners[name] = {}
        for scope in ["instruction", "prompt"]:
            words, ids, _ = word_winners(bundle[key], m, scope)
            word_id, = [i for i, item in enumerate(words) if item["positions"] == indices]
            winners[name][scope] = ids[:, :, :7] == word_id

    def summary(times):
        data = {}
        for name in NAMES:
            a = grid[name][times]
            data[name] = {}
            for key, mask in [("near",region),("outside",~region)]:
                data[name][key] = dict(mean_pct=float(a[:,mask].mean()),
                    cells=int(a[:,mask].size), top1_instruction=int(winners[name]["instruction"][times][:,mask].sum()),
                    top1_prompt=int(winners[name]["prompt"][times][:,mask].sum()))
        return data

    peak = np.unravel_index(np.argmax(delta), delta.shape)
    info = dict(condition=m["condition"], seed=m["seed"], instruction=m["instruction"],
        coordinate=intervention["coordinate"], target_word=intervention["word"],
        target_context_positions=indices, context_size=int(bundle["probability"].shape[-1]),
        step_count=m["steps"], video_blocks=m["blocks"], heads_per_block=24,
        per_block_calls_weak=intervention["block_calls"], per_block_calls_global=m["global_control"]["block_calls"],
        max_abs_hook_vs_baseline=m["max_abs_hook_vs_baseline"],
        max_abs_hook_vs_native_weak=m["max_abs_hook_vs_native_injection"],
        units="Probability percent of the original full context. Each delta is its condition minus baseline in percentage points. Unqualified signed_pp and per_time_delta refer to the weak condition.",
        region_definition="Chebyshev radius 1 around the fixed initial projected target cell, on agentview.",
        spatial_cells=dict(near=int(region.sum()), outside=int((~region).sum())),
        controls={"base":[0,0],"global":[2,0],"weak":[2,3],"spatial":[0,3],"negative":[-2,3]}, pooled=summary(slice(None)),
        by_time=[summary(slice(t,t+1)) for t in range(3)],
        frame_groups=[[0],[1,2,3,4],[5,6,7,8]], signed_pp_min=float(delta.min()),
        signed_pp_max=float(delta.max()), signed_pp_max_latent_row_col=list(map(int,peak)),
        per_time_delta=[dict(mean_pp=float(a.mean()), min_pp=float(a.min()), max_pp=float(a.max()),
            near_mean_pp=float(a[region].mean()), outside_mean_pp=float(a[~region].mean())) for a in delta],
        movie=dict(fps=4, timing="4 arms, each with 6 introductory stills and 9 real frames, followed by 24 summary frames", frames=84, order=["weak","global","spatial","negative"]),
        predicted_rgb_mean_abs_difference_0_255=[float(v) for v in abs(bundle["rgb"][:,:,:224].astype(float)
                                                            -bundle["rgb_injected"][:,:,:224]).mean((1,2,3))])
    info["per_condition_delta"] = {}
    for name, data in deltas.items():
        info["per_condition_delta"][name] = []
        for plane in data:
            r,c = np.unravel_index(plane.argmax(), plane.shape)
            info["per_condition_delta"][name].append(dict(near_mean_pp=float(plane[region].mean()),
                outside_mean_pp=float(plane[~region].mean()), min_pp=float(plane.min()),
                max_pp=float(plane.max()), max_row_col=[int(r),int(c)], positive_cells=int((plane>0).sum()),
                negative_cells=int((plane<0).sum())))
    info["max_abs_hook_vs_native_spatial"] = m["max_abs_hook_vs_native_spatial"]
    info["max_abs_hook_vs_native_negative"] = m["max_abs_hook_vs_native_negative"]
    info["per_block_calls_spatial"] = m["spatial_control"]["block_calls"]
    info["per_block_calls_negative"] = m["negative_control"]["block_calls"]
    info["predicted_rgb_mean_abs_difference_by_condition"] = {
        name:abs(bundle["rgb"][:,:,:224].astype(float)-bundle[RGB_KEYS[name]][:,:,:224]).mean((1,2,3)).tolist()
        for name in NAMES[1:]}
    return m, grid, deltas, region, info


def interpolate(left, right, value):
    return tuple(np.rint(left*(1-value) + right*value).astype(int))


def visual_strength(value, limit):
    # The same monotonic scale retains visibility from hundredths to multiple pp.
    return min(1., math.asinh(abs(value)/0.1) / math.asinh(limit/0.1))


def delta_color(value, limit):
    return interpolate(NEUTRAL, NEG if value < 0 else POS, visual_strength(value,limit))


def render_movie(bundle, font_path, movie, info, grid, deltas, region, preview):
    @lru_cache(maxsize=32)
    def font(size):
        return ImageFont.truetype(str(font_path), size)

    def label(d, xy, string, size=23, fill=INK, anchor=None, stroke=0):
        d.text(xy, string, font=font(size), fill=fill, anchor=anchor,
               stroke_width=stroke, stroke_fill="#182830")

    cols = COLUMN
    signed_limit = max(1, math.ceil(max(abs(delta).max() for delta in deltas.values())))
    prob_limit = max(1, math.ceil(max(g.max() for g in grid.values())))
    info.update(signed_color_limit_pp=signed_limit, probability_color_limit_pct=prob_limit,
                color_mapping="fixed asinh(abs(value)/0.1) / asinh(limit/0.1), all times and all conditions")
    rlo, clo = np.argwhere(region).min(0)
    rhi, chi = np.argwhere(region).max(0) + 1
    def region_box(d, x, y, side):
        d.rectangle((x+round(clo*side/7),y+round(rlo*side/7),x+round(chi*side/7)-1,y+round(rhi*side/7)-1),
                    outline="#0c2830",width=5)
        d.rectangle((x+round(clo*side/7),y+round(rlo*side/7),x+round(chi*side/7)-1,y+round(rhi*side/7)-1),
                    outline="#edffeb",width=2)

    def probability_map(d, x, y, data):
        side=154
        for row,col in np.ndindex(7,7):
            xx=x+col*22; yy=y+row*22
            d.rectangle((xx,yy,xx+21,yy+21), fill=interpolate(PZERO,PMAX,visual_strength(data[row,col],prob_limit)))
        region_box(d,x,y,side)

    def canvas():
        image=Image.new("RGB",(WIDTH,HEIGHT),"#f4f7f7")
        return image,ImageDraw.Draw(image)
    def header(d, step):
        label(d,(36,13),'지시를 강조하면, 로봇의 예측은 어떻게 달라질까?',38)
        label(d,(36,74),'“Put the plate on the stove”   ·   동일한 관측과 노이즈 시드 42   ·   agentview',22,MUTED)
        label(d,(1404,33),step,21,"#09536b","ra")
        d.line((36,119,1404,119),fill="#b8c9cc",width=2)
    def picture(image, d, index, rgb, heat, field=None):
        x=cols[index]; img=Image.fromarray(rgb).resize((PANEL,PANEL),Image.Resampling.BILINEAR)
        if field is not None:
            pixels=np.asarray(img).astype(float)
            for row,col in np.ndindex(7,7):
                a,b=round(row*PANEL/7),round((row+1)*PANEL/7)
                c,e=round(col*PANEL/7),round((col+1)*PANEL/7)
                color=delta_color(field[row,col],signed_limit)
                pixels[a:b,c:e]=pixels[a:b,c:e]*0.30+np.array(color)*0.70
            img=Image.fromarray(np.rint(pixels).astype(np.uint8))
        else:
            pixels = np.array(img, float)
            for row,col in np.ndindex(7,7):
                a,b = round(row*PANEL/7),round((row+1)*PANEL/7)
                c,e = round(col*PANEL/7),round((col+1)*PANEL/7)
                alpha = 0.80 * visual_strength(heat[row,col],prob_limit)
                pixels[a:b,c:e] = (1-alpha)*pixels[a:b,c:e] + alpha*np.array([0,193,189])
            img = Image.fromarray(np.rint(pixels).astype(np.uint8))
        image.paste(img,(x,TOP))
        if field is not None:
            for row,col in np.ndindex(7,7):
                px=x+round((col+.5)*PANEL/7); py=TOP+round((row+.5)*PANEL/7)
                label(d,(px,py),(f"{field[row,col]:+.2f}" if abs(field[row,col]) < 1 else f"{field[row,col]:+.1f}"),16,"white","mm",1)
            region_box(d,x,TOP,PANEL)

    def frame(i, mode, phase):
        delta = deltas[mode]
        t=latent_for_frame(i)
        image,d=canvas();header(d,phase)
        for x,title in zip(cols,['기본 예측  ·  plate 확률',LABELS[mode]+'  ·  plate 확률','측정한 확률 차이  ·  개입 후 − 기본']):
            label(d,(x,133),title,25)
        current = bundle[RGB_KEYS[mode]][i,:,:224]
        picture(image,d,0,bundle['rgb'][i,:,:224],grid['base'][t])
        picture(image,d,1,current,grid[mode][t])
        picture(image,d,2,current,None,delta[t])
        for x,key,title in zip(cols[:2],['base',mode],['기본 plate 확률','개입 후 plate 확률']):
            label(d,(x,647),title,22)
            probability_map(d,x,688,grid[key][t])
            record=info['by_time'][t][key]
            label(d,(x+174,697),f"흰 테두리 안   {record['near']['mean_pct']:.2f}%",20)
            label(d,(x+174,740),f"테두리 밖       {record['outside']['mean_pct']:.2f}%",20)
            label(d,(x+174,781),'공통 색 눈금 (%)',16,MUTED)
            for j in range(215):
                col = interpolate(PZERO, PMAX, j/214)
                d.line((x+174+j,814,x+174+j,823),fill=col)
            for val in (0,0.1,1,prob_limit):
                px = x+174+round(214*visual_strength(val,prob_limit))
                label(d,(px,827),f'{val:g}',13,MUTED,'ma')
        x=cols[2]
        label(d,(x,647),'변화량 색 눈금  ·  %p',22)
        for j in range(PANEL):
            value=0.1*math.sinh((2*j/(PANEL-1)-1)*math.asinh(signed_limit/0.1))
            d.line((x+j,696,x+j,717),fill=delta_color(value,signed_limit))
        for val in (-signed_limit,-1,-0.1,0,0.1,1,signed_limit):
            pos = 0 if val == 0 else math.copysign(visual_strength(val,signed_limit),val)
            px=x+round((pos+1)*0.5*(PANEL-1))
            txt = '0' if val == 0 else f'{val:+g}'
            if val == -signed_limit: txt += ' 감소'
            if val == signed_limit: txt += ' 증가'
            anchor = 'la' if val == -signed_limit else ('ra' if val == signed_limit else 'ma')
            label(d,(px,724),txt,15,MUTED,anchor)
        label(d,(x,779),'흰 테두리 = 접시 중심 주변 3×3칸',19)
        label(d,(x,815),'비선형 색 눈금  ·  숫자는 실제 확률 차이',18,MUTED)
        d.line((36,864,1404,864),fill='#b8c9cc',width=2)
        when='첫 관측 복원' if i==0 else '예측한 미래'
        label(d,(36,874),f'프레임 {i}/8   ·   {when}   ·   attention 시간 구간 {t+1}/3',19)
        label(d,(1404,874),'RGB 위 청록색  ·  plate 확률이 클수록 진하게 표시',18,MUTED,'ra')
        return image

    def summary():
        image,d=canvas(); header(d,'결과 요약')
        label(d,(36,152),'접시 주변과 그 밖에서 plate 확률을 따로 비교했습니다.',33)
        label(d,(36,218),'정면 7×7 격자 × 세 시간 구간의 평균. 동일한 시점·칸에서 다섯 조건을 비교했습니다.',22,MUTED)
        widths=[(40,'조건'),(610,'주변 9칸 평균'),(865,'밖 40칸 평균'),(1150,'plate가 1위인 칸')]
        for x,txt in widths: label(d,(x,304),txt,22,MUTED)
        for idx,key in enumerate(NAMES):
            name=LABELS[key]
            y=367+67*idx
            d.line((36,y-15,1404,y-15),fill='#bacacc',width=2)
            record=info['pooled'][key]
            total=record['near']['top1_instruction']+record['outside']['top1_instruction']
            for x,txt in [(40,name),(610,f"{record['near']['mean_pct']:.2f}%"),(865,f"{record['outside']['mean_pct']:.2f}%"),(1150,f'{total} / 147')]:
                label(d,(x,y),txt,27)
        weak = info['pooled']['weak']['outside']['mean_pct'] - info['pooled']['base']['outside']['mean_pct']
        negative = info['pooled']['negative']['outside']['mean_pct'] - info['pooled']['base']['outside']['mean_pct']
        label(d,(36,720),f"테두리 밖 변화   |   전역 +2 · 주변 +3   {weak:+.2f}%p      전역 −2 · 주변 +3   {negative:+.2f}%p",25,'#934218')
        label(d,(36,785),'1위는 지시문 단어끼리 비교한 결과입니다. +2, +3, −2는 정규화 전 점수에 더한 값입니다.',21)
        label(d,(36,842),'격자는 단어 확률을 나타냅니다. 화면에 보이는 접시 개수나 과제 성공률을 의미하지 않습니다.',20,MUTED)
        return image

    frames=[]
    for n,mode in enumerate(info['movie']['order'],1):
        first = frame(0,mode,f"조건 {n}/4   ·   {LABELS[mode]}")
        frames.extend([first]*6)
        for i in range(9):
            image = frame(i,mode,f"조건 {n}/4   ·   {LABELS[mode]}")
            frames.append(image)
            if preview and mode == "negative" and i == 5:
                with preview.open("xb") as stream:
                    image.save(stream,format="PNG")
    frames.extend([summary()]*24)
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-n','-f','rawvideo',
             '-pixel_format','rgb24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate','4','-i','pipe:0','-an',
             '-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as p:
        try:
            for im in frames: p.stdin.write(im.tobytes())
        finally:
            p.stdin.close()
        if p.wait(): raise RuntimeError('FFmpeg encoding failed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True);p.add_argument('--preview',type=Path)
    p.add_argument('--font',default=os.environ.get('WAM_KOREAN_FONT','NotoSansCJK-Regular.ttc'))
    a=p.parse_args()
    outputs=[path for path in (a.out,a.metadata,a.preview) if path is not None]
    if len({path.absolute() for path in outputs}) != len(outputs): raise ValueError('Select distinct outputs.')
    for path in outputs:
        if path.exists() or path.is_symlink(): raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
    with np.load(a.capture,allow_pickle=False) as saved:
        bundle={k:saved[k] for k in saved.files}
    _,grid,delta,region,info=analyse(bundle)
    render_movie(bundle,a.font,a.out,info,grid,delta,region,a.preview)
    with a.metadata.open('x') as stream: json.dump(info,stream,indent=2,ensure_ascii=False);stream.write('\n')
    print(a.out)

if __name__=='__main__':
    main()
