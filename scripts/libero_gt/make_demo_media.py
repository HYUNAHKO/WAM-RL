"""Demo media for the interim share: imagined video (stitched chunks at env steps 0 / 30 / 60) next to the real
closed-loop rollout (idm_instructed, init 0). Green ring = object named in the changed instruction, red = object of
the trained task. Outputs results/libero_gt/demo/{<case>.mp4, grid.mp4, summary.png}."""
import json
import os

import cv2
import imageio
import numpy as np
import pandas as pd

from lp_common import WAM_ROOT

R = os.path.join(WAM_ROOT, "results", "libero_gt")
OUT = os.path.join(R, "demo")
CASES = [("put_the_bowl_on_the_stove", "IGNORED"), ("pick_up_the_ketchup_and_place_it_in_the_basket", "IGNORED"),
         ("put_the_bowl_on_the_plate", "FOLLOWED (task not finished)"),
         ("pick_up_the_cream_cheese_and_place_it_in_the_basket", "FOLLOWED (success)")]
S, G, RD, F = 2, (40, 200, 60), (230, 50, 50), cv2.FONT_HERSHEY_SIMPLEX


def txt(img, s, xy, col=(255, 255, 255), sc=0.5, th=1):
    cv2.putText(img, s, xy, F, sc, col, th, cv2.LINE_AA)


def panel(fr, pI, pO, label, dim=False):
    im = cv2.resize(fr, (224 * S, 224 * S), interpolation=cv2.INTER_CUBIC)
    if dim:
        im = (im * 0.45).astype(np.uint8)
    for p, c in ((pI, G), (pO, RD)):
        cv2.circle(im, (int(p[0] * S), int(p[1] * S)), 16, c, 2, cv2.LINE_AA)
    cv2.rectangle(im, (0, 0), (224 * S, 22), (0, 0, 0), -1)
    txt(im, label, (6, 16))
    return im


def build(task, verdict, df, max_steps=280):
    r = df.loc[task]
    z = np.load(os.path.join(R, "rollouts", "idm_instructed", f"{r.suite}__{task}__init00.npz"))
    pI, pO = json.loads(r.first_reach_instructed_uv), json.loads(r.first_reach_original_uv)
    steps = list(z["imag_step"])
    iv = {s: z["imag_video"][steps.index(s)][:, :, :224] for s in (0, 30, 60)}
    n = min(len(z["frames"]), max_steps // 4)
    frames = []
    for j in range(n):
        s = 4 * j
        live = s <= 92
        im = iv[0][min(s // 4, 7)] if s < 30 else iv[30][min((s - 30) // 4, 7)] if s < 60 else iv[60][min((s - 60) // 4, 8)]
        a = panel(im, pI, pO, "IMAGINED by the model" if live else "IMAGINED (ended)", dim=not live)
        b = panel(z["frames"][j], pI, pO, f"REAL rollout  step {s}")
        body = np.concatenate([a, np.full((224 * S, 6, 3), 255, np.uint8), b], 1)
        head = np.zeros((70, body.shape[1], 3), np.uint8)
        txt(head, f"Instruction given: {r.instruction}", (8, 20), G, 0.55, 2)
        txt(head, f"Trained task:      {r.original_instruction}", (8, 42), RD, 0.55, 2)
        txt(head, f"-> instruction {verdict}", (8, 63), (255, 255, 255), 0.5, 1)
        frames.append(np.concatenate([head, body], 0))
    return frames, z, r, (pI, pO)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(R, "gt_all24", "gt_table_imagination_main16.csv")).set_index("original_task")
    allf, rows = [], []
    for task, verdict in CASES:
        fr, z, r, (pI, pO) = build(task, verdict, df)
        fr += [fr[-1]] * 10
        imageio.mimsave(os.path.join(OUT, task + ".mp4"), fr, fps=10, macro_block_size=1, quality=8)
        allf.append(fr)
        j_end = min(len(z["frames"]) - 1, 69)
        steps = list(z["imag_step"])
        cells = [panel(z["frames"][0], pI, pO, "start"), panel(z["imag_video"][steps.index(30)][:, :, :224][8], pI, pO, "IMAGINED (step 30 chunk, last frame)"),
                 panel(z["frames"][j_end], pI, pO, f"REAL step {4 * j_end}")]
        body = np.concatenate(cells, 1)
        head = np.zeros((50, body.shape[1], 3), np.uint8)
        txt(head, f"Instruction given: {r.instruction}   -> {verdict}", (8, 20), G, 0.6, 2)
        txt(head, f"Trained task: {r.original_instruction}", (8, 42), RD, 0.6, 2)
        rows.append(np.concatenate([head, body], 0))
    imageio.imwrite(os.path.join(OUT, "summary.png"), np.concatenate(rows, 0))
    n = max(len(f) for f in allf)
    allf = [f + [f[-1]] * (n - len(f)) for f in allf]
    grid = [np.concatenate([np.concatenate([allf[0][i], allf[1][i]], 1), np.concatenate([allf[2][i], allf[3][i]], 1)], 0) for i in range(n)]
    imageio.mimsave(os.path.join(OUT, "grid.mp4"), grid, fps=10, macro_block_size=1, quality=8)
    print("done", OUT, n)


if __name__ == "__main__":
    main()
