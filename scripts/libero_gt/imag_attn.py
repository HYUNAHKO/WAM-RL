"""N3 (fastwam env): where do the object-word tokens send / receive cross-attention in the video DiT?

For each of the 80 first observations (main 16 x 5 inits) and each prompt (I = changed instruction, O = original
instruction) the video stage is run once (seed 42, 10 steps) with a hook on every video cross-attention:
  A[layer, step, video token] = attention probability of that video token on the object-word tokens (sum over the
  word's tokens, mean over heads).  Video tokens = 3 latent frames x 7 x 14 cells (32 px); agentview = columns 0-6.
Per (obs, prompt) the map is averaged over steps (and layers / frames) and normalised by its agentview mean:
  at_named  = value at the cell of the object the prompt names
  at_other  = value at the cell of the other candidate object
Outputs results/libero_gt/n3_attn/{attn_rows.csv, attn_maps.npz, attn_report.txt}
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party" / "FastWAM"
sys.path.insert(0, str(FW / "src"))
sys.path.insert(0, str(FW))
sys.path.insert(0, str(W / "scripts" / "libero_gt"))


def main():
    from imag_infer import center_crop_resize, quat2axisangle
    from imag_swap import load
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    R = W / "results/libero_gt"
    out = R / "n3_attn"
    os.makedirs(out, exist_ok=True)
    cfg, model, processor = load(str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    state_key = processor.shape_meta["state"][0]["key"]
    z = np.load(R / "imagination/obs_main16.npz")
    df = pd.read_csv(R / "gt_all24_5init/gt_table_imagination_main16.csv").set_index("condition_id")
    S = {"on": False, "tok": None, "maps": None, "layer": 0}

    def make(mod, li):
        def fwd(x, ctx, ctx_mask=None):
            if S["on"] and x.shape[1] == 294:
                h = mod.num_heads
                q = mod.norm_q(mod.q(x)).unflatten(2, (h, -1)).transpose(1, 2).float()
                k = mod.norm_k(mod.k(ctx)).unflatten(2, (h, -1)).transpose(1, 2).float()
                p = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1)          # (1, h, 294, L)
                S["maps"][li] += p[0, :, :, S["tok"]].sum(-1).mean(0).cpu().numpy()
            return type(mod).forward(mod, x, ctx, ctx_mask=ctx_mask)
        return fwd
    blocks = model.video_expert.blocks
    for li, blk in enumerate(blocks):
        blk.cross_attn.forward = make(blk.cross_attn, li)
    base = model._denoise_video

    def dv(**k):
        S["on"] = True
        try:
            return base(**k)
        finally:
            S["on"] = False
    model._denoise_video = dv

    def word_tokens(prompt, words):
        ids, mask = model.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids[0][: int(mask[0].sum())].tolist()
        w, wm = model.tokenizer(words, return_mask=True, add_special_tokens=True)
        w = w[0][: int(wm[0].sum()) - 1].tolist()
        for i in range(len(ids) - len(w) + 1):
            if ids[i:i + len(w)] == w:
                return list(range(i, i + len(w)))
        raise ValueError((prompt, words))

    steps = int(cfg.eval_num_inference_steps)
    rows, maps = [], {}
    for i, cid in enumerate(z["condition_id"]):
        cid = str(cid)
        r = df.loc[cid]
        rgb = np.concatenate([center_crop_resize(np.ascontiguousarray(z[k][i][::-1, ::-1]), 224, 224) for k in ("agentview", "wrist")], 1)
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        state = np.concatenate([z["eef_pos"][i], quat2axisangle(z["eef_quat"][i]), z["gripper_qpos"][i]]).astype(np.float32)
        proprio = processor.normalizer.forward(processor.action_state_transform({"state": {state_key: torch.as_tensor(state).unsqueeze(0)}}))["state"][state_key]
        uv = {"I": json.loads(r.first_reach_instructed_uv), "O": json.loads(r.first_reach_original_uv)}
        name = {"I": str(r.first_reach_instructed), "O": str(r.first_reach_original)}
        inst = {"I": str(r.instruction), "O": str(r.original_instruction)}
        cell = {k: (int(v[1] // 32), int(v[0] // 32)) for k, v in uv.items()}
        for P in "IO":
            words = name[P].rsplit("_", 1)[0].replace("_", " ")
            if words == "akita black bowl":
                words = "bowl"
            k0 = inst[P].lower().index(words)
            prompt = DEFAULT_PROMPT.format(task=inst[P])
            S["tok"] = word_tokens(prompt, inst[P][k0:k0 + len(words)])
            S["maps"] = np.zeros((len(blocks), 294), np.float64)
            with torch.no_grad():
                model.infer_action(prompt=prompt, input_image=x, action_horizon=32, num_video_frames=9, proprio=proprio,
                                   num_inference_steps=steps, seed=42, rand_device="cpu", tiled=False, action_infer_mode="idm")
            m = (S["maps"] / steps).reshape(len(blocks), 3, 7, 14)[..., :7]          # agentview half
            maps[f"{cid}|{P}"] = m.astype(np.float32)
            other = "O" if P == "I" else "I"
            rec = dict(condition_id=cid, suite=r.suite, original_task=r.original_task, init_idx=int(r.init_idx), prompt=P,
                       words=words, same_cell=cell["I"] == cell["O"], mean_prob=float(m.mean()))
            for tag, mm in (("all", m.mean((0, 1))), ("f0", m[:, 0].mean(0)), ("fut", m[:, 1:].mean((0, 1))),
                            ("late", m[len(blocks) // 2:].mean((0, 1)))):
                n = mm / mm.mean()
                rec[f"named_{tag}"], rec[f"other_{tag}"] = float(n[cell[P]]), float(n[cell[other]])
                am = np.unravel_index(n.argmax(), n.shape)
                rec[f"argmax_dist_{tag}"] = float(np.hypot(am[0] - cell[P][0], am[1] - cell[P][1]))
            rows.append(rec)
        print("[ok]", cid, {k: round(v, 2) for k, v in rows[-2].items() if k in ("named_all", "other_all")}, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "attn_rows.csv", index=False)
    np.savez_compressed(out / "attn_maps.npz", **maps)
    b = pd.read_csv(R / "bestofn/bestofn_rows.csv")
    fa = b[b.cfg == 1].groupby("original_task").faithful.mean()
    d["works"] = d.original_task.map(lambda t: "works" if fa[t] > 0.5 else "fails")
    lines = []

    def Pr(*a):
        s = " ".join(str(v) for v in a)
        print(s)
        lines.append(s)

    Pr("object-word attention, normalised by the agentview mean (1 = uniform). named = cell of the object the prompt names, other = cell of the other candidate")
    u = d[~d.same_cell]
    Pr("pairs with the two objects in different cells:", len(u) // 2, "of", len(d) // 2)
    for tag in ("all", "f0", "fut", "late"):
        t = u.groupby(["prompt", "works"]).agg(n=("named_all", "size"), named=(f"named_{tag}", "median"), other=(f"other_{tag}", "median"),
                                               named_gt_other=(f"named_{tag}", lambda x: round(100 * float((x > u.loc[x.index, f"other_{tag}"]).mean()), 1)),
                                               argmax_dist_cells=(f"argmax_dist_{tag}", "median"))
        Pr(f"\n[{tag}]  prompt I = changed instruction, O = original instruction")
        Pr(t.round(2).to_string())
    Pr("\nper condition (changed instruction; all layers / frames): named, other, faithful % of the imagination")
    t = u[u.prompt == "I"].groupby("original_task", sort=False).agg(named=("named_all", "median"), other=("other_all", "median"),
                                                                    named_O=("named_all", "size"))
    t["named_O"] = u[u.prompt == "O"].groupby("original_task", sort=False).named_all.median()
    t["faithful"] = (100 * fa).round(0)
    Pr(t.round(2).to_string())
    open(out / "attn_report.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
