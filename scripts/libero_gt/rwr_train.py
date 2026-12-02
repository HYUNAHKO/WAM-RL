"""Reward-weighted regression on the video expert (fastwam env).

Data  = real closed-loop trajectories (2-camera model inputs at every env step, from imag_rollout.py --full-until):
  RWR set    : rollouts with the CHANGED instruction (behaviour policy = attention injection in round 1, the student
               itself later). Reward R = 1 if the first object the robot displaced (> 2 cm, simulator) is the instructed
               one, else 0. Episodes are sampled with probability ~ exp(R / beta); positives use the segment up to the
               first contact (+ margin), or the whole logged episode when the task succeeded.
  replay set : rollouts with the ORIGINAL instruction that completed the original task (keeps the old behaviour).
Loss  = the release flow-matching video loss (noisy future frames, clean first frame, prompt + proprio context),
        with the prompt of the episode and NO injection / guidance.
Trainable = text cross-attention of the video DiT only (30 blocks); everything else, incl. the action expert, frozen.
Weights are bf16 in the model; the optimiser runs on fp32 master copies.
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party" / "FastWAM"
sys.path.insert(0, str(FW / "src"))
sys.path.insert(0, str(FW))
sys.path.insert(0, str(W / "scripts" / "libero_gt"))


def first_touch(z, thr=0.02):
    names = [str(n) for n in z["obj_names"]]
    moved = np.linalg.norm(z["obj_pos"] - z["obj_pos"][0], axis=-1) > thr
    first = {n: int(np.argmax(moved[:, i])) for i, n in enumerate(names) if moved[:, i].any()}
    if not first:
        return None, -1
    k = min(first, key=first.get)
    return k, first[k]


def load_episodes(dirs, table, kind, margin, no_filter=False, graded=False):
    """kind 'rwr' -> changed-instruction rollouts with reward; 'replay' -> original-instruction rollouts that did the original task"""
    eps = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            if "full_rgb" not in z.files:
                continue
            r = table.loc[str(z["original_task"])]
            n = len(z["full_rgb"])
            touched, step = first_touch(z)
            if kind == "replay":
                if not bool(z["orig_success"]):
                    continue
                R, end, text = 1.0, n - 1, str(r.original_instruction)
            else:
                R = float(touched == r.first_reach_instructed)
                if graded:         # graded reward: 1 = changed goal achieved, 0.5 = instructed object touched first, 0 = otherwise
                    R = 1.0 if bool(z["success"]) else 0.5 * R
                    if R == 0:     # weight exp(0) is ~1/55 of a success: not loaded (saves memory)
                        continue
                if no_filter:      # same segment rule for every episode: up to the first contact with ANY object (+ margin)
                    end = n - 1 if (bool(z["success"]) or step < 0) else min(n - 1, step + margin)
                else:
                    end = n - 1 if (bool(z["success"]) or R == 0) else min(n - 1, step + margin)
                text = str(r.instruction)
            if end < 16:
                continue
            eps.append(dict(rgb=z["full_rgb"][:end + 1], state=z["full_state"][:end + 1], text=text, R=R,
                            task=str(z["original_task"]), init=int(z["init_idx"]), end=end))
    return eps


def main():
    R_ = W / "results/libero_gt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--rwr", nargs="+", required=True, help="dirs of changed-instruction rollouts")
    ap.add_argument("--replay", nargs="+", required=True, help="dirs of original-instruction rollouts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="cross-attention state to start from (later rounds)")
    ap.add_argument("--inits", nargs=2, type=int, default=[0, 29], help="training initial states (inclusive range)")
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--margin", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--replay-frac", type=float, default=0.5)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--graded", action="store_true", help="reward 1 = success, 0.5 = instructed object touched first, 0 otherwise")
    ap.add_argument("--no-filter", action="store_true", help="control: sample all RWR-set episodes uniformly, ignoring the reward")
    ap.add_argument("--tasks", nargs="*", default=None, help="restrict the RWR set to these conditions (original_task names)")
    args = ap.parse_args()
    from imag_swap import load
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    os.makedirs(args.out, exist_ok=True)
    table = pd.read_csv(R_ / "gt_all24/gt_table_imagination_main16.csv").set_index("original_task")
    keep = lambda e: args.inits[0] <= e["init"] <= args.inits[1]
    rwr = [e for e in load_episodes(args.rwr, table, "rwr", args.margin, args.no_filter, args.graded) if keep(e)]
    if args.tasks:
        rwr = [e for e in rwr if e["task"] in args.tasks]
    rep = [e for e in load_episodes(args.replay, table, "replay", args.margin) if keep(e)]
    w = np.ones(len(rwr)) if args.no_filter else np.exp(np.array([e["R"] for e in rwr]) / args.beta)
    w = w / w.sum()
    log = open(os.path.join(args.out, "train_log.txt"), "a")

    def P(*a):
        s = " ".join(str(v) for v in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("args", vars(args))
    P("reward counts:", pd.Series([e["R"] for e in rwr]).value_counts().sort_index().to_dict())
    P(f"RWR episodes {len(rwr)}: reward 1 in {int(sum(e['R'] == 1 for e in rwr))}, sampling mass on reward-1 episodes "
      f"{100 * w[[e['R'] == 1 for e in rwr]].sum():.1f} %; replay episodes {len(rep)}")
    P("reward-1 episodes per condition:", pd.Series([e["task"] for e in rwr if e["R"] == 1]).value_counts().to_dict())

    cfg, model, processor = load(str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    state_key = processor.shape_meta["state"][0]["key"]
    dev = "cuda"
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for blk in model.video_expert.blocks for p in blk.cross_attn.parameters()]
    names = [f"{i}.{n}" for i, blk in enumerate(model.video_expert.blocks) for n, _ in blk.cross_attn.named_parameters()]
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
        for n, p in zip(names, params):
            p.data.copy_(sd[n].to(p.dtype))
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0)
    P("trainable parameters (video cross-attention):", sum(p.numel() for p in params) / 1e6, "M")
    ctx_cache = {}

    def ctx(text):
        if text not in ctx_cache:
            with torch.no_grad():
                ctx_cache[text] = model.encode_prompt(DEFAULT_PROMPT.format(task=text))
        return ctx_cache[text]

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    sched = model.train_video_scheduler
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    vmask = None

    def sample(e):
        s = int(rng.integers(0, max(1, e["end"] - 16 + 1)))
        idx = np.minimum(s + 4 * np.arange(9), e["end"])                      # 9 frames, 4 env steps apart (pad = last)
        return e["rgb"][idx], e["state"][s], e["text"]

    t0, run = time.time(), {"rwr": [], "rep": []}
    for step in range(1, args.steps + 1):
        n_rep = int(round(args.batch * args.replay_frac))
        batch = [rwr[i] for i in rng.choice(len(rwr), args.batch - n_rep, p=w)] + [rep[i] for i in rng.integers(0, len(rep), n_rep)]
        vids, states, texts = zip(*[sample(e) for e in batch])
        video = torch.from_numpy(np.stack(vids)).to(dev).permute(0, 4, 1, 2, 3).to(model.torch_dtype) * (2.0 / 255.0) - 1.0
        sb = {"state": {state_key: torch.as_tensor(np.stack(states))}}
        proprio = processor.normalizer.forward(processor.action_state_transform(sb))["state"][state_key]
        with torch.no_grad():
            lat = model.vae.model.encode(video, model.vae.scale)
            c = torch.cat([ctx(t)[0] for t in texts]).to(model.torch_dtype)
            m = torch.cat([ctx(t)[1] for t in texts])
            c, m = model._append_proprio_to_context(context=c, context_mask=m, proprio=proprio.to(device=dev, dtype=model.torch_dtype))
            noise = torch.randn_like(lat)
            ts = sched.sample_training_t(batch_size=len(batch), device=dev, dtype=lat.dtype)
            noisy = sched.add_noise(lat, noise, ts)
            noisy[:, :, 0:1] = lat[:, :, 0:1]
            target = sched.training_target(lat, noise, ts)
            if vmask is None:
                tpf = (lat.shape[3] // 2) * (lat.shape[4] // 2)
                vmask = model.video_expert.build_video_to_video_mask(video_seq_len=lat.shape[2] * tpf, video_tokens_per_frame=tpf, device=dev)
        pred = model._denoise_video(latents_video=noisy, timestep_video=ts, context=c, context_mask=m,
                                    video_self_attn_mask=vmask, fuse_vae_embedding_in_latents=fuse)
        per = ((pred[:, :, 1:].float() - target[:, :, 1:].float()) ** 2).mean(dim=(1, 2, 3, 4))
        loss = (per * sched.training_weight(ts).to(per.device, per.dtype)).mean()
        loss.backward()
        for p, q in zip(params, masters):
            q.grad = p.grad.float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, q in zip(params, masters):
                p.data.copy_(q.data.to(p.dtype))
        run["rwr"].append(float(per[:args.batch - n_rep].mean()))
        run["rep"].append(float(per[args.batch - n_rep:].mean()))
        if step % 50 == 0 or step == 1:
            P(f"step {step} loss_rwr {np.mean(run['rwr'][-50:]):.4f} loss_replay {np.mean(run['rep'][-50:]):.4f} "
              f"{(time.time() - t0) / step:.2f} s/step")
        if step % args.save_every == 0 or step == args.steps:
            torch.save({n: q.detach().to(torch.bfloat16).cpu() for n, q in zip(names, masters)},
                       os.path.join(args.out, f"xattn_step{step}.pt"))
    P("done")


if __name__ == "__main__":
    main()
