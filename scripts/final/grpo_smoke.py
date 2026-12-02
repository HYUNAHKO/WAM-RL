"""final/5: GRPO smoke test on the video DiT cross-attention (fastwam env). NOT a training run.

Sampler  Flow-GRPO style SDE instead of the ODE step (sigma = noise level, 1 -> 0, d = sigma_next - sigma < 0):
           s    = a * sqrt(sigma / (1 - sigma))                       (sigma clipped to <= SIG_MAX for s)
           mean = x + [v + s^2 / (2 sigma) * (x + (1 - sigma) v)] * d
           x'   = mean + s * sqrt(-d) * eps                            (first latent frame stays the clean observation)
         -> log pi(x' | x) is Gaussian, so a policy-gradient ratio exists.
Group    per observation: N_ON trajectories from the current policy + N_OFF from the behaviour policy
         (current weights + weak attention injection, amp 2 + location 3). One advantage per trajectory,
         normalised over the WHOLE mixed group (LUFFY-style mixing).
Reward   open loop, one chunk: (d_original - d_instructed) / 20 px at the last frame of the decoded future, gripper
         pixel from CoTracker (the closed-loop simulator reward is too slow for a smoke test).
Loss     on-policy:  PPO-clipped ratio * A;  off-policy: f(ratio) * A with f(u) = u / (u + gamma) (policy shaping),
         ratio = pi_theta / pi_behaviour.  log-probs are means over latent dimensions.  K_STEPS random denoising
         steps per trajectory are re-evaluated with gradients.
Reports  seconds / iteration, peak GPU memory, reward (on / off), loss, ratio statistics -> <out>/grpo_smoke_log.csv
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party" / "FastWAM"
sys.path.insert(0, str(FW / "src"))
sys.path.insert(0, str(FW))
sys.path.insert(0, str(W / "scripts" / "libero_gt"))
SIG_MAX = 0.96


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="put_the_wine_bottle_on_the_rack")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--n-on", type=int, default=3)
    ap.add_argument("--n-off", type=int, default=3)
    ap.add_argument("--k-steps", type=int, default=2)
    ap.add_argument("--a", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.1)
    args = ap.parse_args()
    from imag_infer import center_crop_resize, quat2axisangle
    from imag_swap import load
    from judge_eval import estimate_eef
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    cfg, model, processor = load(str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    state_key = processor.shape_meta["state"][0]["key"]
    tracker = torch.hub.load(str(W / "third_party/co-tracker"), "cotracker3_offline", source="local").to(dev).eval()
    R = W / "results/libero_gt"
    z = np.load(R / "imagination/obs_main16.npz")
    df = pd.read_csv(R / "gt_all24_5init/gt_table_imagination_main16.csv").set_index("condition_id")
    idx = [i for i, c in enumerate(z["condition_id"]) if args.task in str(c)]
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for blk in model.video_expert.blocks for p in blk.cross_attn.parameters()]
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0)

    INJ = {"bias": None}

    def make_xattn(mod):
        def fwd(x, ctx, ctx_mask=None):
            if INJ["bias"] is None or x.shape[1] != INJ["bias"].shape[0]:
                return type(mod).forward(mod, x, ctx, ctx_mask=ctx_mask)
            h = mod.num_heads
            q = mod.norm_q(mod.q(x)).unflatten(2, (h, -1)).transpose(1, 2)
            k = mod.norm_k(mod.k(ctx)).unflatten(2, (h, -1)).transpose(1, 2)
            v = mod.v(ctx).unflatten(2, (h, -1)).transpose(1, 2)
            o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=INJ["bias"].to(q.dtype)[None, None])
            return mod.o(o.transpose(1, 2).flatten(2))
        return fwd
    for blk in model.video_expert.blocks:
        blk.cross_attn.forward = make_xattn(blk.cross_attn)

    def word_tokens(prompt, words):
        ids, mask = model.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids[0][: int(mask[0].sum())].tolist()
        w, wm = model.tokenizer(words, return_mask=True, add_special_tokens=True)
        w = w[0][: int(wm[0].sum()) - 1].tolist()
        for i in range(len(ids) - len(w) + 1):
            if ids[i:i + len(w)] == w:
                return list(range(i, i + len(w)))
        raise ValueError(words)

    steps = int(cfg.eval_num_inference_steps)
    sched = model.infer_video_scheduler
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    ts, ds = sched.build_inference_schedule(num_inference_steps=steps, device=dev, dtype=torch.float32)
    sig = (ts / 1000.0).float()

    def sde_coef(i):
        s_clip = torch.clamp(sig[i], max=SIG_MAX)
        s = args.a * torch.sqrt(s_clip / (1 - s_clip))
        return s, s * torch.sqrt(-ds[i])                      # noise scale, std of the transition

    def mean_of(x, v, i):
        s, _ = sde_coef(i)
        return x + (v + s ** 2 / (2 * sig[i]) * (x + (1 - sig[i]) * v)) * ds[i]

    def vel(x, i, ctx, mask, vmask):
        t = ts[i].expand(x.shape[0]).to(dtype=x.dtype)
        return model._denoise_video(latents_video=x, timestep_video=t, context=ctx, context_mask=mask,
                                    video_self_attn_mask=vmask, fuse_vae_embedding_in_latents=fuse)

    def logp(xn, mu, i):                                        # mean over the future-frame latent dims
        _, std = sde_coef(i)
        return (-((xn[:, :, 1:].float() - mu[:, :, 1:].float()) ** 2) / (2 * std ** 2)).mean(dim=(1, 2, 3, 4))

    def reward(lat, r):
        frames = model._decode_latents(lat, tiled=False)
        vid = np.stack([np.asarray(f) for f in frames]).astype(np.uint8)[:, :, :224]
        q = torch.tensor(json.loads(r.hand_query_uv)).float()
        qq = torch.cat([torch.zeros(len(q), 1), q], 1)[None].to(dev)
        with torch.no_grad():
            tr, vi = tracker(torch.from_numpy(vid).permute(0, 3, 1, 2)[None].float().to(dev), queries=qq)
        end = estimate_eef(tr[0].cpu().numpy(), vi[0].cpu().numpy().astype(bool), np.array([r.eef_u, r.eef_v]))[-1]
        pI, pO = np.array(json.loads(r.first_reach_instructed_uv)), np.array(json.loads(r.first_reach_original_uv))
        return float((np.linalg.norm(end - pO) - np.linalg.norm(end - pI)) / 20.0)

    rows, t_start = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cpu").manual_seed(0)
    rng = np.random.default_rng(0)
    for it in range(args.iters):
        t0 = time.time()
        i_obs = idx[it % len(idx)]
        r = df.loc[str(z["condition_id"][i_obs])]
        rgb = np.concatenate([center_crop_resize(np.ascontiguousarray(z[k][i_obs][::-1, ::-1]), 224, 224) for k in ("agentview", "wrist")], 1)
        img = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        state = np.concatenate([z["eef_pos"][i_obs], quat2axisangle(z["eef_quat"][i_obs]), z["gripper_qpos"][i_obs]]).astype(np.float32)
        proprio = processor.normalizer.forward(processor.action_state_transform({"state": {state_key: torch.as_tensor(state).unsqueeze(0)}}))["state"][state_key]
        inst = str(r.instruction)
        prompt = DEFAULT_PROMPT.format(task=inst)
        G = args.n_on + args.n_off
        with torch.no_grad():
            ctx1, m1 = model.encode_prompt(prompt)
            ctx1, m1 = model._append_proprio_to_context(context=ctx1.to(model.torch_dtype), context_mask=m1,
                                                        proprio=proprio.to(device=dev, dtype=model.torch_dtype))
            first = model._encode_input_image_latents_tensor(input_image=img, tiled=False)
            lat_shape = (model.vae.model.z_dim, 3, first.shape[3], first.shape[4])
            tpf = (lat_shape[2] // 2) * (lat_shape[3] // 2)
            vmask = model.video_expert.build_video_to_video_mask(video_seq_len=3 * tpf, video_tokens_per_frame=tpf, device=dev)
            # attention-injection bias of the behaviour policy (amp 2 + location 3 around the instructed object)
            words = str(r.first_reach_instructed).rsplit("_", 1)[0].replace("_", " ")
            k0 = inst.lower().index(words)
            tok = word_tokens(prompt, inst[k0:k0 + len(words)])
            uv = json.loads(r.first_reach_instructed_uv)
            bias = torch.zeros(3, lat_shape[2] // 2, lat_shape[3] // 2, ctx1.shape[1], device=dev)
            bias[..., tok] += 2.0
            cx, cy = int(uv[0] // 32), int(uv[1] // 32)
            reg = torch.zeros(lat_shape[2] // 2, lat_shape[3] // 2, dtype=torch.bool, device=dev)
            reg[max(cy - 1, 0):cy + 2, max(cx - 1, 0):min(cx + 2, 7)] = True
            for t_ in tok:
                bias[:, :, :, t_] += 3.0 * reg
            bias = bias.flatten(0, 2)
            traj = []                                            # per group member: lists over steps
            for kind, n in (("on", args.n_on), ("off", args.n_off)):
                if n == 0:
                    continue
                x = torch.randn((n,) + lat_shape, generator=gen).to(device=dev, dtype=model.torch_dtype)
                x[:, :, 0:1] = first
                ctx, mask = ctx1.expand(n, -1, -1), m1.expand(n, -1)
                xs, xn, lp = [], [], []
                for i in range(steps):
                    INJ["bias"] = bias if kind == "off" else None
                    v = vel(x, i, ctx, mask, vmask).float()
                    INJ["bias"] = None
                    mu = mean_of(x.float(), v, i)
                    _, std = sde_coef(i)
                    nx = mu + std * torch.randn(mu.shape, generator=gen).to(dev) if i < steps - 1 else mu
                    nx[:, :, 0:1] = first.float()
                    xs.append(x.float().cpu())
                    xn.append(nx.cpu())
                    lp.append(logp(nx, mu, i).cpu())             # log-prob under the policy that generated it
                    x = nx.to(model.torch_dtype)
                rew = [reward(x[j:j + 1], r) for j in range(n)]
                traj.append(dict(kind=kind, xs=torch.stack(xs, 1), xn=torch.stack(xn, 1), lp=torch.stack(lp, 1), rew=np.array(rew)))
        rew = np.concatenate([t["rew"] for t in traj])
        adv = (rew - rew.mean()) / (rew.std() + 1e-6)
        # ---- policy update on K random (trajectory, step) pairs each
        loss_terms, ratios, off = [], [], 0
        for t in traj:
            n = len(t["rew"])
            A = torch.tensor(adv[off:off + n], dtype=torch.float32, device=dev)
            off += n
            for _ in range(args.k_steps):
                i = int(rng.integers(0, steps - 1))
                x = t["xs"][:, i].to(dev)
                mu = mean_of(x, vel(x.to(model.torch_dtype), i, ctx1.expand(n, -1, -1), m1.expand(n, -1), vmask).float(), i)
                ratio = torch.exp(logp(t["xn"][:, i].to(dev), mu, i) - t["lp"][:, i].to(dev))
                ratios.append(ratio.detach())
                if t["kind"] == "on":
                    loss_terms.append(-torch.min(ratio * A, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * A))
                else:
                    loss_terms.append(-(ratio / (ratio + args.gamma)) * A)
        loss = torch.cat(loss_terms).mean()
        loss.backward()
        gn = 0.0
        for p, q in zip(params, masters):
            q.grad = p.grad.float()
            gn += float((q.grad ** 2).sum())
            p.grad = None
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, q in zip(params, masters):
                p.data.copy_(q.data.to(p.dtype))
        ra = torch.cat(ratios)
        rec = dict(iter=it, sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, loss=float(loss),
                   grad_norm=gn ** 0.5, reward_on=float(traj[0]["rew"].mean()), reward_off=float(traj[-1]["rew"].mean()) if args.n_off else np.nan,
                   reward_std_group=float(rew.std()), ratio_mean=float(ra.mean()), ratio_min=float(ra.min()), ratio_max=float(ra.max()), init=int(r.init_idx))
        rows.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "grpo_smoke_log.csv"), index=False)
    d = pd.DataFrame(rows)
    h = len(d) // 2
    summ = (f"GRPO smoke test: task {args.task}, {len(d)} iterations, group = {args.n_on} on-policy + {args.n_off} off-policy (injection), "
            f"{args.k_steps} of {steps} denoising steps per trajectory with gradients, SDE a = {args.a}\n"
            f"time per iteration: {d.sec.iloc[1:].mean():.1f} s (total {time.time() - t_start:.0f} s); peak GPU memory {d.peak_mem_gb.max():.1f} GB\n"
            f"loss first half {d.loss.iloc[:h].mean():.4f} -> second half {d.loss.iloc[h:].mean():.4f}\n"
            f"on-policy reward first half {d.reward_on.iloc[:h].mean():.3f} -> second half {d.reward_on.iloc[h:].mean():.3f} "
            f"(off-policy {d.reward_off.iloc[:h].mean():.3f} -> {d.reward_off.iloc[h:].mean():.3f}); reward std within group {d.reward_std_group.mean():.3f}\n"
            f"importance ratio mean {d.ratio_mean.mean():.4f}, range {d.ratio_min.min():.4f} - {d.ratio_max.max():.4f}; grad norm {d.grad_norm.mean():.3f}\n")
    print(summ)
    open(os.path.join(args.out, "grpo_smoke_summary.txt"), "w").write(summ)


if __name__ == "__main__":
    main()
