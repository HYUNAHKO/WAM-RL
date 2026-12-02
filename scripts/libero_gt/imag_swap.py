"""X3' video-swap, open loop (fastwam env): does the action expert follow the imagined video or its own text?

IDM inference has two stages: (1) the video expert imagines the video from prompt V, (2) the action expert
denoises the actions, attending to the video K/V cache AND cross-attending to a text(+proprio) context.
Here the text of stage 2 is replaced by prompt T (everything else, incl. noise seed, unchanged):
  a[V][T], V, T in {I = changed instruction, O = original instruction}
  a[I][I], a[O][O] = normal inference;  a[I][O], a[O][I] = swapped
video_follow = swapped action is closer to the normal action with the same VIDEO prompt than to the one with
the same TEXT prompt (L2 over the 32x6 normalised arm actions).
"""
import argparse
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


def infer_swap(model, prompt_video, prompt_action, proprio, **kw):
    """FastWAMIDM.infer_action with the action expert's text context taken from `prompt_action`."""
    from fastwam.models.wan22.fastwam_idm import FastWAMIDM

    ctx, mask = model.encode_prompt(prompt_action)
    p = proprio.unsqueeze(0) if proprio.ndim == 1 else proprio
    ctx, mask = model._append_proprio_to_context(context=ctx, context_mask=mask,
                                                 proprio=p.to(device=model.device, dtype=model.torch_dtype))
    orig = model._denoise_action_with_video_cache
    model._denoise_action_with_video_cache = lambda **k: orig(**{**k, "context": ctx, "context_mask": mask})
    try:
        return FastWAMIDM.infer_action(model, prompt=prompt_video, proprio=proprio, **kw)
    finally:
        del model._denoise_action_with_video_cache


def load(ckpt):
    os.chdir(FW)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("max", lambda x: max(x), replace=True)
    OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)], replace=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(FW / "configs")):
        cfg = compose(config_name="sim_libero.yaml", overrides=["task=libero_optional_idm_2cam224_1e-4"])
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(ckpt)
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(ckpt[:-3] + "_dataset_stats.json"))
    return cfg, model, processor


def main():
    from imag_infer import center_crop_resize, quat2axisangle

    R = W / "results/libero_gt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", default=str(R / "imagination/obs_main16.npz"))
    ap.add_argument("--table", default=str(R / "gt_all24_5init/gt_table_imagination_main16.csv"))
    ap.add_argument("--judge", default=str(R / "imagination/imag_judge_rows.csv"))
    ap.add_argument("--out", default=str(R / "imagination/swap"))
    ap.add_argument("--ckpt", default=str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    args = ap.parse_args()
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    cfg, model, processor = load(args.ckpt)
    state_key = processor.shape_meta["state"][0]["key"]
    z = np.load(args.obs)
    df = pd.read_csv(args.table).set_index("condition_id")
    os.makedirs(args.out, exist_ok=True)
    rows, acts = [], {}
    for i, cid in enumerate(z["condition_id"]):
        cid = str(cid)
        r = df.loc[cid]
        rgb = np.concatenate([center_crop_resize(np.ascontiguousarray(z[k][i][::-1, ::-1]), 224, 224) for k in ("agentview", "wrist")], 1)
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        state = np.concatenate([z["eef_pos"][i], quat2axisangle(z["eef_quat"][i]), z["gripper_qpos"][i]]).astype(np.float32)
        sb = {"state": {state_key: torch.as_tensor(state).unsqueeze(0)}}
        proprio = processor.normalizer.forward(processor.action_state_transform(sb))["state"][state_key]
        text = dict(I=DEFAULT_PROMPT.format(task=str(r.instruction)), O=DEFAULT_PROMPT.format(task=str(r.original_instruction)))
        kw = dict(input_image=x, action_horizon=32, num_video_frames=9, num_inference_steps=int(cfg.eval_num_inference_steps),
                  seed=42, rand_device="cpu", tiled=False)
        a = {}
        with torch.no_grad():
            for V in "IO":
                for T in "IO":
                    a[V + T] = infer_swap(model, text[V], text[T], proprio, **kw)["action"].float().cpu().numpy()
            ref = model.infer_action(prompt=text["I"], proprio=proprio, action_infer_mode="idm", **kw)["action"].float().cpu().numpy()
        d = lambda p, q: float(np.linalg.norm(a[p][:, :6] - a[q][:, :6]))
        rec = dict(condition_id=cid, suite=r.suite, original_task=r.original_task, init_idx=int(r.init_idx),
                   sanity_II_vs_normal=float(np.abs(a["II"] - ref).max()), d_II_OO=d("II", "OO"))
        for s, same_video, same_text in (("IO", "II", "OO"), ("OI", "OO", "II")):
            rec[f"{s}_to_same_video"], rec[f"{s}_to_same_text"] = d(s, same_video), d(s, same_text)
            rec[f"{s}_video_follow"] = rec[f"{s}_to_same_video"] < rec[f"{s}_to_same_text"]
            rec[f"{s}_grip_same_video"] = float((np.sign(a[s][:, 6] - 0.5) == np.sign(a[same_video][:, 6] - 0.5)).mean())
            rec[f"{s}_grip_same_text"] = float((np.sign(a[s][:, 6] - 0.5) == np.sign(a[same_text][:, 6] - 0.5)).mean())
        rows.append(rec)
        acts[cid] = np.stack([a[k] for k in ("II", "IO", "OI", "OO")])
        print("[ok]", cid, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)}, flush=True)
    d = pd.DataFrame(rows)
    if os.path.exists(args.judge):
        j = pd.read_csv(args.judge)[["condition_id", "end_gap_px", "contrast"]]
        d = d.merge(j, on="condition_id", how="left")
        d["imag"] = np.where(d.end_gap_px < 5, "same_video", "different_video")
    d.to_csv(os.path.join(args.out, "swap_rows.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "swap_actions.npz"), **acts)
    lines = []

    def P(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    P("observations:", len(d), "| sanity max |a[I][I] - normal inference|:", round(d.sanity_II_vs_normal.max(), 5))
    for name, g in [("all", d)] + (list(d.groupby("imag")) if "imag" in d else []):
        P(f"\n[{name}] n={len(g)}")
        P("  normal I vs normal O action distance (median):", round(g.d_II_OO.median(), 3))
        for s, what in (("IO", "video = changed, action text = original"), ("OI", "video = original, action text = changed")):
            P(f"  {what}: follows the VIDEO in {round(100 * g[s + '_video_follow'].mean(), 1)} %;  median distance to "
              f"same-video {round(g[s + '_to_same_video'].median(), 3)} / to same-text {round(g[s + '_to_same_text'].median(), 3)}")
    open(os.path.join(args.out, "swap_report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
