"""Imagination test, stage 2 (fastwam env): imagined video + action chunk for the instructed and the original prompt.

Released Optional-IDM LIBERO checkpoint, official config (sim_libero + task=libero_optional_idm_2cam224_1e-4),
IDM mode (video first, then action), same preprocessing as experiments/libero/eval_libero_single.py.
For every dumped first observation it runs `infer_joint` with
  prompt "instructed" = the changed instruction (BDDL (:language) of the task-change file)
  prompt "original"   = the training sentence of the original task (file-name string)
Output: <out>/<condition_id>.npz  video_<kind>_s<seed> (9, 224, 448, 3) uint8, action_<kind>_s<seed> (32, 7)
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


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def center_crop_resize(image, width, height):
    from PIL import Image

    pil = Image.fromarray(image)
    sw, sh = pil.size
    scale = max(width / sw, height / sh)
    r = pil.resize((round(sw * scale), round(sh * scale)), resample=Image.BILINEAR)
    left, top = max((r.size[0] - width) // 2, 0), max((r.size[1] - height) // 2, 0)
    return np.asarray(r.crop((left, top, left + width, top + height)), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", default=str(W / "results/libero_gt/imagination/obs_main16.npz"))
    ap.add_argument("--table", default=str(W / "results/libero_gt/gt_all24_5init/gt_table_imagination_main16.csv"))
    ap.add_argument("--out", default=str(W / "results/libero_gt/imagination/pred"))
    ap.add_argument("--ckpt", default=str(W / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--init-idx", nargs="*", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.chdir(FW)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("max", lambda x: max(x), replace=True)
    OmegaConf.register_new_resolver("split", lambda s, idx: s.split("/")[int(idx)], replace=True)
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    with initialize_config_dir(version_base="1.3", config_dir=str(FW / "configs")):
        cfg = compose(config_name="sim_libero.yaml", overrides=["task=libero_optional_idm_2cam224_1e-4"])
    dev = "cuda"
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=dev)
    model.load_checkpoint(args.ckpt)
    model = model.to(dev).eval()
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(args.ckpt[:-3] + "_dataset_stats.json"))
    state_key = processor.shape_meta["state"][0]["key"]
    n_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
    horizon = int(cfg.data.train.num_frames) - 1
    steps = int(cfg.eval_num_inference_steps)
    print("frames", n_frames, "action horizon", horizon, "steps", steps, flush=True)

    z = np.load(args.obs)
    df = pd.read_csv(args.table).set_index("condition_id")
    os.makedirs(args.out, exist_ok=True)
    done = 0
    for i, cid in enumerate(z["condition_id"]):
        cid = str(cid)
        r = df.loc[cid]
        out = os.path.join(args.out, cid + ".npz")
        if os.path.exists(out) or (args.init_idx is not None and int(r.init_idx) not in args.init_idx):
            continue
        primary = center_crop_resize(np.ascontiguousarray(z["agentview"][i][::-1, ::-1]), 224, 224)
        wrist = center_crop_resize(np.ascontiguousarray(z["wrist"][i][::-1, ::-1]), 224, 224)
        rgb = np.concatenate([primary, wrist], axis=1)
        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
        state = np.concatenate([z["eef_pos"][i], quat2axisangle(z["eef_quat"][i]), z["gripper_qpos"][i]]).astype(np.float32)
        sb = {"state": {state_key: torch.as_tensor(state).unsqueeze(0)}}
        proprio = processor.normalizer.forward(processor.action_state_transform(sb))["state"][state_key]
        rec = dict(input_rgb=rgb, prompt_instructed=str(r.instruction), prompt_original=str(r.original_instruction))
        for kind, text in (("instructed", r.instruction), ("original", r.original_instruction)):
            for seed in args.seeds:
                with torch.no_grad():
                    pred = model.infer_joint(prompt=DEFAULT_PROMPT.format(task=str(text)), input_image=x,
                                             num_video_frames=n_frames, action_horizon=horizon, proprio=proprio,
                                             negative_prompt="", text_cfg_scale=1.0, num_inference_steps=steps,
                                             sigma_shift=None, seed=seed, rand_device="cpu", tiled=False)
                rec[f"video_{kind}_s{seed}"] = np.stack([np.asarray(f) for f in pred["video"]]).astype(np.uint8)
                rec[f"action_{kind}_s{seed}"] = pred["action"].float().cpu().numpy()
        np.savez_compressed(out, **rec)
        print("[ok]", cid, rec[f"video_instructed_s{args.seeds[0]}"].shape, flush=True)
        done += 1
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
