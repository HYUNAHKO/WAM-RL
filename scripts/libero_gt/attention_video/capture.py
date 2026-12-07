"""Capture one baseline LIBERO IDM prediction with spatial, temporal and text axes intact."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "results/libero_gt/gt_all24_5init/gt_table_imagination_main16.csv"
OBS = ROOT / "results/libero_gt/imagination/obs_main16.npz"
CKPT = ROOT / "checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"
GRID = (3, 7, 14)


def token_metadata(wrapper, prompt, instruction):
    """Map real model token IDs to word occurrences using verified tokenizer offsets."""
    cleaned = wrapper._clean(prompt) if wrapper.clean else prompt
    cleaned_instruction = wrapper._clean(instruction) if wrapper.clean else instruction
    if not cleaned.endswith(cleaned_instruction):
        raise ValueError("Task text must be the suffix of the actual cleaned prompt.")
    task_start = len(cleaned) - len(cleaned_instruction)
    ids, text_mask = wrapper(prompt, return_mask=True, add_special_tokens=True)
    tokenizer = wrapper.tokenizer
    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer required for position-preserving word offsets.")
    encoded = tokenizer(cleaned, add_special_tokens=True, padding="max_length",
                        truncation=True, max_length=ids.shape[1], return_special_tokens_mask=True,
                        return_offsets_mapping=True)
    if encoded["input_ids"] != ids[0].tolist():
        raise ValueError("Offset tokenization differs from the model tokenizer.")
    # Match contiguous non-whitespace spans. Punctuation attached to a word stays
    # with it, even when the tokenizer encoded both in one SentencePiece token.
    words = []
    for span in re.finditer(r"\S+", cleaned):
        positions = []
        for i, (a, b) in enumerate(encoded["offset_mapping"]):
            if not text_mask[0, i] or encoded["special_tokens_mask"][i]:
                continue
            if a < span.end() and b > span.start():
                overlap = cleaned[max(a, span.start()):min(b, span.end())]
                if overlap.strip():
                    positions.append(i)
        if positions:
            words.append(dict(text=span.group(), start=span.start(), end=span.end(),
                              instruction=span.start() >= task_start, positions=positions))
    assigned = [i for word in words for i in word["positions"]]
    if len(assigned) != len(set(assigned)):
        raise ValueError("A token spans multiple word occurrences.")
    ignored = [i for i, valid in enumerate(text_mask[0].tolist()) if valid
               and not encoded["special_tokens_mask"][i] and i not in assigned]
    if any(cleaned[a:b].strip() for i in ignored for a,b in [encoded["offset_mapping"][i]]):
        raise ValueError("Unassigned visible prompt tokens.")
    if not any(w["instruction"] for w in words):
        raise ValueError("No instruction words survived model tokenization.")
    return dict(prompt=cleaned, instruction=cleaned_instruction, words=words,
                token_ids=ids[0].tolist(), pieces=tokenizer.convert_ids_to_tokens(ids[0].tolist()),
                special=encoded["special_tokens_mask"], text_mask=text_mask[0].tolist())


class Capture:
    def __init__(self):
        self.active = False
        self.total = None
        self.calls = 0

    def observe(self, module, args, kwargs):
        if not self.active:
            return
        x, ctx = args[:2]
        if x.shape[:2] != (1, np.prod(GRID)):
            raise ValueError(f"Unexpected denoising query shape {x.shape}")
        h = module.num_heads
        q = module.norm_q(module.q(x)).unflatten(2, (h, -1)).transpose(1, 2).float()
        k = module.norm_k(module.k(ctx)).unflatten(2, (h, -1)).transpose(1, 2).float()
        logits = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        mask = kwargs.get("ctx_mask", args[2] if len(args) > 2 else None)
        if mask is not None:
            if mask.dtype == torch.bool:
                logits.masked_fill_(~mask, float("-inf"))
            else:
                logits.add_(mask)
        values = logits.softmax(-1).mean(1)[0]
        if self.total is None:
            self.total = torch.zeros_like(values)
        self.total.add_(values)
        self.calls += 1
        # A pre-hook returning None preserves the actual FastWAM forward path.

    def run(self, model, **inference):
        handles = [b.cross_attn.register_forward_pre_hook(self.observe, with_kwargs=True)
                   for b in model.video_expert.blocks]
        denoise = model._denoise_video

        def monitored(**kwargs):
            self.active = True
            try:
                return denoise(**kwargs)
            finally:
                self.active = False

        try:
            with patch.object(model, "_denoise_video", monitored), torch.inference_mode():
                output = model.infer_action(**inference)
        finally:
            for handle in handles:
                handle.remove()
        expected = len(handles) * inference["num_inference_steps"]
        if self.calls != expected or self.total is None:
            raise ValueError(f"Expected {expected} block/step observations, got {self.calls}.")
        prob = (self.total / self.calls).cpu().numpy().reshape(*GRID, -1)
        return output, prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", type=Path, default=OBS)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--checkpoint", type=Path, default=CKPT)
    parser.add_argument("--condition", required=True, help="Exact condition_id from the table.")
    parser.add_argument("--prompt", choices=("changed", "original"), default="changed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check-forward", action="store_true",
                        help="Repeat inference without hooks and check the action and video latent tensors.")
    parser.add_argument("--source-metadata", type=Path, help="Optional source observation provenance JSON.")
    args = parser.parse_args()
    source_metadata = json.loads(args.source_metadata.read_text()) if args.source_metadata else None
    target = args.out.absolute()
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    checkpoint = args.checkpoint.resolve(strict=True)
    with args.table.open() as table:
        rows = [row for row in csv.DictReader(table) if row["condition_id"] == args.condition]
    if len(rows) != 1:
        raise ValueError(f"Expected a single table row for {args.condition}.")
    row = rows[0]
    os.environ["WAM_ROOT"] = str(ROOT)
    # This single-observation runner consumes local weights. Large model transfers
    # belong to the explicit setup stage, even when an auxiliary file is missing.
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(ROOT / "checkpoints"))
    sys.path.insert(0, str(ROOT / "scripts/libero_gt"))
    from imag_infer import center_crop_resize, quat2axisangle
    from imag_swap import load

    observation_path = args.obs.resolve(strict=True)
    with np.load(observation_path, allow_pickle=False) as obs:
        hits = np.flatnonzero(obs["condition_id"].astype(str) == args.condition)
        if hits.size != 1:
            raise ValueError(f"Expected one RGB/proprio observation for {args.condition}.")
        i = hits.item()
        source_sizes = {key: list(obs[key][i].shape[:2]) for key in ("agentview", "wrist")}
        views = [center_crop_resize(np.ascontiguousarray(obs[key][i][::-1, ::-1]), 224, 224)
                 for key in ("agentview", "wrist")]
        input_rgb = np.concatenate(views, axis=1)
        state = np.concatenate([obs["eef_pos"][i], quat2axisangle(obs["eef_quat"][i]),
                                obs["gripper_qpos"][i]]).astype(np.float32)
    print(f"Loading {checkpoint.name}", flush=True)
    cfg, model, processor = load(str(checkpoint))
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    task = row["instruction" if args.prompt == "changed" else "original_instruction"]
    prompt = DEFAULT_PROMPT.format(task=task)
    metadata = token_metadata(model.tokenizer, prompt, task)
    key = processor.shape_meta["state"][0]["key"]
    state_dict = {"state": {key: torch.from_numpy(state).unsqueeze(0)}}
    proprio = processor.normalizer.forward(processor.action_state_transform(state_dict))["state"][key]
    x = torch.from_numpy(input_rgb).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device=model.device, dtype=model.torch_dtype) * (2.0 / 255.0) - 1.0
    steps = int(cfg.eval_num_inference_steps)
    capture = Capture()
    inference = dict(prompt=prompt, input_image=x, action_horizon=32,
                               num_video_frames=9, proprio=proprio, num_inference_steps=steps,
                               seed=args.seed, rand_device="cpu", tiled=False, action_infer_mode="idm")
    print(f"Capturing {steps} denoising steps: {task}", flush=True)
    output, prob = capture.run(model, **inference)
    with torch.inference_mode():
        if args.check_forward:
            print("Checking an independent uninstrumented forward pass", flush=True)
            reference = model.infer_action(**inference)
            differences = {}
            for key in ("action", "video_latents"):
                differences[key] = (output[key].float() - reference[key].float()).abs().max().item()
                torch.testing.assert_close(output[key], reference[key], atol=1e-5, rtol=1e-5)
            metadata["max_abs_hook_vs_baseline"] = differences
        rgb = np.stack([np.asarray(f) for f in model._decode_latents(output["video_latents"], tiled=False)])
    if rgb.shape != (9, 224, 448, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB {rgb.shape} / {rgb.dtype}")
    if prob.shape[-1] != len(metadata["token_ids"]) + 1 or not np.allclose(prob.sum(-1), 1, atol=2e-5):
        raise ValueError("Unexpected text/proprio context or invalid probability normalization.")
    metadata.update(condition=args.condition, prompt_kind=args.prompt, seed=args.seed, steps=steps,
                    blocks=len(model.video_expert.blocks), checkpoint=str(checkpoint),
                    source_observation=str(observation_path), source_resolution_hw=source_sizes,
                    original_instruction=row["original_instruction"], source_metadata=source_metadata,
                    inference="baseline IDM")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, rgb=rgb, input_rgb=input_rgb, probability=prob,
                            metadata=np.array(json.dumps(metadata, ensure_ascii=False)))
    print(target)


if __name__ == "__main__":
    main()
