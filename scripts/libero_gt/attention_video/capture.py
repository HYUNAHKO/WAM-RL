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
    parser.add_argument("--compare-n4", metavar="WORD", help="Also measure the native weak N4 intervention on this instruction word.")
    parser.add_argument("--coordinate", type=Path, help="JSON with uv in 224px input agentview and method/source fields.")
    parser.add_argument("--resume-controls", type=Path,
                        help="Extend the same saved three-condition N4 capture using its verified baseline/global/weak arms.")
    args = parser.parse_args()
    if bool(args.compare_n4) != bool(args.coordinate):
        parser.error("--compare-n4 and --coordinate are required together.")
    coordinate = json.loads(args.coordinate.read_text()) if args.coordinate else None
    if coordinate and not all(coordinate.get(k) for k in ("uv", "method", "source")):
        parser.error("Coordinate provenance must contain uv, method and source.")
    source_metadata = json.loads(args.source_metadata.read_text()) if args.source_metadata else None
    target = args.out.absolute()
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    resume_path = args.resume_controls.resolve(strict=True) if args.resume_controls else None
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
    if args.resume_controls:
        if not args.compare_n4:
            raise ValueError("Resuming is supported for a paired N4 capture.")
        with np.load(resume_path, allow_pickle=False) as archive:
            saved = {k:archive[k] for k in archive.files}
        previous = json.loads(saved["metadata"].item())
        if (previous["condition"] != args.condition or previous["seed"] != args.seed or
            previous["prompt"] != metadata["prompt"] or previous["steps"] != steps or
            previous["checkpoint"] != str(checkpoint) or previous["source_metadata"] != source_metadata or
            previous["source_observation"] != str(observation_path) or
            previous["intervention"]["coordinate"] != coordinate or previous["intervention"]["word"] != args.compare_n4 or
            not np.array_equal(saved["input_rgb"], input_rgb) or "probability_global" not in saved):
            raise ValueError("Reference conditions differ from the requested capture.")
        if args.check_forward and not all(k in previous for k in ("max_abs_hook_vs_baseline", "max_abs_hook_vs_native_injection")):
            raise ValueError("The reference lacks its independent forward checks.")
        add_spatial_controls(saved, previous, coordinate, model, inference, args.check_forward)
        save_capture(target, saved, previous)
        return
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
    extra = {}
    if args.compare_n4:
        from n4_intervention import weak_bias, run_measured, native_reference

        matches = [w for w in metadata["words"] if w["instruction"]
                   and w["text"].casefold() == args.compare_n4.casefold()]
        if len(matches) != 1:
            raise ValueError("Select a word occurring exactly once in the instruction.")
        positions = matches[0]["positions"]
        bias = weak_bias(coordinate["uv"], positions, prob.shape[-1], model.device)
        print(f"Measuring weak N4 on {args.compare_n4!r} at {coordinate['uv']}", flush=True)
        after, injected_prob, counts = run_measured(model, inference, bias, Capture())
        if not np.isfinite(injected_prob).all() or not np.allclose(injected_prob.sum(-1), 1.0, atol=2e-5):
            raise ValueError("Invalid post-bias context probabilities.")
        with torch.inference_mode():
            injected_rgb = np.stack([np.asarray(f) for f in model._decode_latents(after["video_latents"], tiled=False)])
            if args.check_forward:
                reference = native_reference(model, inference, bias)
                differences = {}
                for key in ("action", "video_latents"):
                    differences[key] = (after[key].float() - reference[key].float()).abs().max().item()
                    torch.testing.assert_close(after[key], reference[key], atol=1e-5, rtol=1e-5)
                metadata["max_abs_hook_vs_native_injection"] = differences
        metadata["intervention"] = dict(word=args.compare_n4, positions=positions, coordinate=coordinate,
                                        amp=2.0, spatial=3.0, radius=1, block_calls=counts)
        print("Measuring global-only (+2, no regional bias) control", flush=True)
        global_bias = weak_bias(coordinate["uv"], positions, prob.shape[-1], model.device, spatial=0.0)
        control, global_prob, control_counts = run_measured(model, inference, global_bias, Capture())
        if not np.isfinite(global_prob).all() or not np.allclose(global_prob.sum(-1), 1.0, atol=2e-5):
            raise ValueError("Invalid global-only probabilities.")
        with torch.inference_mode():
            global_rgb = np.stack([np.asarray(f) for f in model._decode_latents(control["video_latents"], tiled=False)])
        metadata["global_control"] = dict(amp=2.0, spatial=0.0, block_calls=control_counts)
        extra = dict(probability_global=global_prob, rgb_global=global_rgb, action_global=control["action"].float().cpu().numpy(),
                     probability_injected=injected_prob, rgb_injected=injected_rgb,
                     action_base=output["action"].float().cpu().numpy(), action_injected=after["action"].float().cpu().numpy())
    metadata.update(condition=args.condition, prompt_kind=args.prompt, seed=args.seed, steps=steps,
                    blocks=len(model.video_expert.blocks), checkpoint=str(checkpoint),
                    source_observation=str(observation_path), source_resolution_hw=source_sizes,
                    original_instruction=row["original_instruction"], source_metadata=source_metadata,
                    inference="paired baseline and weak N4 IDM" if args.compare_n4 else "baseline IDM")
    arrays = dict(rgb=rgb, input_rgb=input_rgb, probability=prob, **extra)
    if args.compare_n4:
        add_spatial_controls(arrays, metadata, coordinate, model, inference, args.check_forward)
    save_capture(target, arrays, metadata)


def add_spatial_controls(arrays, metadata, coordinate, model, inference, check):
    from n4_intervention import native_reference, run_measured, weak_bias
    positions = metadata["intervention"]["positions"]
    for name, amp in (("spatial", 0.0), ("negative", -2.0)):
        print(f"Measuring {name} ({amp:+.0f} globally, +3 locally)", flush=True)
        bias = weak_bias(coordinate["uv"], positions, arrays["probability"].shape[-1], model.device,
                         spatial=3.0, amp=amp)
        output, probabilities, counts = run_measured(model, inference, bias, Capture())
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(-1), 1., atol=2e-5):
            raise ValueError(f"Invalid context probabilities in {name}.")
        with torch.inference_mode():
            arrays[f"rgb_{name}"] = np.stack([np.asarray(f) for f in model._decode_latents(output["video_latents"], tiled=False)])
            if check:
                reference = native_reference(model, inference, bias)
                diffs = {}
                for key in ("action", "video_latents"):
                    diffs[key] = (output[key].float() - reference[key].float()).abs().max().item()
                    torch.testing.assert_close(output[key], reference[key], atol=1e-5, rtol=1e-5)
                metadata[f"max_abs_hook_vs_native_{name}"] = diffs
        arrays[f"probability_{name}"] = probabilities
        arrays[f"action_{name}"] = output["action"].float().cpu().numpy()
        metadata[f"{name}_control"] = dict(amp=amp, spatial=3.0, block_calls=counts)


def save_capture(target, arrays, metadata):
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays["metadata"] = np.array(json.dumps(metadata, ensure_ascii=False))
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(target)


if __name__ == "__main__":
    main()
