"""Pilot for the released original FastWAM: physical same-state action preferences, trainable last projection only."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from export_placement_preferences import file_sha
from flow_action_preference import preference_loss


ORIGINAL_SHA = "1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579"


def original_release(root, checkpoint, device):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    fw = root / "third_party/FastWAM"
    sys.path[:0] = [str(fw / "src"), str(fw)]
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    os.chdir(fw)
    for name, impl in (("eval", eval), ("max", max), ("split", lambda s, i: s.split("/")[int(i)])):
        OmegaConf.register_new_resolver(name, impl, replace=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(fw / "configs")):
        cfg = compose(config_name="sim_libero.yaml", overrides=["task=libero_uncond_2cam224_1e-4"])
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
    model.load_checkpoint(str(checkpoint))
    model = model.to(device).eval().requires_grad_(False)
    proc = instantiate(cfg.data.train.processor).eval()
    proc.set_normalizer_from_stats(
        load_dataset_stats_from_json(str(checkpoint.with_name(checkpoint.stem + "_dataset_stats.json")))
    )
    return model, proc


def condition(model, processor, prompt, image, proprio):
    """Get exactly the native observation caches before the first action estimate."""
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    state_key = processor.shape_meta["state"][0]["key"]
    state = {"state": {state_key: torch.tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state = processor.normalizer.forward(processor.action_state_transform(state))["state"][state_key]
    x = (
        torch.tensor(image).permute(2, 0, 1)[None].to(device=model.device, dtype=model.torch_dtype)
        * (2.0 / 255.0)
        - 1
    )
    captured = {}

    class HaveCondition(Exception):
        pass

    def grab(**kwargs):
        captured.update({k: v for k, v in kwargs.items() if k not in ("latents_action", "timestep_action")})
        raise HaveCondition()

    with patch.object(model, "_denoise_action_with_video_cache", grab):
        try:
            model.infer_action(
                prompt=DEFAULT_PROMPT.format(task=prompt),
                input_image=x,
                action_horizon=32,
                proprio=state,
                num_inference_steps=10,
                sigma_shift=5.0,
                seed=42,
                compile_action_infer=False,
            )
        except HaveCondition:
            pass
    if not captured or captured["action_attention_mask"].shape != (32, 130):
        raise RuntimeError("The original 98 observed-image keys and 32 action keys were not captured")
    return captured


def run(args, frozen=None):
    started = monotonic()
    root = Path(__file__).resolve().parents[2]
    export = args.dataset.resolve()
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    rows = [json.loads(s) for s in (export / "pairs.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("No verified train preferences; no model has been loaded.")
    if args.steps <= 0 or args.lr <= 0 or args.beta <= 0:
        raise ValueError("Steps, learning rate and beta must be positive.")
    checkpoint = root / "checkpoints/fastwam_release/libero_uncond_2cam224.pt"
    if frozen is None and file_sha(checkpoint) != ORIGINAL_SHA:
        raise ValueError("Reference checkpoint does not match the original release.")
    source = export / "matched_prefixes.npz"
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(root / "checkpoints"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    model, processor = frozen if frozen is not None else original_release(root, checkpoint, "cuda")
    # Model/config construction may consume RNG. Fix the pilot noise and timestep independently.
    torch.manual_seed(args.seed)
    sched = model.train_action_scheduler
    head = model.action_expert.head
    if (head.in_features, head.out_features) != (1024, 7):
        raise ValueError("Unexpected native original output projection")
    dweight = torch.nn.Parameter(torch.zeros_like(head.weight, dtype=torch.float32))
    dbias = torch.nn.Parameter(torch.zeros_like(head.bias, dtype=torch.float32))
    opt = torch.optim.AdamW([dweight, dbias], lr=args.lr, weight_decay=0)
    normalizer = processor.normalizer.normalizers["action"][processor.shape_meta["action"][0]["key"]]

    # Keep the bulk of the model frozen. Only the FP32 7 x 1024 plus 7 bias deltas have gradients.
    def normalize(data, role, row):
        actions = torch.tensor(data[role + "_env_actions"][row], dtype=torch.float32)
        continuous = data[role + "_grip_margin_available"][row]
        grip = torch.tensor(data[role + "_continuous_grip"][row]) if continuous else actions[:, -1]
        actions[:, -1] = (1 - grip) * 0.5
        return normalizer.forward(actions).unsqueeze(0).to(model.device)

    history = []
    if args.one_pass:
        if args.steps != len(train):
            raise ValueError("One-pass pilot requires one optimizer step per independent training pair")
        sampling_order = generator.permutation(len(train))
    else:
        sampling_order = generator.integers(len(train), size=args.steps)
    with np.load(source, allow_pickle=False) as data:
        for i in range(args.steps):
            rec = train[int(sampling_order[i])]
            k = rec["training_tensor_row"]
            obs = condition(model, processor, rec["prompt"], data["rgb"][k], data["proprio"][k])
            valid = torch.as_tensor(data["valid_prefix"][k], device=model.device)[None]
            w, l = normalize(data, "chosen", k), normalize(data, "rejected", k)
            noise = torch.randn_like(w)
            timestep = sched.sample_training_t(1, model.device, torch.float32)
            predictions = []
            hidden = []

            def latent_input(_, inputs):
                hidden.append(inputs[0].detach().float())

            def current(noisy, times):
                with head.register_forward_pre_hook(latent_input), torch.no_grad():
                    for item, time in zip(noisy, times):
                        prediction = model._denoise_action_with_video_cache(
                            latents_action=item[None].to(model.torch_dtype),
                            timestep_action=time[None].to(model.torch_dtype),
                            **obs
                        )
                        predictions.append(prediction.float())
                return torch.cat(predictions) + F.linear(torch.cat(hidden), dweight, dbias)

            def reference(noisy, times):
                # Same noise, times, input, observed keys/values and reference. Cache this
                # reference forward computed alongside the frozen hidden activations above.
                return torch.cat(predictions)

            loss, stat = preference_loss(
                current,
                reference,
                chosen=w,
                rejected=l,
                valid=valid,
                timestep=timestep,
                scheduler=sched,
                noise=noise,
                beta=args.beta,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite preference loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_([dweight, dbias], 1.0))
            if not np.isfinite(grad):
                raise ValueError("Nonfinite action-head gradient")
            opt.step()
            with torch.no_grad():
                deploy_weight = (head.weight.float() + dweight).to(head.weight.dtype)
                deploy_bias = (head.bias.float() + dbias).to(head.bias.dtype)
                projected_reference = torch.cat(
                    [F.linear(h.to(head.weight.dtype), head.weight, head.bias).float() for h in hidden]
                )
                if not torch.equal(projected_reference, torch.cat(predictions)):
                    raise RuntimeError(
                        "Frozen projection does not reproduce the observed native action velocity"
                    )
                projected_actor = torch.cat(
                    [F.linear(h.to(head.weight.dtype), deploy_weight, deploy_bias).float() for h in hidden]
                )
                deployed_loss, deployed_stats = preference_loss(
                    lambda z, t: projected_actor,
                    reference,
                    chosen=w,
                    rejected=l,
                    valid=valid,
                    timestep=timestep,
                    scheduler=sched,
                    noise=noise,
                    beta=args.beta,
                )
            history.append(
                dict(
                    step=i + 1,
                    tensor_row=k,
                    sigma=float(timestep.item() / sched.num_train_timesteps),
                    loss=float(loss.detach()),
                    margin=float(stat["mean_margin"]),
                    grad_norm=grad,
                    same_example_deployed_loss=float(deployed_loss),
                    same_example_deployed_margin=float(deployed_stats["mean_margin"]),
                )
            )
    weight = (head.weight.float() + dweight).detach().to(head.weight.dtype).cpu()
    bias = (head.bias.float() + dbias).detach().to(head.bias.dtype).cpu()
    changed = int((weight != head.weight.cpu()).sum() + (bias != head.bias.cpu()).sum())
    if not changed:
        raise ValueError("Requested updates did not change any parameters at the deployment precision.")
    output.mkdir(parents=True, exist_ok=False)
    torch.save(
        dict(
            format="fastwam-original-dpo-head-v1",
            original_checkpoint_sha256=ORIGINAL_SHA,
            head=dict(weight=weight, bias=bias),
        ),
        output / "original_action_head.pt",
    )
    meta = dict(
        train_pairs=len(train),
        target="original/action_expert.head",
        parameters=7175,
        representation="BF16 deploy; FP32 projected deltas",
        preference_sample_sha256=file_sha(source),
        pair_manifest_sha256=file_sha(export / "pairs.jsonl"),
        model_kind="original",
        original_checkpoint_sha256=ORIGINAL_SHA,
        changed_elements=changed,
        args=dict(steps=args.steps, lr=args.lr, beta=args.beta, seed=args.seed, one_pass=args.one_pass),
        history=history,
        elapsed_seconds=monotonic() - started,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        release_stats_sha256=file_sha(checkpoint.with_name(checkpoint.stem + "_dataset_stats.json")),
    )
    (output / "training_receipt.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta, (model, processor)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="output of export_placement_preferences.py")
    p.add_argument("output", type=Path, help="new directory for the head and receipt")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--one-pass", action="store_true", help="seeded permutation visiting every training pair once"
    )
    p.add_argument(
        "--additional-one-pass",
        type=Path,
        nargs=2,
        metavar=("DATASET", "OUTPUT"),
        help="train an independent head from the same pristine frozen model, one visit to each additional pair",
    )
    args = p.parse_args()
    # Resolve paths before the native release setup changes the working directory.
    if args.additional_one_pass:
        extra_data, extra_out = [path.resolve() for path in args.additional_one_pass]
    result, frozen = run(args)
    print(json.dumps(result), flush=True)
    if args.additional_one_pass:
        extra = argparse.Namespace(**vars(args))
        extra.dataset, extra.output, extra.one_pass = extra_data, extra_out, True
        extra.steps = sum(
            json.loads(line)["split"] == "train"
            for line in (extra_data / "pairs.jsonl").read_text().splitlines()
        )
        result, _ = run(extra, frozen)
        print(json.dumps(result), flush=True)
