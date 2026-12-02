"""Find where FAST-WAM training goes non-finite on RoboFollow data (no DeepSpeed, single batch)."""
import os
import sys, math
from pathlib import Path
import torch
import hydra
from omegaconf import OmegaConf
from hydra.utils import instantiate

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party/FastWAM"
sys.path.insert(0, str(FW / "src"))
from fastwam.utils.config_resolvers import register_default_resolvers  # noqa
from fastwam.utils import misc  # noqa
register_default_resolvers()


def finite(t):
    return bool(torch.isfinite(t).all())


@hydra.main(config_path=str(FW / "configs"), config_name="train", version_base="1.3")
def main(cfg):
    misc.register_work_dir(str(W / "runs/debug_nan"))
    Path(W / "runs/debug_nan").mkdir(parents=True, exist_ok=True)
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda:0")
    ds = instantiate(cfg.data.train)
    model.train()
    n_bad_batches = 0
    for i in range(int(cfg.get("n_batches", 6))):
        idx = torch.randint(len(ds), (int(cfg.batch_size),)).tolist()
        samples = [ds[j] for j in idx]
        batch = torch.utils.data.default_collate(samples)
        for k, v in batch.items():
            if torch.is_tensor(v) and v.is_floating_point() and not finite(v):
                print(f"batch {i}: NON-FINITE INPUT {k} idx={idx}")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, ld = model.training_loss(batch)
        print(f"batch {i}: loss={float(loss):.4f} {ld}", flush=True)
        model.zero_grad(set_to_none=True)
        loss.backward()
        bad = [(n, p.grad.dtype) for n, p in model.named_parameters() if p.grad is not None and not finite(p.grad)]
        gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in model.parameters() if p.grad is not None and finite(p.grad)))
        print(f"batch {i}: finite-grad norm={gn:.3f}; non-finite grad params={len(bad)} first={bad[:5]}", flush=True)
        n_bad_batches += bool(bad)
    print("SUMMARY bad_batches", n_bad_batches)


if __name__ == "__main__":
    main()
