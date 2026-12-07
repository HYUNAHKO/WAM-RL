"""Paired flow-velocity preference loss for continuous native FastWAM action prefixes.

Supply callbacks for a trainable actor and a frozen reference on the same encoded
observation. Both receive the same noisy actions and timesteps. Targets must be
normalized using the checkpoint's dataset statistics and action convention.
"""

import torch
import torch.nn.functional as F


def preference_loss(
    actor_velocity, reference_velocity, *, chosen, rejected, valid, timestep, scheduler, noise, beta=0.1
):
    if (
        chosen.ndim != 3
        or chosen.shape != rejected.shape
        or chosen.shape != noise.shape
        or chosen.shape[-1] != 7
        or valid.shape != chosen.shape[:2]
        or valid.dtype != torch.bool
        or not torch.all(valid.any(dim=1))
        or timestep.shape != (len(chosen),)
        or beta <= 0
    ):
        raise ValueError("Expected paired [batch,time,7] model-space actions and valid prefix masks.")
    if torch.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("Valid positions must be a contiguous executed prefix.")
    # Both examples have the same unsupervised Gaussian tail, with no unexecuted
    # proposal leaking into a bidirectional native action attention block.
    keep = valid.unsqueeze(-1)
    paired = torch.cat([chosen, rejected])
    paired_noise = torch.cat([noise, noise])
    times = torch.cat([timestep, timestep])
    mask = torch.cat([keep, keep])
    noisy = scheduler.add_noise(paired, paired_noise, times)
    noisy = torch.where(mask, noisy, paired_noise)
    target = scheduler.training_target(paired, paired_noise, times)

    def error(model):
        pred = model(noisy, times)
        if pred.shape != target.shape:
            raise ValueError("Velocity prediction shape does not match the action tensor.")
        squared = (pred.float() - target.float()).square()
        weights = scheduler.training_weight(times).float()
        return weights * (squared * mask).sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) * chosen.shape[-1])

    policy_err = error(actor_velocity)
    with torch.no_grad():
        ref_err = error(reference_velocity)
    delta_chosen, delta_rejected = (policy_err - ref_err).chunk(2)
    margin = beta * (delta_rejected - delta_chosen)
    loss = -F.logsigmoid(margin).mean()
    return loss, dict(
        mean_margin=margin.detach().mean(),
        chosen_relative_error=delta_chosen.detach().mean(),
        rejected_relative_error=delta_rejected.detach().mean(),
    )
