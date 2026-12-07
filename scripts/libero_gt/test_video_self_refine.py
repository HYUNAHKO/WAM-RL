"""Analytic regression checks for the video flows, original causal control and ROI noise transfer."""

import unittest

import numpy as np
import torch

from original_forecast_bridge import evidence_from_video
from video_self_refine import video_refiner
from video_trajectory_noise import make_trajectory_spec, transport_noise


class Scheduler:
    num_train_timesteps = 1000
    @staticmethod
    def step(v, dt, z):
        return z + dt * v

    def build_inference_schedule(self, num_inference_steps):
        sigma = torch.linspace(1., 0., num_inference_steps + 1)
        return sigma[:-1] * 1000, sigma[1:] - sigma[:-1]


class Surrogate:
    def __init__(self):
        self.infer_video_scheduler = Scheduler()
    def _denoise_video(self, latents_video, **_):
        return latents_video.square() * 0.05
    def _joint_denoise_core(self, latents_video, latents_action, **kwargs):
        return self._denoise_video(latents_video, **kwargs), latents_action + latents_video[:, :, :1].mean()
    def _denoise_action_with_video_cache(self, **_):
        pass


def run(profile, joint=False):
    model = Surrogate()
    z = torch.randn((1, 8, 3, 14, 28), generator=torch.Generator().manual_seed(32))
    obs = z[:, :, :1].clone()
    action = torch.zeros(1)
    spec = None if profile is None else {"profile": profile}
    with video_refiner(model, spec, 10, joint=joint) as stats:
        t, d = model.infer_video_scheduler.build_inference_schedule(num_inference_steps=10)
        for tick, dt in zip(t, d):
            kw = dict(latents_video=z, timestep_video=tick[None])
            if joint:
                v, a = model._joint_denoise_core(latents_action=action, **kw)
                action += a * dt
            else:
                v = model._denoise_video(**kw)
            z = model.infer_video_scheduler.step(v, dt, z)
            z[:, :, :1] = obs
    return z, action, stats


class RefinementTest(unittest.TestCase):
    def test_temporal_links_preserve_causality_current_queries_and_wrist(self):
        from video_temporal_attention import make_temporal_spec, temporal_attention_field
        positive = np.zeros((224,224),bool)
        wrong = positive.copy()
        hand = positive.copy()
        positive[32:64,32:64] = True
        wrong[64:96,128:160] = True
        hand[96:128,32:64] = True
        native = torch.ones(294,294,dtype=torch.bool)
        native[:98,98:] = False
        spec = make_temporal_spec(positive,hand,wrong,[48,48],[160,72],False,0.)
        zero, _ = temporal_attention_field(spec,native,torch.float32)
        self.assertIs(zero,native)
        spec["gain"]=2.
        additive, info = temporal_attention_field(spec,native,torch.float32)
        self.assertEqual(info["positive_edges"]>0,True)
        self.assertEqual(info["negative_edges"]>0,True)
        self.assertTrue(torch.equal(torch.isneginf(additive),~native))
        self.assertFalse(additive[:98,:98].any())
        self.assertFalse(additive[98:,98:].any())
        wrist = torch.arange(98) % 14 >= 7
        self.assertFalse(additive[98:,:98].reshape(2,98,98)[:,wrist].any())
        self.assertFalse(additive[98:,:98][:,wrist].any())

    def test_identity_and_selective_update(self):
        baseline, a, _ = run(None, True)
        zero, a0, _ = run("identity", True)
        refined, ar, stats = run("paper_i2v", True)
        self.assertTrue(torch.equal(baseline, zero) and torch.equal(a, a0) and torch.equal(a, ar))
        self.assertTrue(torch.equal(baseline[:, :, :1], refined[:, :, :1]))
        self.assertFalse(torch.equal(baseline[:, :, 1:], refined[:, :, 1:]))
        self.assertTrue(torch.equal(refined, run("paper_i2v", True)[0]))
        self.assertEqual((stats["original_steps"], stats["extra_video_nfe"]), (10, 5))
        self.assertEqual(run("dense_ode")[2]["original_steps"], 15)

    def test_trajectory_preserves_condition_wrist_and_mask_exterior(self):
        z = torch.randn((1, 24, 3, 14, 28), generator=torch.Generator().manual_seed(47))
        mask = np.zeros((224,224), bool)
        mask[65:100, 76:120] = True
        spec = make_trajectory_spec(mask, mask, [90, 80], [50, 40], True)
        changed, metrics = transport_noise(z, spec)
        self.assertTrue(metrics["first_slot_identical"] and metrics["wrist_identical"])
        self.assertGreater(metrics["changed_rms"], 0.)
        self.assertTrue(torch.equal(changed[..., :2, :], z[..., :2, :]))
        self.assertTrue(torch.equal(changed, transport_noise(z, spec)[0]))
        empty = np.zeros_like(mask)
        spec = make_trajectory_spec(empty, empty, [50, 50], [90, 60], False)
        self.assertTrue(torch.equal(z, transport_noise(z, spec)[0]))

    def test_motionless_forecast_adds_no_semantic_bias(self):
        frames = np.zeros((9,224,448,3), np.uint8)
        mask = np.ones((224,224), bool)
        bias, _ = evidence_from_video(frames, mask, mask)
        self.assertFalse(bias.any())


if __name__ == "__main__":
    unittest.main()
