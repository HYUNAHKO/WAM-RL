"""Exercise the native mask, solver bounds, parameter freeze and full-schedule rerun."""

import unittest

import numpy as np
import torch

from query_attention_search import optimize_actor, query_bias


class NativeSchedule:
    @staticmethod
    def step(noise, delta, x):
        return x + delta * noise


class SmallActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(1.0))
        self.infer_action_scheduler = NativeSchedule()

    def predict(self, latents_action, timestep_action, action_attention_mask):
        # Differentiable stand-in only for the CPU regression, never for the rollout.
        signal = action_attention_mask[:, 0].tanh()[None, :, None] * self.factor
        return torch.cat([signal * 0.03, torch.zeros_like(latents_action[:, :, 1:6]), signal * 0.15], -1)


class QueryAttentionSearchTest(unittest.TestCase):
    def test_supported_plate_is_distinct_from_an_airborne_carry(self):
        from tilt_grasp_guidance import geometry_stage

        for arguments, expected in [
            ((0, 0, True, False, 0.13, 0.35), "reach"),
            ((0.018, 9, True, True, 0.05, 0.35), "wedge"),
            ((0.04, 23, True, True, 0.03, 0.35), "secure"),
            ((0.04, 27, False, True, 0.03, 0.35), "carry"),
            ((0.04, 27, False, True, 0.03, 0.04), "place"),
        ]:
            self.assertEqual(geometry_stage(*arguments), expected)

    def test_groups_and_native_forbidden_keys(self):
        native = torch.ones(32, 326, dtype=torch.bool)
        native[1, 1] = False
        b = torch.zeros(1, 3, 7, 14)
        b[..., 0, 0] = 1
        c = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        a = query_bias(native, b, c, torch.zeros(3, 7, 14), torch.float32)
        self.assertEqual(a[[0, 4, 10, 20], 0].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(torch.isneginf(a[1, 1]))
        self.assertTrue((a[:, 294:] == 0).all())

    def test_solver_only_changes_attention_and_reduces_native_forward_loss(self):
        model = SmallActor()
        saved = dict(
            latents_action=torch.zeros(1, 32, 7),
            action_attention_mask=torch.ones(32, 326, dtype=torch.bool),
        )
        basis = np.zeros((1, 3, 7, 14), np.float32)
        basis[..., 0, 0] = 1
        cfg = dict(
            basis=basis,
            scale=np.ones(7),
            offset=np.zeros(7),
            rounds=2,
            physical=dict(horizon=10, desired_displacement_m=[0.01, 0, 0], desired_closing=False),
        )
        a, b, stats = optimize_actor(
            model,
            model.predict,
            saved,
            [torch.tensor([1.0]), torch.tensor([0.5])],
            [torch.tensor(-0.5), torch.tensor(-0.5)],
            np.zeros((3, 7, 14), np.float32),
            cfg,
        )
        self.assertTrue(torch.equal(a, torch.zeros_like(a)))
        self.assertIsNone(model.factor.grad)
        self.assertTrue(model.factor.requires_grad)
        self.assertEqual(float(model.factor), 1.0)
        self.assertLess(stats["objective_after"], stats["objective_before"])
        self.assertFalse(torch.equal(a, b))
