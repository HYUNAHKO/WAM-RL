"""No-simulator regression checks for strict state matching and the action preference gradient."""

import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from export_placement_preferences import common_action_prefix
from flow_action_preference import preference_loss


class PrefixTests(unittest.TestCase):
    def test_only_first_same_state_action_divergence_is_trainable(self):
        steps = np.array([0, 10, 20])
        a = np.zeros((30, 7))
        b = a.copy()
        b[12, 3] = 1
        obs = [("view0", "prop0"), ("view1", "prop1"), ("view2", "prop2")]
        w = ({}, "train", {}, steps, a, obs)
        l = ({}, "train", {}, steps, b, obs)
        m = common_action_prefix(w, l)
        self.assertEqual((m["physical_step"], m["exclusive_stop"]), (10, 20))
        self.assertIsNone(common_action_prefix(w, w))
        other = [obs[0], ("different view", "prop1"), obs[2]]
        self.assertIsNone(common_action_prefix(w, (*l[:-1], other)))
        other = [obs[0], ("view1", "different proprio"), obs[2]]
        self.assertIsNone(common_action_prefix(w, (*l[:-1], other)))


class ObjectiveTests(unittest.TestCase):
    def test_preferred_gradient_and_mask_with_original_scheduler(self):
        src = (
            Path(__file__).resolve().parents[2]
            / "third_party/FastWAM/src/fastwam/models/wan22/schedulers/scheduler_continuous.py"
        )
        spec = importlib.util.spec_from_file_location("scheduler_regression_test", src)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sched = module.WanContinuousFlowMatchScheduler(1000, 5)
        torch.manual_seed(13)
        policy, ref = torch.nn.Linear(7, 7), torch.nn.Linear(7, 7)
        ref.load_state_dict(policy.state_dict())
        a = torch.randn(2, 32, 7)
        b, noise = torch.randn_like(a), torch.randn_like(a)
        valid = torch.arange(32)[None, :] < torch.tensor([10, 4])[:, None]

        def loss(w, l):
            return preference_loss(
                lambda z, t: policy(z),
                lambda z, t: ref(z),
                chosen=w,
                rejected=l,
                valid=valid,
                timestep=torch.tensor([540.0, 475.0]),
                scheduler=sched,
                noise=noise,
                beta=0.3,
            )[0]

        original = loss(a, b)
        self.assertAlmostEqual(float(original), math.log(2), places=6)
        original.backward()
        self.assertTrue(all(p.grad is None for p in ref.parameters()))
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(p.grad, alpha=-0.1)
        self.assertLess(float(loss(a, b)), float(original))
        self.assertGreater(float(loss(b, a)), float(original))
        a_tail = a.clone()
        a_tail[~valid] = 123456
        self.assertTrue(torch.equal(loss(a, b), loss(a_tail, b)))


if __name__ == "__main__":
    unittest.main()
