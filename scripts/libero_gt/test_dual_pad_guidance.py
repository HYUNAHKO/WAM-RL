"""Check that the bilateral geometry and native chunk selection are frame-consistent."""

import unittest
import numpy as np
from dual_pad_guidance import REFERENCE_PADS, score_native, target_pads


class DualPadTest(unittest.TestCase):
    def test_rigid_motion_and_side_order(self):
        plate = np.array([0.15, -0.1, 0.8])
        pads = REFERENCE_PADS + plate
        bowl = plate + np.array([-0.4, 0.0, 0.01])
        recovered, _ = target_pads(plate, np.eye(3), pads, bowl)
        np.testing.assert_allclose(recovered, pads, atol=1e-8)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        offset = np.array([0.05, 0.2, 0.0])
        moved = lambda x: x @ rotation.T + offset
        newpair, _ = target_pads(moved(plate), rotation, moved(pads), moved(bowl))
        np.testing.assert_allclose(newpair, moved(recovered), atol=1e-8)

    def test_original_chunks_are_only_ranked(self):
        plate = np.array([0, 0, 0.8])
        pads = REFERENCE_PADS + plate
        info = dict(
            phase="secure",
            current_target_error_m=0.02,
            current_goal_distance_m=0.36,
            target_pair_world_m=pads.tolist(),
        )
        geom = dict(plate=plate, pads=pads)
        goal = plate + np.array([0.36, 0, 0])
        s = lambda act: score_native(act, geom, info, goal)
        opened = np.zeros((32, 7))
        opened[:, -1] = -1
        closed = opened.copy()
        closed[:, -1] = 1
        delayed = opened.copy()
        delayed[10:20, -1] = 1
        before = delayed.copy()
        self.assertLess(s(closed)["cost"], s(opened)["cost"])
        self.assertEqual(s(delayed)["prefix"], 20)
        np.testing.assert_array_equal(delayed, before)
        info["current_target_error_m"] = 0.08
        self.assertEqual(s(delayed)["prefix"], 10)
