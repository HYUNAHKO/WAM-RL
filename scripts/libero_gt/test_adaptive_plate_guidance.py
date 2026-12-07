"""CPU checks for object grounding, camera coordinates, phase gates, and motion-corrected IDM."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from adaptive_plate_guidance import adaptive_inference, fields, guidance_phase
from local_guidance import make_local_bias
import test_local_guidance as local_tests
from adaptive_plate_selector import candidate_score, selection_mode
from adaptive_plate_pickup import pickup_phase, verb_field
from action_video_guidance import additive_action_mask
from transport_plate_selector import carry_score, make_e_request
from action_video_guidance import action_video_mask
from adaptive_transport_bank import choose, evaluate_action


def example(profile="segmented", phase="acquire"):
    plate = np.zeros((224, 224), np.uint8)
    bowl = plate.copy()
    cv2.ellipse(plate, (110, 151), (26, 16), 0, 0, 360, 1, -1)
    cv2.circle(bowl, (98, 108), 15, 1, -1)
    return dict(
        arm="adaptive",
        profile=profile,
        phase=phase,
        plate_uv=[110, 151],
        stove_uv=[64, 106],
        plate_mask=plate,
        bowl_mask=bowl,
        eef_uv=[105, 95],
        wrist_plate_mask=np.zeros_like(plate),
        wrist_bowl_mask=np.zeros_like(plate),
        wrist_eef_uv=None,
    )


class AdaptiveTest(unittest.TestCase):
    def test_fixed_cache_action_bank_identity_and_weak_grasp_gate(self):
        class Scheduler:
            def build_inference_schedule(self, num_inference_steps, device, dtype, shift_override):
                return torch.tensor([2.0, 1.0], device=device, dtype=dtype), torch.tensor(
                    [-0.3, -0.7], device=device, dtype=dtype
                )

            def step(self, noise, delta, sample):
                return sample + delta * noise

        class Native:
            infer_action_scheduler = Scheduler()

            def _denoise_action_with_video_cache(self, **kw):
                return kw["latents_action"] * 0.1 + kw["action_attention_mask"][0, 0]

        model = Native()
        initial = torch.ones(1, 32, 7)
        x = initial.clone()
        native = torch.ones(32, 326, dtype=torch.bool)
        field = np.zeros((3, 7, 14), np.float32)
        other = field.copy()
        other[0, 0, 0] = 2.0
        with action_video_mask(model, field, 2, {"J_current": field, "other": other}) as result:
            for t, dt in zip([2.0, 1.0], [-0.3, -0.7]):
                n = model._denoise_action_with_video_cache(
                    latents_action=x,
                    timestep_action=torch.tensor([t]),
                    video_cache_k=[torch.ones(1, 294, 8)],
                    action_attention_mask=native,
                )
                x = model.infer_action_scheduler.step(n, dt, x)
        torch.testing.assert_close(x[0], result["raw_action_bank"]["J_current"], rtol=0, atol=0)
        self.assertFalse(torch.equal(x[0], result["raw_action_bank"]["other"]))
        a = np.zeros((32, 7))
        a[:, -1] = -1
        plate = np.zeros(3)
        stove = np.array([0.3, 0, 0])
        b = a.copy()
        b[:10, 0] = 0.2
        rows = {
            "J_current": evaluate_action(a, plate, stove),
            "progress_open": evaluate_action(b, plate, stove),
        }
        self.assertEqual(choose(rows, False), "J_current")
        b[:10, -1] = 1
        rows["firm"] = evaluate_action(b, plate, stove)
        self.assertEqual(choose(rows, False), "firm")

    def test_e_delegates_exactly_to_r_then_existing_j(self):
        req = {"mode": "idm", "text": "Put the plate on the stove", "seed": 42}
        data = {"left_contact": [False], "right_contact": [False]}
        spec = {"arm": "adaptive", "profile": "rim", "phase": "acquire"}
        with patch("adaptive_plate_guidance.make_simulator_guidance", return_value=spec) as r:
            before, meta = make_e_request(req, None, data, [], 0, [100, 140], [50, 70])
        self.assertIs(before["local_guidance"], spec)
        self.assertEqual(before["seed"], 42)
        self.assertNotIn("action_video_field", before)
        self.assertEqual(r.call_args.args[3], "R")
        self.assertEqual(meta["phase"], "prefix_R")
        data["right_contact"].append(True)
        direct = ({**req, "action_video_field": "J"}, {"phase": "J"})
        with patch("action_video_guidance.make_j_request", return_value=direct):
            self.assertIs(make_e_request(req, None, data, [], 10, [100, 140], [50, 70]), direct)

    def test_carry_selector_preserves_actions_and_allows_native_release_near_site(self):
        opened = np.zeros((32, 7))
        opened[:, -1] = -1
        closed = opened.copy()
        closed[:, -1] = 1
        plate = np.zeros(3)

        def score(a, distance):
            return carry_score(
                a, plate, np.array([distance, 0.0, 0.0]), [70, 110], [70, 74], None, None
            )["cost"]

        self.assertGreater(score(opened, 0.38), score(closed, 0.38))
        self.assertEqual(score(opened, 0.04), score(closed, 0.04))
        np.testing.assert_array_equal(opened[:, -1], -np.ones(32))

    def test_action_queries_receive_only_native_visible_video_keys(self):
        from torch.nn.functional import scaled_dot_product_attention

        torch.manual_seed(23)
        q = torch.randn(1, 2, 32, 8)
        k = torch.randn(1, 2, 326, 8)
        v = torch.randn_like(k)
        visible = torch.ones(32, 326, dtype=torch.bool)
        visible[4, 8] = False
        z = torch.zeros(3, 7, 14)
        neutral = additive_action_mask(visible, z, q.dtype)
        torch.testing.assert_close(
            scaled_dot_product_attention(q, k, v, visible),
            scaled_dot_product_attention(q, k, v, neutral),
            rtol=0,
            atol=0,
        )
        z[1, 3, 2] = 2.5
        activated = additive_action_mask(visible, z, q.dtype)
        self.assertTrue(torch.isneginf(activated[4, 8]))
        self.assertTrue((activated[:, 294:] == 0).all())
        self.assertTrue((activated[:, 98 + 3 * 14 + 2] == 2.5).all())
        self.assertEqual(int((activated > 0).sum()), 32)

    def test_stage_prompt_requires_a_real_plate_contact_then_a_measured_lift(self):
        traces = dict(
            left_contact=[False, False], right_contact=[False, False], obj_pos=np.zeros((2, 1, 3))
        )
        self.assertEqual(pickup_phase(traces, ["plate_1"], "KG"), "prefix_W")
        self.assertEqual(pickup_phase(traces, ["plate_1"], "KR"), "prefix_R")
        traces["left_contact"][1] = True
        self.assertEqual(pickup_phase(traces, ["plate_1"], "KG"), "pickup")
        traces["obj_pos"][1, 0, 2] = 0.031
        self.assertEqual(pickup_phase(traces, ["plate_1"], "KG"), "place")
        fields = verb_field(example(), dict(external=[[82, 110], [85, 112]], wrist=[None, None]))
        self.assertEqual(fields.shape, (3, 7, 14))
        self.assertGreater(fields[0, 3, 2], 2)
        self.assertTrue((fields[:, :, 7:] == 0).all())
        self.assertLessEqual(float(fields.max()), 2.5)

    def test_grounding_tokens_and_views(self):
        spec = example()
        maps, info = fields(spec)
        plate = maps["plate"]
        self.assertEqual(plate.shape, (3, 7, 14))
        self.assertGreater(plate[0, 4, 3], info["global_gain"])
        self.assertLess(plate[0, 3, 3], info["global_gain"])
        self.assertTrue((plate[:, :, 7:] == info["global_gain"]).all())
        self.assertTrue((maps["stove"] == 0).all())
        spec["phase"] = "carry"
        maps, info = fields(spec)
        tokens = {"plate": [17], "stove": [20, 21]}
        terms = [dict(word=w, field=f) for w, f in maps.items()]
        full = make_local_bias(terms, tokens, 129, 3, 7, 14, "cpu").reshape(3, 7, 14, 129)
        self.assertTrue(torch.equal(full[..., 20], full[..., 21]))
        self.assertGreater(float(full[0, 3, 2, 20]), 3.5)
        self.assertTrue(torch.equal(full[..., 1], torch.zeros_like(full[..., 1])))
        unaltered = torch.softmax(torch.zeros(129), 0)
        changed = torch.softmax(full[0, 4, 3], 0)
        self.assertGreater(float(changed[17]), float(unaltered[17]))
        zero = make_local_bias(
            [dict(word="plate", field=np.zeros((3, 7, 14)))], tokens, 129, 3, 7, 14, "cpu"
        )
        self.assertEqual(float(zero.abs().max()), 0.0)

    def test_phase_and_visible_rim(self):
        self.assertEqual(guidance_phase(False, False, 0.15, 0.05), "acquire")
        self.assertEqual(guidance_phase(True, False, 0.015, 0.2), "secure")
        self.assertEqual(guidance_phase(True, True, 0.06, 0.2), "carry")
        self.assertEqual(guidance_phase(True, True, 0.06, 0.04), "place")
        a, _ = fields(example())
        b, info = fields(example("rim"))
        x, y = info["cameras"]["external"]["rim_uv"]
        self.assertGreater(151 - y, 10)
        self.assertTrue(example()["plate_mask"][y, x])
        self.assertGreater(float(np.abs(a["plate"] - b["plate"]).max()), 0.1)

    def test_generated_motion_controls_final_action(self):
        for velocity, n in [((0, 0), 1), ((5, -2), 2)]:
            mask, video = local_tests.LocalGuidanceTest.video(velocity)
            spec = example()
            spec.update(plate_mask=mask, plate_uv=[106, 151])
            calls = []

            def predict(req):
                calls.append(req["inject"]["terms"])
                return dict(action=np.full((32, 7), len(calls)), video=video)

            r = adaptive_inference(
                dict(
                    rgb=video[0],
                    mode="idm",
                    text="Put the plate on the stove",
                    local_guidance=spec,
                    want_video=True,
                ),
                predict,
            )
            self.assertEqual(len(calls), n)
            self.assertTrue((r["action"] == n).all())
            self.assertEqual(r["guidance"]["motion_applied"], n == 2)
            np.testing.assert_array_equal(r["video"], video)
            self.assertIn("guidance_fields", r)

    def test_level_carry_selection_uses_only_the_four_native_actions(self):
        from adaptive_transport_bank import level_carry_cost

        plate = np.array([0.0, 0.0, 0.90])
        stove = np.array([0.35, 0.0, 0.88])
        carry = np.zeros((32, 7))
        carry[:4, 0] = 0.2
        carry[:4, -1] = 1

        def cost(actions):
            return level_carry_cost(actions, plate, stove, 0.14, False)["level_cost"]

        for component, value in ((2, 0.8), (-1, -1), (3, 1.0)):
            other = carry.copy()
            other[:4, component] = value
            self.assertLess(cost(carry), cost(other))
        other[4:] = 1
        other[:4] = carry[:4]
        self.assertEqual(cost(carry), cost(other))

    def test_selector_distinguishes_open_retraction_from_closed_lift(self):
        geometry = dict(
            rim=np.array([0.0, 0.0, 0.0]),
            bowl=np.array([0.12, 0, 0]),
            plate=np.array([0.045, 0.0, 0.0]),
            pads=np.array([[0.0, -0.018, 0.005], [0.0, 0.018, 0.005]]),
            plate_index=0,
        )
        open_action = np.zeros((32, 7))
        open_action[:10, 2] = 0.16
        open_action[:, -1] = -1
        pick_action = open_action.copy()
        pick_action[:10, -1] = 1
        opened = candidate_score(open_action, geometry, "secure", None, None, True)
        closed = candidate_score(pick_action, geometry, "secure", np.zeros(2), np.zeros(2), True)
        self.assertLess(closed["cost"], opened["cost"])
        states = dict(
            left_contact=[False] * 30 + [True] * 5,
            right_contact=[False] * 35,
            left_pad_contact=[False] * 35,
            right_pad_contact=[False] * 35,
            obj_pos=np.zeros((35, 1, 3)),
        )
        self.assertEqual(selection_mode(geometry, states, 40), "secure")
        self.assertIsNone(selection_mode(geometry, states, 110))
        states["left_pad_contact"][-5:] = [True] * 5
        states["right_pad_contact"][-5:] = [True] * 5
        states["obj_pos"][-5:, 0, 2] = 0.04
        self.assertIsNone(selection_mode(geometry, states, 40))


if __name__ == "__main__":
    unittest.main()
