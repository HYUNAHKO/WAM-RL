"""Run CPU invariants for the three target-local closed-loop interventions."""
import unittest

import cv2
import numpy as np
import torch

from local_guidance import cell, guided_inference, make_local_bias, motion_centers, track_plate


class LocalGuidanceTest(unittest.TestCase):
    def test_optional_motion_deadband_rejects_subpixel_boundary_crossing(self):
        current=[119.92,160.05]
        crossing=[119.84,159.93]
        genuine=[119.84,156.93]
        trace={"centers":[current,crossing,genuine]}
        self.assertEqual(motion_centers(trace,current),[current,crossing,genuine])
        self.assertEqual(motion_centers(trace,current,2.),[current,current,genuine])
        self.assertNotEqual(cell(current),cell(crossing))
        with self.assertRaises(ValueError):
            motion_centers(trace,current,-1.)

    def test_word_time_and_camera_binding(self):
        plate_centers = [[112,162],[151,158],[160,125]]
        terms = [dict(word="plate",centers=plate_centers),
                 dict(word="stove",centers=[[64,106]]*3)]
        bias = make_local_bias(terms, {"plate":[19],"stove":[22,23]},129,3,7,14,"cpu").reshape(3,7,14,129)
        self.assertTrue(torch.equal(bias[...,22],bias[...,23]))
        self.assertEqual(float(bias[:,:,7:,:].abs().max()),0.)
        self.assertEqual(float(bias[...,0].abs().max()),0.)
        for i, (u,v) in enumerate(plate_centers):
            self.assertEqual(int((bias[i,...,19]>0).sum()),9)
            self.assertEqual(int((bias[i,...,22]>0).sum()),9)
            self.assertEqual(float(bias[i,int(v//32),int(u//32),19]),3.)
            self.assertEqual(float(bias[i,3,2,22]),3.)
        self.assertFalse(torch.equal(bias[0,...,19],bias[2,...,19]))

    @staticmethod
    def video(move, occlude=False):
        """Known textured plate motion with an independent, differently colored moving distractor."""
        rng = np.random.default_rng(42)
        background=np.full((224,224,3),120,np.uint8)
        mask=np.zeros((224,224),np.uint8)
        cv2.ellipse(mask,(106,151),(19,13),0,0,360,1,-1)
        tex=np.zeros_like(background)
        tex[mask>0]=rng.integers(low=35,high=240,size=(int(mask.sum()),3),dtype=np.uint8)
        frames=[]
        for i in range(9):
            shift=np.float32([[1,0,move[0]*i],[0,1,move[1]*i]])
            visible=cv2.warpAffine(mask,shift,(224,224))>0
            plate=cv2.warpAffine(tex,shift,(224,224))
            image=background.copy()
            image[visible]=plate[visible]
            cv2.rectangle(image,(10+8*i,25),(25+8*i,40),(3,50,240),-1)
            if occlude and i>0:
                cv2.rectangle(image,(64,108),(190,187),(8,9,10),-1)
            frames.append(np.concatenate([image,background],axis=1))
        return mask,np.stack(frames)

    def test_object_motion_and_occlusion(self):
        mask, video=self.video((5,-2))
        result=track_plate(video[0],mask,[106,151],video)
        self.assertGreaterEqual(sum(result["accepted"][1:]),7)
        np.testing.assert_allclose(result["centers"][2],[138.5,138],atol=1.5)
        self.assertTrue(any(result["changed_slots"]))
        mask, video=self.video((0,0),occlude=True)
        hidden=track_plate(video[0],mask,[106,151],video)
        self.assertEqual(hidden["centers"],[[106,151]]*3)
        self.assertTrue(hidden["fallback"])

    def test_c_uses_idm_action_from_corrected_pass_only_on_cell_change(self):
        for velocity, expected_calls in [((0,0),1),((5,-2),2)]:
            mask,video=self.video(velocity)
            calls=[]
            def predict(request):
                calls.append(request["inject"]["terms"])
                return {"action":np.full((32,7),len(calls)),"video":video}
            req=dict(text="Put the plate on the stove",mode="idm",rgb=video[0],
                     local_guidance=dict(arm="C",plate_uv=[106,151],stove_uv=[64,106],plate_mask=mask))
            reply=guided_inference(req,predict)
            self.assertEqual(len(calls),expected_calls)
            self.assertEqual(int(reply["action"][0,0]),expected_calls)
            self.assertEqual(reply["guidance"]["stove_cell"],cell([64,106]))
            self.assertEqual(calls[-1][1]["centers"],[[64,106]]*3)


if __name__ == "__main__":
    unittest.main()
