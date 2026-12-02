"""FAST-WAM adapter for RoboFollow's policy API (reset / set_instruction / predict).

Served with `python -m robofollow.serve --factory fastwam_robofollow_policy:make_policy` from the FastWAM env
(RoboTwin root and this scripts/ dir on PYTHONPATH). Inference reuses FastWAM's own RoboTwin deploy code
(`WorldActionRobotWinPolicy`): same 3-camera 384x320 layout, normalisation and `infer_action` call.

Language conditions (diagnosis B1), applied inside set_instruction, so the simulator and the scorer
still see the true task:
  normal      : instruction unchanged
  blank       : "" (empty string; FastWAM prompt template still wraps it)
  shuffled    : instruction of another eval task of the same scene (fixed map from --instruction-map json)
  paraphrase  : alternative wording from --instruction-map json
Every predict call is logged (instruction actually used, chunk) to `log_dir` for LIS / taxonomy analysis.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

W = Path(os.environ["WAM_ROOT"])
FW = W / "third_party/FastWAM"
sys.path.insert(0, str(FW / "experiments/robotwin"))
sys.path.insert(0, str(FW / "src"))
sys.path.insert(0, str(FW))


class FastWAMRoboFollow:
    def __init__(self, ckpt, dataset_stats, task="robofollow_uncond_3cam_384_1e-4", replan_steps=24,
                 num_inference_steps=10, seed=42, mode="normal", instruction_map=None, log_dir=None,
                 return_video=False):
        from fastwam_policy import deploy_policy as dp
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        overrides = [f"task={task}", f"hydra.searchpath=[file://{W}/configs]"]
        with initialize_config_dir(version_base="1.3", config_dir=str(FW / "configs")):
            cfg = compose(config_name="sim_robotwin.yaml", overrides=overrides)
        cfg.model.load_text_encoder = True
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.action_dit_pretrained_path = None
        num_video_frames = (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
        self.inner = dp.WorldActionRobotWinPolicy(
            model_cfg=cfg.model, processor_cfg=cfg.data.train.processor, checkpoint_path=str(ckpt),
            dataset_stats_path=Path(dataset_stats), device="cuda", model_dtype=dp._mixed_precision_to_model_dtype("bf16"),
            action_horizon=int(cfg.data.train.num_frames) - 1, replan_steps=int(replan_steps),
            num_inference_steps=int(num_inference_steps), sigma_shift=None, seed=seed, text_cfg_scale=1.0,
            negative_prompt="", rand_device="cpu", tiled=False, timing_enabled=False,
            num_video_frames=num_video_frames)
        self.replan_steps = int(replan_steps)
        self.mode = mode
        self.map = json.loads(Path(instruction_map).read_text()) if instruction_map else {}
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.true_instruction = None
        self.used_instruction = None
        self.episode = 0
        self.calls = []

    def reset(self):
        self._flush()
        self.inner.reset()
        self.episode += 1
        self.calls = []

    def set_instruction(self, instruction):
        self.true_instruction = instruction
        if self.mode == "normal":
            used = instruction
        elif self.mode == "blank":
            used = ""
        elif self.mode in ("shuffled", "paraphrase"):
            if instruction not in self.map:
                raise KeyError(f"{self.mode}: no mapped instruction for {instruction!r}")
            used = self.map[instruction]
        else:
            raise ValueError(self.mode)
        self.used_instruction = used

    def predict(self, observation):
        if self.log_dir and not self.calls:  # first call of the episode: keep the observation for open-loop LIS
            o = observation["observation"]
            np.savez_compressed(self.log_dir / f"obs0_ep{self.episode:05d}_pid{os.getpid()}.npz",
                                head=o["head_camera"]["rgb"], left=o["left_camera"]["rgb"], right=o["right_camera"]["rgb"],
                                state=np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
                                instruction=np.asarray(self.used_instruction or ""))
        t0 = time.time()
        chunk = self.inner._infer_action_chunk(observation=observation, instruction=self.used_instruction)
        out = np.asarray(chunk[: self.replan_steps], dtype=np.float32)
        self.calls.append({"t": len(self.calls), "infer_s": time.time() - t0,
                           "state": np.asarray(observation["joint_action"]["vector"], dtype=np.float32).tolist(),
                           "chunk": np.asarray(chunk, dtype=np.float32).tolist()})
        return out

    def _flush(self):
        if self.log_dir and self.calls:
            rec = {"episode": self.episode, "mode": self.mode, "true_instruction": self.true_instruction,
                   "used_instruction": self.used_instruction, "calls": self.calls}
            (self.log_dir / f"ep{self.episode:05d}_pid{os.getpid()}.json").write_text(json.dumps(rec))

    def close(self):
        self._flush()


def make_policy(**kwargs):
    return FastWAMRoboFollow(**kwargs)
