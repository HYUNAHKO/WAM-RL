# Metrics and tools research notes for WAM language grounding (2026-11-18)

This was read-only research. Code claims come from shallow sparse clones (code and docs only) at these commits:
- LIBERO-plus `4976dc3` (2026-01-21)
- EWMBench `3a5531c` (2025-06-13)
- co-tracker `82e02e8` (2025-01-21)
- lingbot-va `7c6ffa9` (2026-07-10)
- RLinf `8e7e860` (2026-11-18)

"NOT FOUND" means I searched and the information was absent.

---

## 1. LIBERO-Plus (arXiv 2510.13626, repo https://github.com/sylvestf/LIBERO-plus)

### Blank instruction
- Paper §4.1 (https://arxiv.org/html/2510.13626v3):
  - "We introduced a blank instruction experiment."
  - "the language input provided to the model was entirely replaced with an empty value"
  - "no linguistic information was supplied during inference"
- Exact implementation: **NOT FOUND.** The paper does not say whether the "empty value" is an empty string, a placeholder token or a zeroed embedding.
- I checked the released code and found no blank-instruction path:
  - `grep -i blank|empty` over all `.py` and `.md` files only hits `libero/libero/utils/video_utils.py` (an image overlay).
  - I parsed all 4000 `*_language_*.bddl` files. None has an empty `(:language ...)` field; the 12 hits for "empty" are natural sentences such as "The basket looks empty ...".
  - So the blank test was run outside the released benchmark, presumably by passing `""` in each model's own eval client, but this is unverified.
- Project page (https://sylvestf.github.io/LIBERO-plus): "even without any valid language input, the performance of some models remained largely unchanged". It gives no implementation detail.
- **Recommendation for us:** define blank explicitly and report it. Use (a) `""` through the model's normal tokenizer/T5 path, and optionally (b) a zeroed text embedding, because these can differ for T5 or CFG-style WAMs.

### Other language perturbations
- Mechanism: LLM-rewritten instructions are stored directly in BDDL files as `<task>_language_<1..50>.bddl`. There are 4000 files across the 4 suites, and `libero/libero/benchmark/task_classification.json` tags 1537 tasks as `"category": "Language Instructions"`. The scene, goal predicates and initial state are unchanged; only the `(:language ...)` line differs.
- Paper App. A.6: "This dimension employs large language models (LLMs) to rewrite original task instructions". The subtypes are:
  - R1 Distraction: "longer and more conversational forms that contain additional but task-irrelevant contextual cues"
  - R2 Common sense: object names are replaced by commonsense descriptions, e.g. "the white liquid commonly obtained from cows" for milk
  - R3 Reasoning chain: for multi-step instructions
- Which LLM and which prompts: **NOT FOUND** in the paper or the repo.
- Example variants for `libero_object/pick_up_the_milk...`:
  - "Could you put the milk in the basket"
  - "grasp the chilled dairy beverage container and deposit it into the woven carrying holder"
  - "Before the milk spoils could you pick it up and put it in the basket in the pantry"
- Shuffled or other-task instruction perturbation: **NOT FOUND** as a released perturbation. The closest is the goal-replacement test (§4.2): "we replaced the target object in the instruction and the task goal with alternatives within the same scene", e.g. "pick up the alphabet soup was replaced with pick up the tomato sauce".
  - The paper is inconsistent on which suite this was run: §4.2 says layout, App. E says object.
  - Goal-replacement BDDL files are **NOT FOUND** in the repo.

---

## 2. EWMBench (arXiv 2505.09694, repo https://github.com/AgibotTech/EWMBench)

### Code locations
- Metrics: `EWMBench/trajectory_consistency.py`
  - `hausdorff_distance`, `HAUSDORFF`, `dtw_distance`, `NDTW`, `DYNAMICS`, `eval_traj`, `compute_trajectory_consistency`
- Trajectory extraction: `processing/detection_tracking.py::process_video_with_tracking`
- Resizing: `processing/video_resize.py` (cubic resize to 640x480)
- Entry points: `processing.sh`, then `python evaluate.py --dimension 'trajectory_consistency' --config ./config.yaml`

### Trajectory preprocessing (code)
1. Frames are resized to 640x480.
2. A fine-tuned YOLO-World model (`config.yaml: ckpt.yolo_world_ckpt`, weights at HF `agibot-world/EWMBench-model`) is run with `model.track(img, persist=True, conf=0.8)`, i.e. BoT-SORT via ultralytics.
3. Each frame keeps the highest-confidence box per class. Class 0 is the left gripper and class 1 the right gripper.
4. Each trajectory point is the **2D box centre normalised to [0,1]**: `(x_center/640, y_center/480)`. A missed detection becomes `(-1,-1)`.
5. The saved array is `traj.npy` with shape `T x 2(hands) x 2`.
6. `one_traj_interpo_fill`: if more than 80% of frames are invalid, the trajectory is marked invalid and scores 0. Otherwise gaps are filled by linear interpolation, with nearest-valid fill at the ends.
7. **No resampling or length matching** is done. Pred and GT can have different lengths, and both HSD and DTW handle that.
8. The hand to score is the GT hand with the largest spatial extent: `farthest_distance` finds the convex-hull diameter by rotating calipers. Only that one hand is scored, using the same index in pred.

### Formulas (code; the paper matches up to the final rescaling)
- **HSD.** Let `d_H = max(directed_hausdorff(P,G), directed_hausdorff(G,P))`, Euclidean in normalised 2D image coordinates.
  - `HSD_raw = 1 / d_H`
  - `HSD = min(HSD_raw / 24.979, 1)`
  - Paper App. A.3.2 Eq. 3: "HSD_score = 1 / d_symH(G,P)".
- **"NDTW".** This is **not** the Ilharco exp-normalised nDTW:
  - `(D, path) = fastdtw(P, G, dist=euclidean)`
  - `NDTW_raw = 1 / (D / len(path))`, i.e. the inverse of the mean per-aligned-pair distance
  - `NDTW = min(NDTW_raw / 50.202, 1)`
  - Paper Eq. 4: "NDTW_score = 1 / NDTW(G,P)".
  - There is no d_th. The normalisation is by warping-path length, and fastdtw is approximate (default radius=1).
- **DYN.**
  - Velocity is `v = ||Δp||` and acceleration is `a = Δv`.
  - `VR = (min(range_v_gt, range_v_pred)+ε)/(max(...)+ε)`, and AR is defined the same way.
  - `DYN_raw = 0.007·VR/W1(v_pred,v_gt) + 0.003·AR/W1(a_pred,a_gt)`, where W1 is the 1D Wasserstein distance with uniform weights and ε=1e-8.
  - `DYN = min(DYN_raw/22.519, 1)`.
- **Rescaling constants:** `hsd_max = 24.979`, `dyn_max = 22.519`, `ndtw_max = 50.202`, `min = 0.0`, hard-coded in `eval_traj`. The paper (§4.1) only says results are "normalized to between 0 and 1"; the origin of the constants is **NOT FOUND**.
- **Best-of-3 selection:** The paper §3.3 says three candidate trajectories are generated and the best is chosen by Hausdorff distance. **NOT FOUND in the code:** `calculate_means_and_variances` averages over all `gid` trials.
- **Caveat for us:** both scores are reciprocals, so they are unbounded near perfect agreement before clipping, and they depend on pixel scale and image resolution. For a language-grounding diagnosis, consider reporting raw `d_H` and mean-DTW distance in normalised pixels instead.

---

## 3. nDTW (Ilharco et al., arXiv 1907.05446, NeurIPS 2019 ViGIL workshop)
Source: https://arxiv.org/pdf/1907.05446, §2.

- Eq. 1: `DTW(R,Q) = min_{W∈𝒲} Σ_{(i_k,j_k)∈W} δ(r_{i_k}, q_{j_k})`, with step sizes {(1,1),(1,0),(0,1)} and boundaries w_1=(1,1), w_|W|=(|R|,|Q|).
- Eq. 2: **`nDTW(R,Q) = exp( − DTW(R,Q) / (|R| · d_th) )`**
  - Quote: "normalizing it by a factor of 1/(|R|·d_th), where d_th is a sampling rate invariant threshold distance defined for measuring success. ... we take the negative exponential of this normalized value, resulting in a score bounded between 0 and 1".
  - R is the reference, |R| its number of nodes, Q the query/agent path.
- **SDTW:** "SDTW(R, Q) = SR(R, Q) · nDTW(R, Q), where SR(R, Q) is one if the episode was successful and zero otherwise, commonly defined by the threshold distance d_th."
- d_th value: "d_th = 3m in Matterport3D environment" (appendix). Their synthetic grid study uses "1.33 times the average edge length".
- For 2D end-effector tracks, a natural d_th is a pixel or normalised-image distance, e.g. a gripper-size or success radius. It must be fixed a priori and reported.

---

## 4. CoTracker3 (https://github.com/facebookresearch/co-tracker, paper arXiv 2410.11831)

### Install
- torch.hub, no install needed: `torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")` or `"cotracker3_online"`.
- Dev install: `git clone ...; cd co-tracker; pip install -e .; pip install matplotlib flow_vis tqdm tensorboard` (plus `imageio[ffmpeg]` for the demo).

### Checkpoints
HF `facebook/cotracker3` (https://huggingface.co/facebook/cotracker3/tree/main), each about 102 MB, 407 MB total:

| File | Type | Notes |
|---|---|---|
| `scaled_offline.pth` | offline, single window | hub default, `window_len=60` |
| `scaled_online.pth` | online, sliding window | `window_len=16`, `step = window_len//2 = 8` |
| `baseline_offline.pth` | offline | Kubric-only training |
| `baseline_online.pth` | online | Kubric-only training |

Internal model resolution is `(384, 512)`; input video is bilinearly resized and coordinates are rescaled back.

### API (`cotracker/predictor.py`)
- Video tensor: `B T C H W`, float in 0–255.
- `cotracker(video, queries=q)` with `q` of shape **`(B, N, 3)` in format `(t, x, y)`**: "frame index and pixel coordinates" (predictor.py comment). Coordinates are in the input-video pixel frame.
- Alternatives: `grid_size=G` (G×G grid on `grid_query_frame`), `segm_mask=(B,1,H,W)` to restrict the grid, and `backward_tracking=True` to track in both directions. Backward tracking is needed when a query frame t>0 and you want tracks before t.
- A 6×6 support grid is added automatically for query or mask mode and stripped from the output.
- Outputs: `pred_tracks` `B T N 2` (x,y pixels) and `pred_visibility` `B T N 1`.
  - Visibility is **boolean**: the predictor thresholds the raw visibility at `thr = 0.9` (`visibilities = visibilities > thr`).
  - For soft confidence, call `self.model.forward` directly.
- Online usage: `cotracker(video_chunk=video, is_first_step=True, queries=... or grid_size=...)`, then `for ind in range(0, T - step, step): cotracker(video_chunk=video[:, ind:ind+2*step])`.
- TAP-Vid numbers (README):

| Mode | DAVIS δ_avg^vis | RoboTAP δ_avg^vis |
|---|---|---|
| CoTracker3 offline | 76.9 | 78.0 |
| CoTracker3 online | 76.7 | 78.8 |

---

## 5. LingBot-VA (https://github.com/Robbyant/lingbot-va, arXiv 2601.21998)

### Checkpoints
- **The RoboTwin post-train checkpoint exists:** HF `robbyant/lingbot-va-posttrain-robotwin` (also on ModelScope `Robbyant/lingbot-va-posttrain-robotwin`), "LingBot-VA-Posttrain-Robotwin w/ shared backbone".
  - Repo total is **24.4 GB** (HF tree page), with folders `transformer/`, `vae/`, `text_encoder/`, `tokenizer/` and `assets/`.
  - Per-folder sizes: NOT FOUND on that page.
- Other checkpoints: `robbyant/lingbot-va-base` and `robbyant/lingbot-va-posttrain-libero-long` (released 2026-04-24).
- Post-train data: `robbyant/robotwin-clean-and-aug-lerobot`.

### GPU memory (README)
- "Approximately **24GB VRAM** for single-GPU RoboTwin evaluation with offload mode enabled (VAE and text_encoder offloaded to CPU)."
- i2av generation needs about 18 GB.
- Environment: Python 3.10.16, torch 2.9.0, CUDA 12.6, flash-attn.
- You **must** set `attn_mode` in `<model>/transformer/config.json` to `"torch"` or `"flashattn"` for inference (`"flex"` is training only).

### Does it decode predicted video at test time?
**No, not in the RoboTwin and LIBERO server mode** (code, `wan_va/wan_va_server.py`):
- `_infer` fully denoises the video latents. With `video_exec_step=-1` it runs all `num_inference_steps=25` video steps, then 50 action steps.
- It saves the latents asynchronously: `save_async(latents, .../latents_{frame_st_id}.pt)`.
- It returns actions. The VAE is only used to **encode** real observations into the KV cache (`_compute_kv_cache`, `_encode_obs`).
- `decode_one_video` and `export_to_video(... "demo.mp4")` are called only in `generate()`, the `infer_mode == 'i2va'` path (`NGPU=1 CONFIG_NAME='robotwin_i2av' bash script/run_launch_va_server_sync.sh`).
- So predicted future latents are available on disk for analysis and can be decoded offline with the VAE.
- RoboTwin config (`wan_va/configs/va_robotwin_cfg.py`):
  - 256×320 resolution, 3 cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`)
  - `frame_chunk_size=2`, `action_per_frame=16`, `action_dim=30`, `attn_window=72`
  - `guidance_scale=5` (video CFG), `action_guidance_scale=1`
  - `snr_shift=5.0`, `action_snr_shift=1.0`

### Running the RoboTwin eval (README)
1. Install RoboTwin 2.0 per the official docs, pinned to commit `2eeec322` (`git clone https://github.com/RoboTwin-Platform/RoboTwin.git && git checkout 2eeec322`).
2. Use the README's modified `script/requirements.txt` (sapien==3.0.0b1, mplib==0.2.1, ...) and pytorch3d from `@stable`, then run `bash script/_install.sh` and `bash script/_download_assets.sh`.
3. Start the server: `bash evaluation/robotwin/launch_server.sh`. This runs `torchrun wan_va/wan_va_server.py --config-name robotwin --port 29056`; the multi-GPU variant is `launch_server_multigpus.sh`.
4. Start the client: `bash evaluation/robotwin/launch_client.sh results/ adjust_bottle`.
   - It uses `task_config=demo_clean`, `seed=0` and the websocket client `evaluation.robotwin.eval_polict_client_openpi`.
   - `launch_client_multigpus.sh <save_root> <task_group_id 0-6>` pads 50 tasks to 56 and splits them into 7 groups.
   - Server and client "must be deployed on the same machine". Stats are computed by `evaluation/robotwin/calc_stat.py`.

---

## 6. RLinf (https://rlinf.readthedocs.io, repo https://github.com/RLinf/RLinf)

### RoboTwin 2.0 RL support
Yes (https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/robotwin.html):
- "RoboTwin 2.0 is a dual-arm manipulation benchmark".
- Models: **OpenVLA-OFT, π₀ / π₀.₅ (openpi), Lingbot-VLA** (v1 and v2 eval configs exist).
- Algorithms: PPO, GRPO and DAgger.
- Tasks: 46 supported tasks, with ready configs for 10. Unsupported: `place_fan`, `open_laptop`, `place_object_scale`, `put_object_cabinet`.
- "Dense reward functions are still being expanded across tasks."
- Resources: 1–2 nodes with 8–16 GPUs.
- Example configs:
  - `robotwin_place_empty_cup_{grpo,ppo}_openvlaoft.yaml`
  - `robotwin_adjust_bottle_ppo_openpi[_pi05].yaml`
  - `robotwin_adjust_bottle_dagger_openpi.yaml`
  - `robotwin_click_bell_grpo_lingbotvla.yaml`
- Launch: `bash examples/embodiment/run_embodiment.sh <cfg>`.
- SFT checkpoints: `RLinf/RLinf-Pi0-RoboTwin-SFT-adjust_bottle`, `RLinf/RLinf-Pi05-RoboTwin-SFT-adjust_bottle`, `RLinf/RLinf-OpenVLAOFT-RoboTwin-SFT-place_empty_cup`.
- OpenVLA-OFT results use `demo_randomized`; OpenPI results use `demo_clean`.
- "BWM World Model + pi0.5 + PPO training on RoboTwin" (`bwm_robotwin_adjust_bottle_ppo_openpi_pi05.yaml`). Here the world model plays the role of the environment and the policy is a separate π0.5.

### WAMs in RLinf
- **FastWAM is integrated, but only for SFT and evaluation, not RL:**
  - Code: `rlinf/models/embodiment/fastwam/fastwam_policy.py`
  - Docs: `docs/.../sft_fastwam.rst`, "RLinf supports FSDP supervised fine-tuning of FastWAM on the four LIBERO LeRobot datasets and evaluation on the corresponding suites".
  - Eval configs: `evaluations/libero/libero_*_fastwam_eval.yaml`.
  - `FastWAMPolicy.default_forward` raises `NotImplementedError("... unused; rollout uses predict_action_batch and SFT uses sft_forward.")`. There is no logprob or value path, so **PPO/GRPO on FastWAM is NOT supported** at this commit.
  - There is no RoboTwin FastWAM config.
  - It has a `visualize_future_video` option (default False) that saves predicted future clips.
- DreamZero (5B/14B) and Cosmos3 are also SFT plus eval (LIBERO or real-world, with SGLang eval guides). I found no RL configs for them in the file listing.
- **LingBot-VA (WAM) is NOT FOUND in RLinf**; only Lingbot-VLA is present.
- The docs pages `vla_wam_index` and `world_model_index` list no RL-trained WAM.

### Plugging in a new policy
Source: https://rlinf.readthedocs.io/en/latest/rst_source/extending/new_model_fsdp.html
1. Subclass `rlinf.models.embodiment.base_policy.BasePolicy` and implement:
   - `predict_action_batch(env_obs, mode, compute_values, **kwargs) -> (actions, result)`, where `result` has `prev_logprobs`, `prev_values` and `forward_inputs`
   - `default_forward(forward_inputs, **kwargs)`, which returns `logprobs`, `values` and `entropy` (recomputed for PPO/GRPO)
2. Register it with `register_model("your_model_type", build_fn, category="embodied")` (registry `_MODEL_REGISTRY` in `rlinf/models/__init__.py`). For Ray workers, set `RLINF_EXT_MODULE` to a module whose `register()` performs the registration; "Driver-side registration alone does not reach workers".
3. Config keys under `actor.model`: `model_type`, `action_token_len`, `action_chunks_len`, `unnorm_key`, `precision`, `hidden_size`, `image_size`, `is_lora`, etc., plus optional `fsdp_config.wrap_policy`.

The integration gap for RL on a WAM is a tractable per-chunk action log-likelihood: flow-matching action heads need, for example, a Flow-GRPO/SDE-style logprob as RLinf does for openpi. FastWAM's existing `predict_action_batch` can be reused for rollouts.
