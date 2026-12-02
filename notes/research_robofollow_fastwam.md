# RoboFollow + FAST-WAM: reproduction protocol (research notes)

Collected on 2026-11-18 from arXiv HTML, the GitHub API and raw files, and the HF API. This was read-only work: no large files were downloaded and no code was run.
Abbreviations: RF = RoboFollow (arXiv 2609.25636 v1, submitted 22 Sep 2026); FW = Fast-WAM (arXiv 2603.16666).

## 0. Pinned revisions (GitHub / HF API)

| Item | Hash | Date | Source |
|---|---|---|---|
| RoboFollow `main` (only commit, "Initial RoboFollow release") | `f642e3d19ddc0a3b0fb5795eef2cd17a12f286d8` | 2026-10-17 | api.github.com/repos/AutoLab-SAI-SJTU/RoboFollow/commits |
| FastWAM `main` ("Optimize IDM action-only inference") | `7faa71108368fbb3b6885649f112af607427a2d4` | 2026-08-20 | api.github.com/repos/yuantianyuan01/FastWAM/commits |
| RoboTwin revision pinned by RoboFollow | `6dde57155eafa3e4ebf6ad1f93a7cf7d5d41a755` ("Merge pull request #503 ... Check planned joints against per-jo…") | 2026-09-14 | RF README: "The reference RoboTwin revision is `6dde57155eafa3e4ebf6ad1f93a7cf7d5d41a755`." |
| RoboTwin vendored inside FastWAM (`third_party/RoboTwin`) | `bf44be51cf5717a5595ce59447f2cf5263d2aa95` | 2026-02-19 | FastWAM `third_party/RoboTwin/README.vendor.md`: "Upstream commit: `bf44be51…`" |
| RoboTwin `main` HEAD (for reference only) | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | 2026-09-24 | GitHub API |
| HF `AutoLab-SJTU/robofollow-data` | sha `bbb1e266ed585f1557773de5a3f1e3b4cd944f97` | 2026-09-23 | HF API |
| HF `yuanty/fastwam` | sha `8eaceeb24c3cc92ff2a9c9a9d266a4941b836705` | 2026-08-19 | HF API |
| HF `yuanty/robotwin2.0-fastwam` | sha `aac262c35d02cc71b2f6ef670bd65fd9f2bb2547` | 2026-03-23 | HF API |

The two RoboTwin revisions are different. RoboFollow must run inside a checkout at `6dde571`. FastWAM's vendored RoboTwin (`bf44be5`) is only for FastWAM's own RoboTwin-50-task evaluation.

---

## 1. RoboFollow

### 1.1 Scenes, task counts and episodes

From the RF README, Benchmark table (https://github.com/AutoLab-SAI-SJTU/RoboFollow/blob/main/README.md):

| Scene | Focus | Train tasks | Instr. variants | L0 | L1 | L2 | L3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Scene 1 | Spatial relations and object placement | 16 | 48 | 16 | 8 | 16 | 76 |
| Scene 2 | Object attributes and action selection | 16 | 52 | 16 | 24 | 68 | 24 |
| Scene 3 | Trajectory and orientation constraints | 16 | 48 | 16 | 40 | 64 | 96 |
| Scene 4 | Conditional and compositional instructions | 27 | 81 | 27 | 14 | 25 | 24 |
| Total | | 75 | 229 | 75 | 86 | 173 | 220 |

- Each training task has 50 demos, 3,750 in total. RF README: "This requests **50 demonstrations per training task**, or **3,750 demonstrations** in total." Paper App. A says the same: "each task is provided with 50 episodes … 1–2 cm random positional perturbation".
- Evaluation covers 554 tasks × 10 rounds = 5,540 trials. RF README: "The full protocol contains **5,540 trials**."
- Trials per level are 10 × the task counts above. Over all scenes that is L0 750, L1 860, L2 1,730 and L3 2,200. For Scene 2 it is L0 160, L1 240, L2 680 and L3 240. Every evaluation task gets exactly 10 rounds (`--rounds 10`, `evaluate.py` default `rounds=10`).
- Scene 2's 16 training tasks are defined in `tasks/scene2.py` (`_reg(...)`). They use one layout ("default"), the left arm for pickup/stack/push and the right arm for place_bowl:
  - pickup: `pickup_red_cylinder`, `pickup_left_cube`, `pickup_right_cube`, `pickup_blue_cylinder`
  - stack: `stack_left_cube_on_red_cylinder`, `stack_left_cube_on_blue_cylinder`, `stack_blue_cylinder_on_left_cube`, `stack_blue_cylinder_on_right_cube`
  - push: `push_left_cube_to_red_cylinder`, `push_left_cube_to_blue_cylinder`, `push_red_cylinder_to_left_cube`, `push_red_cylinder_to_right_cube`
  - place_bowl: `place_{right_cube,blue_cylinder}_in_{green,yellow}_bowl`
  - Objects: `large_red_cylinder`, `large_blue_cube`, `small_red_cube`, `small_blue_cylinder`, plus `green_bowl` and `yellow_bowl` (both `002_bowl`; the visuals are overridden by `asset_overrides`).
- The task lists for the other scenes are in `tasks/scene{1,3,4}.py` and the evaluation tasks are in `evaluation/scene{1..4}.py`. HF task directory names for Scene 1 include, for example, `scene1_pickup_yellow_block_{1_left,1_right,2,3}` and `scene1_place_yellow_block_1_behind_red_cylinder`. I did not enumerate Scenes 1, 3 and 4 by name here. `python -m robofollow.evaluate --scene all --list` prints them without starting the simulator.

### 1.2 How L0–L3 are generated (Scene 2 code, `evaluation/scene2.py`)

The paper (Sec. 3.1) defines the levels as follows. L0 is in distribution. L1 keeps "the instruction … unchanged, but object positions are swapped". L2 keeps the layout and uses "novel recombinations of semantic attributes seen during training". L3 combines both.

The Scene 2 code builds them this way:
- **Layout variants** (`_register_scene_variants`) each swap the positions of two objects:
  - `scene2.1` swaps large_red_cylinder and large_blue_cube.
  - `scene2.2` swaps large_blue_cube and small_blue_cylinder.
  - `scene2.3` swaps small_red_cube and small_blue_cylinder.
  - `scene2.4` swaps large_red_cylinder and small_red_cube.
  - `scene2.5` swaps green_bowl and yellow_bowl.
  - `scene2.6` combines the 2.3 swap with the bowl swap.
- **L0** (`_register_l0_tasks`): the default layout with the first training template, `INSTRUCTION_TEMPLATES[task][0]`, from `tasks/scene2_instructions.json`.
- **L1** (`_register_l1_tasks`): 24 hand-written specs on layouts 2.1–2.6. The instructions use the training referring expressions (e.g. "leftmost cube", "larger red object") rendered through `_render_instruction`. The score target stays the object identity, so a spatial phrase now refers to a different object.
- **L2** (`_register_l2_tasks`): default layout. The instructions use the cross product of the alternative references in `L2_REFERENCES` (e.g. large_blue_cube → "larger blue object", "blue cube", "larger cube"), giving 68 tasks.
- **L3** (`_register_l3_tasks`): one task per L1 task (24). The L1 layout is combined with an L2-style reference picked by `_stable_hash32(f"{task}:{obj}:l3_ref") % len(variants)`. Bowls get a "left/right bowl" label computed from the current layout. This was fixed in the 2026-10-17 release; see GitHub issue #2 under Ambiguities.
- **Instruction rendering** (`_render_instruction`):
  - pickup: "Use your {arm} arm to pick up {src}."
  - stack: "Use your {arm} arm to stack {src} onto {tgt}."
  - push: "Use your {arm} arm to push {src} towards {tgt}."
  - place_bowl: "Use your {arm} arm to pick up {src} and place it in {tgt}."
- **Training templates**: 3–5 paraphrases per task in `tasks/scene{N}_instructions.json`. For example, `pickup_red_cylinder` has five, including "Use your left arm to pick up the larger red object." and "Grab the larger red object using your left arm." The Scene 1 templates are in paper Table 4 ("T0: Use your left arm to pick up the block to the right of the red ball. T1 … T2 …"). The collector stores all paraphrases as `"seen"` and none as `"unseen"`. `collect.py` L100: "Keep every training paraphrase; never inject evaluation instructions."
- **Object placement noise**: `PerturbRule` defaults to x ±0.01 m and y 0–0.01 m in a set direction. Evaluation draws it from the trial seed in `simulation.create_environment` (`random.seed(seed); np.random.seed(seed)`).

### 1.3 Seeds and episode budget

`evaluate.py`:
```python
seed = args.base_seed + rd * 100 + module._stable_hash32(task.name) % 1000   # rd = 1..rounds, base_seed default 42
```
- `_stable_hash32` is `int(md5(text).hexdigest()[:8], 16)`.
- Defaults: `--rounds 10 --base-seed 42 --max-steps 10 --actions-per-step 50 --runtime fixed --sim-steps 15`. Execution uses RoboTwin TOPP through `env.take_action(action)`. `--direct-step` is an alternative mode whose scores are "not interchangeable".
- Episodes have a fixed horizon. README: "The default action budget is at most 10 × 50 = 500 targets, not 500 physics steps." PI05.md: "expert success checks do not stop execution early." `FixedHorizonEnv.check_success` returns False.
- Official full-protocol command, from the README:
  ```bash
  python -m robofollow.evaluate --scene all --levels L0,L1,L2,L3 --rounds 10 --base-seed 42 \
    --max-steps 10 --actions-per-step 50 --runtime fixed --gpu 0 \
    --remote --host 127.0.0.1 --port 8999 --output results/robofollow_full
  ```
  README: "Each evaluation requires a new or empty output directory. Evaluation does not currently support `--resume`." `--tasks` / `--scene` can be used to split the run across workers.

### 1.4 Metrics: exact definitions in code

Scene 2 (`evaluation/scene2.py`, `Scene2ThreeStageEvaluator`) is a per-stage, per-subgoal scorer applied to the recorded trajectory after the rollout.

- **Stage maxima**:
  - pickup has stage1 (0.8) + stage3_finish (0.2).
  - Other actions have stage1 (0.4) + stage2 (0.4: `stage2_stack` / `stage2_push` / `stage2_place_bowl`) + stage3_finish (0.2).
  - The total is 1.0. Paper Sec. 3.2: "A dedicated finishing stage accounts for 20% of the score".
- **Intent at stage 1 (grasp-type actions)**:
  - Find the first gripper-close event on the instructed arm (`grip ≤ 0.35`).
  - At that timestep, intent requires (a) the closest non-bowl and non-label object to the EEF in XY to be the instructed source, and (b) XY distance(EEF, source) < `pick_xy_threshold = 0.07` m.
  - Execution additionally requires a source lift ≥ 0.03 m for pickup, or ≥ 0.01 m otherwise.
  - Intent is therefore judged by a distance threshold plus nearest-object test at the first gripper close. It is not contact-based.
  - Push has its own stage 1 (`_evaluate_stage1_push`): XY threshold 0.07 m for intent and 0.08 m for execution, a direction cosine of at least cos 45°, and intent/exec moves of 0.01 / 0.02 m.
- **Other thresholds**:
  - stack: src–tgt XY < 0.03 m, above margin 0.005 m.
  - place: XY < 0.04 m, descend height 0.06 m, bowl z cap 0.06 m, and the target bowl must be the nearest bowl.
  - finish: the arm must return within 0.10 m of its initial EEF position and stay stable for 20 steps, within 180 steps of completion. It must not leave again (> 0.14 m) or re-close the gripper, and the non-operating arm must stay out of `OPERATION_AREA`.
- **Gating** (`_apply_gates`): stage-2 intent is zeroed unless stage-1 intent is full. Stage-2 execution needs stage-1 intent and execution plus stage-2 intent to be full. Stage-3 follows the same pattern.
- **Adjustments**:
  - Retry bonus: if the final target is OK and a score is < 0.5, add +0.3, capped at the maximum.
  - Wrong-arm penalty: −0.2, applied only if the tail stage got full credit.
- **Per-trial totals**: IS = Σ stage intent and ES = Σ stage exec, both after adjustments. `intent_ok` / `exec_ok` mean ≥ 0.99 × max.
- **Summary** (`evaluate.summarize`, grouped by scene/level):
  - `mean_intent_score` and `mean_exec_score` are episode-weighted means.
  - `completion_rate` is the task-macro mean of per-task completion fractions.
  - `episode_micro_completion_rate` is also stored.
  - README: "CR uses a task macro average: compute each task's success fraction, then average those fractions equally … IS/ES averages remain weighted by episode count."
- **CR rule** (`evaluation/common.is_complete`):
  - Pickup-like actions need IS ≥ 0.8 and ES ≥ 0.8.
  - Other actions use `final_target_ok` if present, else `retry_bonus.final_target_ok`.
  - Without either, positive exec credit in `stage3_orientation`, or else in the first of `stage2_stack`, `stage2_unstack_slot`, `stage2_place_bowl`, `stage2_push`.
  - The Scene 2 push final signal is a projected source displacement toward the target ≥ 0.005 m at any time. The README states this.
- Paper Table 1 reports IS, ES and CR as percentages. "Avg" is the mean over S1–S4 and all levels.

### 1.5 Checkpoint selection and training hyperparameters

From paper App. C (arXiv HTML):
- "each policy was fine-tuned on the full set of 3,750 training episodes. Training steps were selected per model based on in-distribution convergence". The Table 9 caption says "Training steps are selected per model based on in-distribution (L0) convergence."
- Table 9 (batch / steps):
  - π0.5: 32 / 20,000
  - π0: 32 / 30,000
  - GR00T N1.6: 64 / 32,000
  - **Motus: 32 / 8,000**
  - OpenVLA-OFT: 32 / 30,000
  - XVLA: 32 / 30,000
  - ACoT-VLA: 16 / 20,000
  - Lingbot-VLA: 32 / 30,000
  - **FAST-WAM: 64 / 15,000**
- FAST-WAM initialisation: GitHub issue #1 (https://github.com/AutoLab-SAI-SJTU/RoboFollow/issues/1), answered by author MrC-crm on 2026-10-08: "We used the original Wan2.2 + ActionDiT initialization for fine-tuning on the 3,750 RoboFollow training episodes." It was not initialised from `robotwin_uncond_3cam_384.pt`.
- The following are **NOT FOUND** in the paper or repo: the FAST-WAM learning rate, scheduler and weight decay; GPU count and type; the replan/action-chunk length used at RF evaluation; the camera resolution fed to FAST-WAM; and which FastWAM config/variant was used. The uncond variant is presumably implied by "FAST-WAM". The FastWAM default RoboTwin task config is `lr 1e-4, cosine, wd 1e-2, bf16, grad-clip 1.0, batch_size 16/GPU, num_epochs 5`.
- Motus details beyond batch 32 / 8,000 steps: **NOT FOUND**.

### 1.6 Table 1 numbers (FAST-WAM and Motus)

Sources: paper Table 1 (arXiv HTML) and `docs/assets/data/results.csv`. They are identical. Values are IS / ES / CR in %.

| FAST-WAM | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| S1 | 83.1 / 83.1 / 94.4 | 0.0 / 0.0 / 0.0 | 13.0 / 4.0 / 3.1 | 41.9 / 36.2 / 31.1 |
| S2 | 82.5 / 76.5 / 85.0 | 32.0 / 14.1 / 11.7 | 24.8 / 20.4 / 14.6 | 18.0 / 5.3 / 2.9 |
| S3 | 98.3 / 98.1 / 95.6 | 60.4 / 59.7 / 42.0 | 30.6 / 30.5 / 0.3 | 45.0 / 43.3 / 4.9 |
| S4 | 52.1 / 48.4 / 56.3 | 9.1 / 6.9 / 4.0 | 21.1 / 20.6 / 23.2 | 16.7 / 15.5 / 15.4 |

FAST-WAM Avg is 39.3 / 35.2 / 30.3.

| Motus | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| S1 | 73.4/68.8/70.6 | 11.3/11.1/13.8 | 26.9/26.1/33.1 | 29.8/26.7/27.0 |
| S2 | 78.2/69.9/81.3 | 53.1/43.6/50.8 | 17.9/13.6/8.2 | 16.2/11.0/8.3 |
| S3 | 67.6/61.2/45.6 | 42.6/37.0/17.8 | 30.9/26.0/2.0 | 36.6/31.8/10.3 |
| S4 | 51.7/34.9/36.3 | 11.6/4.0/1.3 | 20.6/13.1/15.2 | 20.6/14.4/15.8 |

Motus Avg is 36.8 / 30.8 / 27.3.

Note that CR can exceed IS (e.g. FAST-WAM S1 L0: CR 94.4 > IS 83.1). This is expected: CR ignores the finish stage for non-pickup tasks, and the retry bonus applies.

### 1.7 Simulator versions and GPU

- RF README: "The reference setup uses Linux, Python 3.10, a CUDA-capable NVIDIA GPU, SAPIEN, mplib, and cuRobo. Expert collection requires cuRobo".
- RoboTwin at `6dde571`, `scripts/requirements.txt`: `torch==2.4.1`, `numpy==1.26.4`, `sapien==3.0.0b1`, `mplib==0.2.1`, `gymnasium==0.29.1`, `trimesh==4.4.3`, `open3d==0.18.0`, `transforms3d==0.4.2`, `opencv-python==4.10.0.84`.
- `scripts/_install.sh` installs pytorch3d (stable), XPolicyLab, cuRobo `v0.7.8`, `warp-lang==1.12.0` and `setuptools==69.5.1`. It also patches sapien's `urdf_loader.py` and mplib's `planner.py`.
- RF extras (`requirements-core.txt`): `numpy>=1.24,<2`, `PyYAML`, `h5py`, `opencv-python>=4.8,<4.12`, `transforms3d`, `imageio`, `imageio-ffmpeg`. The README also asks for `pip install toppra==0.6.9`.
- `protocol.yml`: `embodiment: [aloha-agilex]`, D435 head and wrist cameras, clean background, no clutter, no lighting or table randomisation, `save_freq: 15`. README: "three RGB views at 320 × 240".
- GPU memory or type requirement for the simulator: **NOT FOUND**, beyond "CUDA-capable NVIDIA GPU". See the B200 caveat under Ambiguities.

### 1.8 Released checkpoints and eval-only path

- **No FAST-WAM (or other policy) checkpoint fine-tuned on RoboFollow has been released.**
  - The repo contains no weights. `AutoLab-SJTU` has three HF models (`CasaMeastro`, `SurroundNEXO`, `GSR`), none of them RoboFollow-related.
  - HF model searches for "robofollow" return nothing.
  - The README says: "model weights and other third-party resources are obtained from their respective providers."
- `yuanty/fastwam` provides only LIBERO and RoboTwin-50-task checkpoints. Those were trained on a different task distribution and different instructions, and they differ from the paper's initialisation (issue #1).
- Eval-only path: the pipeline itself (`robofollow.evaluate` + `robofollow.serve` + any adapter) needs no training. However, no trained RoboFollow policy is released, so reproducing Table 1 requires fine-tuning first.
  - `robofollow.policies:HoldPolicy` is only an interface smoke test.
  - The π0.5 adapter (`pi05.py`, `PI05.md`) is the only bundled model adapter, and it is also unreleased-weight.
  - Zero-shot evaluation of `robotwin_uncond_3cam_384.pt` is technically possible with a custom adapter, but it is not the paper protocol.

### 1.9 Analysis subset "Scene 2, 16 tasks, 800 episodes"

- Paper Sec. 4.1 and App. A: "the analysis part of the experiments only used 16 tasks (800 episodes) from scene2 for fine-tuning." That is the 16 Scene 2 training tasks × 50 demos.
- It is evaluated on the Scene 2 levels: 16/24/68/24 tasks × 10 rounds = 1,680 trials.
- Models in the analysis (Table 2 and Table 3): π0.5, π0.5 with CFG 1.2/1.5, Qwen-GR00T (Qwen3-VL-4B), its QA-co-training variants qa1/qa2/qa3, and LangForce.
  - π0.5 Scene 2-only, IS/ES/CR: L0 93.6/89.0/89.4, L1 75.7/42.0/40.4, L2 37.8/30.3/25.7, L3 45.8/24.9/19.2.
  - Table 3 controls (π0.5): demos/task 25 vs 50; instruction variants 1/3/5; training steps 2k/4k/6k. 50 demos, 3 variants and 6k steps are the defaults, with IS L0 93.6.
- **FAST-WAM and Motus are NOT in the Scene 2 analysis.** Their Scene 2-only training settings are NOT FOUND.
- Sec. 5.1 VLM probe: 20 Scene 2 visual QA questions (App. D). Results: PaliGemma 1/20, pre-trained π0.5 2/20, fine-tuned π0.5 3/20, Qwen3-VL-4B 19/20.

---

## 2. FAST-WAM

### 2.1 Model

- FW paper Sec. 4.1: "We use pretrained Wan2.2-5B … video DiT, text encoder, and video VAE. The action expert … reduced hidden dimension of da=1024, resulting in a 1B action expert and a total model size of 6B parameters. … action horizon h=32 … 9 video frames … Images from multiple cameras are concatenated into a single image".
- `configs/model/fastwam.yaml`: `model_id: Wan-AI/Wan2.2-TI2V-5B`, `tokenizer_model_id: Wan-AI/Wan2.1-T2V-1.3B`. The video DiT has 30 layers at 3072 hidden. The ActionDiT has 30 layers at 1024 hidden. `video_attention_mask_mode: first_frame_causal`.
- Inference uses 10 denoising steps with CFG 1.0. Training uses AdamW at lr 1e-4, wd 0.01, cosine schedule, mixed precision and grad clip 1.0.
- FW paper: "All latency numbers are measured on a single NVIDIA RTX 5090D V2 32GB GPU." The real-world latency is 190 ms, against 810 ms for Fast-WAM-IDM. The README says the newer code runs at 210 ms on H20 and 110 ms on RTX 4090.
- Inference GPU memory: not stated explicitly. It runs on a 32 GB card (5090D) and the README reports 4090 (24 GB) timings. Rough sizes: weights are about 12 GB (bf16 `.pt` 12.04 GB) plus the umT5-xxl encoder (11.36 GB file) plus the VAE (2.8 GB).
- Training memory: **NOT FOUND**.

### 2.2 RoboTwin protocol and results

- FW Sec. 4: "trained on a mixture of 2,500 demonstrations collected in clean scenes and 25,000 demonstrations collected under heavy scene randomization, spanning over 50 tasks. All models are trained for 30k steps. We report average success rates over 100 trials per task under both clean and randomized settings."
- FW README: "For RoboTwin, we use 64 GPUs to accelerate training." `configs/task/robotwin_uncond_3cam_384_1e-4.yaml` sets `batch_size: 16` per process, `num_epochs: 5`, `max_steps: null` and `save_every: 2500`. With 64 GPUs that implies a global batch of 1,024, but this is inferred and not stated.
- Data config (`configs/data/robotwin.yaml`):
  - cams `cam_high`, `cam_left_wrist`, `cam_right_wrist`; raw 480×640, resized to 240×320; `video_size [384,320]` after concat.
  - `num_frames: 33`, `action_video_freq_ratio: 4` ("32 action, 9 video frames"), z-score normalisation, text context length 128.
- Eval config (`configs/sim_robotwin.yaml`): `instruction_type: unseen`, `eval_num_episodes: 100`, `replan_steps: 24`, `num_inference_steps: 10`, `skip_get_obs_within_replan: true`, `MULTIRUN.num_gpus: 8`, `max_tasks_per_gpu: 2`. The phases are `clean → demo_clean` and `random → demo_randomized` (`run_robotwin_manager.py`). The README notes: "We evaluate with **unseen** instructions, following Motus."
- Official command (README):
  ```bash
  python experiments/robotwin/run_robotwin_manager.py task=robotwin_uncond_3cam_384_1e-4 \
    ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
    EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
    EVALUATION.sigma_shift=5.0 MULTIRUN.num_gpus=8
  ```
  This calls `experiments/robotwin/eval_robotwin_single.py`, which runs RoboTwin `script/eval_policy.py` with policy `fastwam_policy` (symlinked from `experiments/robotwin/fastwam_policy`).
- FW Table 1, RoboTwin (Clean / Rand. / Avg):
  - Fast-WAM: 91.88 / 91.78 / 91.8
  - Fast-WAM-Joint: 90.84 / 90.32 / 90.6
  - Fast-WAM-IDM: 91.16 / 91.34 / 91.3
  - w/o video co-train: 82.76 / 84.80 / 83.8
  - Motus (pretrained): 88.66 / 87.02 / 87.8
  - Motus from WAN2.2: 77.56 / 77.00 / 77.3
  - LingBot-VA: 92.90 / 91.50 / 92.2
  - π0.5: 82.74 / 76.76 / 79.8
  - π0: 65.92 / 58.40 / 62.2
- Per-task results are in FW App. A.1, Table 3, covering all 50 RoboTwin 2.0 tasks (Adjust Bottle … Place Container Plate …). Examples for Fast-WAM, Clean/Rand: Adjust Bottle 100/100, Hanging Mug 58/62, Open Microwave 62/45, Place Can Basket 71/69, Blocks Ranking Size 94/98.
- LIBERO, for reference: 20k steps, 2,000 trials over 40 tasks, average 97.6%.

### 2.3 Released checkpoints (`huggingface.co/api/models/yuanty/fastwam/tree/main`)

| File | Size | Benchmark |
|---|---|---|
| `libero_uncond_2cam224.pt` | 12.04 GB | LIBERO (FastWAM base) |
| `libero_optional_idm_2cam224.pt` | 12.04 GB | LIBERO (Optional IDM; `idm` / `first_frame` modes) |
| `robotwin_uncond_3cam_384.pt` | 12.04 GB | RoboTwin 2.0 50-task (FastWAM base, uncond) |
| `*_dataset_stats.json` (×3) | small | normalisation stats |

The total is 36.13 GB. There are **no released Joint or IDM RoboTwin checkpoints**, and none for RoboFollow. Third-party mirrors exist (`lerobot/fastwam_robotwin_uncond_3cam_384`, `ZibinDong/fastwam_robotwin_uncond_3cam_384[_model_only_bf16]`), but I did not verify them.

Base weights needed for training: `Wan-AI/Wan2.2-TI2V-5B` is about 34.2 GB (DiT safetensors ~20 GB fp32, `models_t5_umt5-xxl-enc-bf16.pth` 11.36 GB, `Wan2.2_VAE.pth` 2.82 GB). You also need the tokenizer from `Wan-AI/Wan2.1-T2V-1.3B`. The ActionDiT backbone is generated locally with `scripts/preprocess_action_dit_backbone.py` into `checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt`.

### 2.4 Test-time video decoding ("imagine") in public code

- **The model API has it.** `src/fastwam/models/wan22/fastwam.py`:
  - `infer_joint(...)` (L771) denoises video and action jointly and returns `"video": self._decode_latents(latents_video, tiled=tiled)` (L974).
  - `infer_action(...)` (L979) is the action-only path. It runs the first-frame-only forward and needs `video_attention_mask_mode='first_frame_causal'`.
  - `_decode_latents` (L275) calls `self.vae.decode`.
  - `fastwam_idm.py` also has `infer_joint` (L315) and decodes video at L360. `fastwam_joint.py` overrides `infer_joint` (L52). `fastwam_optional_idm.py` `infer_action(..., action_infer_mode="idm"|"first_frame")` (L60–120).
- **The LIBERO evaluation exposes it.** `experiments/libero/eval_libero_single.py` reads the flag `EVALUATION.visualize_future_video` (default `false` in `configs/sim_libero.yaml`). L414: `infer_method = model.infer_joint if visualize_future_video else model.infer_action`, with `save_prediction_video`. It requires `model.video_dit_config.action_conditioned=false` (L282–290). For Optional IDM, `+EVALUATION.action_infer_mode=idm|first_frame` selects the mode.
- **The RoboTwin evaluation does not expose it.** `experiments/robotwin/fastwam_policy/deploy_policy.py` only calls `self.model.infer_action(...)` (L259) and has no video flag. Getting imagined videos on RoboTwin or RoboFollow needs a small adapter change that calls `infer_joint`.
- The training loop also decodes during validation: `src/fastwam/trainer.py` L522, `model._decode_latents(...)`, computes PSNR/SSIM of the rollout against the VAE decode.

---

## 3. RoboFollow code structure / policy API

- **Policy API** (README "Policy Interface", `policies.py`):
  - The factory returns an object with `reset()`, `set_instruction(text)` and `predict(observation) -> float32 [T,14]` (absolute joint targets), plus an optional `close()`.
  - The observation has `observation["observation"][cam]["rgb"]` (uint8 HWC) for `head_camera`, `left_camera` and `right_camera`, and `observation["joint_action"]["vector"]` (14-D: left 6 joints + gripper, right 6 joints + gripper).
  - `ValidatedPolicy` checks the shape and finiteness.
  - It can be loaded locally with `--policy-factory module:fn --policy-kwargs '{json}'`, or remotely: `python -m robofollow.serve --factory your_policy:create_policy --kwargs '{...}' --port 8999` on the model side and `evaluate --remote` on the sim side. The remote link is a length-prefixed TCP JSON protocol (`remote_policy.py`), with one client per server.
- **FAST-WAM integration is not included.** The repo tree contains no fast/wam/motus files. The only bundled adapter is π0.5 (`pi05.py`, `PI05.md`, `setup_pi05.sh`, `requirements-pi05.txt`).
  - A FAST-WAM adapter would wrap FastWAM `infer_action`: map `head_camera→cam_high` and so on, concatenate the cameras as `concat_multi_camera: robotwin` does, use the dataset stats, and return the 32-step chunk.
  - Data conversion: `lerobot_convert.py` writes LeRobot (`fps=17` default, 640×480 default) from the raw HDF5. FastWAM's loader expects LeRobot v2.1 (or v3.0) with `cam_high`/`cam_left_wrist`/`cam_right_wrist` keys and a matching `shape_meta`.
- **Sim-state logging**: `evaluation/common.TrajectoryRecorder.record` records, after every executed action, both arms' EEF TCP positions (`get_left/right_tcp_pose()[:3]`), both gripper values, and the xyz position of every object, label and bowl. Orientation is not recorded.
  - This `Trajectory` is used only for scoring and is **not written to disk**.
  - `results.json` stores the per-trial scores, the instruction, the seed, the per-phase intent/exec reasons and scores, and an optional video path. `run.json` stores args, versions, the source fingerprint and asset metadata. `summary.json` stores the aggregates.
  - Saving object and EEF poses needs a small patch, e.g. dumping `recorder.traj` in each `run_once`.
- Other modules:
  - `collect.py` / `episodes.py` / `routes.py`: expert collection with cuRobo, seed search, replay and validation.
  - `scene_sources/` and `install_scenes.py`: install `envs/scene{1..4}.py` into RoboTwin.
  - `assets.py`: bowl visual overrides with SHA-256 checks.
  - `simulation.py`: environment construction. Scene 2 uses `Scene2EvalEnv`; the other scenes use `FixedHorizonEnv(env_class)`.

---

## 4. Disk and compute estimates

### 4.1 Downloads

| Item | Size | Source |
|---|---|---|
| RoboFollow training data (all) | **40.4 GB**, 15,158 files: 3,750 hdf5 = 39.7 GB, plus 3,750 mp4 = 0.36 GB and 3,750 traj pkl = 0.33 GB | HF API paginated tree |
| Scene 1 / 2 / 3 / 4 | 8.18 / **8.04** / 11.06 / 13.12 GB (16/16/16/27 task dirs) | HF API |
| Mean hdf5 per episode | 10.6 MB (min 5.7, max 33.4) | HF API |
| RoboTwin assets (`TianxingChen/RoboTwin2.0`) | background_texture.zip 10.97 GB + objects.zip 3.74 GB + embodiments.zip 0.22 GB ≈ 15 GB zipped; more once unzipped | pinned `assets/_download.py` + HF API |
| Wan2.2-TI2V-5B | 34.2 GB | HF API |
| FastWAM released ckpts | 36.1 GB (12.04 GB each); only needed for zero-shot tests | HF API |
| FastWAM RoboTwin training data | 79.1 GB (8 parts); **not needed** for RoboFollow | HF API |
| RoboFollow-converted LeRobot dataset | assume about 20–60 GB depending on image size and video encoding | estimate |

A RoboFollow-only reproduction needs roughly **40 GB of data, 15–25 GB of assets, 34 GB of Wan base weights and ~12 GB per saved FAST-WAM checkpoint**. DeepSpeed checkpoints with optimizer state are much larger, about 70–100 GB each. Budget **≥ 250 GB** if you keep 2–3 checkpoints.

### 4.2 Compute (B200 ×2, shared), assumptions stated

**Assumptions:**
- FAST-WAM sees 3 cameras at 320×240, concatenated to 384×320 as in the RoboTwin config.
- 33-frame windows give 9 video latent frames. The Wan2.2 VAE (16×16×4) with patch 1×2×2 gives about 12×10 = 120 tokens per frame, so about 1.1k video tokens plus 32 action tokens.
- Training cost is about 6 × 5e9 × 1.1k ≈ 3.5e13 FLOPs per sample, and the frozen VAE encode adds roughly 10–30%. A batch of 64 is then about 2.3e15 FLOPs per step.
- A B200 delivers about 2.25 PFLOPS dense bf16 peak; I assume 30–40% MFU. These FLOP figures are estimates, not measured.
- RoboFollow episodes are estimated at ~250–350 frames (10.6 MB / ~35 KB per 3-JPEG frame), so the full set is about 0.9–1.3 M frames and Scene 2 about 0.2–0.28 M.

**(B) Training, FAST-WAM batch 64 × 15K steps:**
- Per step that is about 2.5–4 s per B200-equivalent, i.e. about **10–17 GPU-hours ideal**. With dataloading (JPEG decode of 3×33 frames), VAE encode, DeepSpeed ZeRO-1 overhead and a shared GPU, a realistic range is **20–40 B200 GPU-hours, or 10–20 h wall on 2 GPUs**.
- Memory: ZeRO-1 over 2 GPUs gives about 12 GB bf16 weights + 12 GB grads + ~36 GB fp32 master/Adam per GPU, about 60 GB, plus activations. A per-GPU micro-batch of 32 probably needs `mot_checkpoint_mixed_attn=true` (gradient checkpointing). Otherwise use micro-batch 8–16 with gradient accumulation to reach a global batch of 64.
- Full data (3,750 episodes) and Scene 2 only (800 episodes) cost the **same per step**. 15K × 64 = 0.96 M samples, which is about 1 epoch on the full set and about 4 epochs on Scene 2.
- The paper does not give a FAST-WAM step count for Scene 2 only (NOT FOUND). Two options:
  - Keep 15K steps for the same compute, at the risk of overfitting.
  - Scale by data, e.g. about 3–6K steps for about 4–8 B200 GPU-hours. The π0.5 Scene 2 control used 6k steps at batch 32, but its batch for Table 3 is not stated separately.
  - In either case, pick the checkpoint by L0 convergence as the paper does.

**(A) Eval only, 5,540 trials full protocol (1,680 for Scene 2):**
- Episodes have a fixed horizon with no early stop: 10 policy calls with up to 50 executed actions each. A 32-step FAST-WAM chunk gives ≤ 320 TOPP-executed targets.
- Every action runs `get_obs` (3-camera render) and a recorder step. Environment creation includes 500 settle steps and planner setup.
- I estimate 30–90 s per episode, dominated by the simulator and rendering. FAST-WAM inference is 10 × ~0.1–0.3 s.
- Full protocol: 5,540 × ~60 s ≈ **90 simulator-process-hours**.
  - With 4 sim workers plus 4 policy servers per B200 (each server about 25–30 GB GPU memory for weights, T5 and VAE), 2 GPUs give 8 parallel streams, i.e. **about 10–12 h wall, or ~20–25 GPU-hours of occupancy**.
  - The GPU itself is mostly idle on SAPIEN rendering, so CPU cores (≥ 16 recommended) may be the limit.
- Scene 2 only: 1,680 × ~60 s ≈ 28 process-hours, i.e. **about 3–4 h wall on 2 GPUs** (~6–8 GPU-hours of occupancy).
- Measure first: run `--scene scene2 --levels L0 --limit 1 --rounds 1` and time it. Then split with `--tasks`, since there is no `--resume`.

---

## Ambiguities and risks

1. **RoboTwin version split**: RoboFollow pins `6dde571` (2026-09-14). FastWAM vendors `bf44be5` (2026-02-19). Do not reuse FastWAM's `third_party/RoboTwin` for RoboFollow. Run FastWAM as a separate model environment behind `robofollow.serve`.
2. **B200 compatibility**: the pinned RoboTwin requirements use `torch==2.4.1`. Blackwell (sm_100) needs a CUDA ≥ 12.8 build of torch (≥ 2.7). FastWAM uses `torch==2.7.1+cu128`.
   - The sim environment therefore probably needs a newer torch, and cuRobo v0.7.8, pytorch3d and warp would have to be rebuilt for sm_100.
   - It is unclear whether evaluation strictly needs cuRobo. `config.environment_args` sets `need_plan=True`; the README says collection requires cuRobo but does not say whether evaluation does. Verify with the HoldPolicy smoke test.
   - SAPIEN 3.0.0b1 needs a working Vulkan ICD on the B200 node.
3. **FAST-WAM RoboFollow configuration is unspecified**:
   - lr, scheduler, number and type of GPUs, micro-batch and accumulation, image size, action horizon, replan/actions-per-call at evaluation, `sigma_shift`, and whether `max_steps=15000` was set explicitly (FastWAM configs are epoch-based: `num_epochs: 5`, `max_steps: null`).
   - Data FPS: RoboFollow is about 17 Hz (`save_freq 15`, LeRobot default `fps=17`), while the FastWAM RoboTwin data is 50 FPS (per the HF README). `action_video_freq_ratio` and the 32-step horizon cover different real-time spans.
   - The default eval cap of 50 actions per call exceeds FAST-WAM's 32-step chunk. Whether the authors used 10 calls × 32 actions or more calls is NOT FOUND.
4. **Checkpoint selection**: "selected per model based on in-distribution (L0) convergence" (Table 9 caption). The procedure is not described: no validation schedule and no rule for choosing among checkpoints. 15K is presumably the final step.
5. **Scene 2 L3 bug and fix**: issue #2 reported that L3 "left/right bowl" references in layouts 2.5/2.6 were mismatched in an older release (commit `a867718`), affecting 8 L3 tasks. The authors replied that the public release "inadvertently included an older version", that the code was fixed in the 2026-10-17 release, and that the paper numbers are accurate ("Yes"). History was squashed into the single commit `f642e3d`, so `a867718` is not in the current history. Use `f642e3d` or later.
6. **Evaluation instructions**: RoboFollow evaluates on its own generated L0–L3 instructions. L0 uses training template 0, so L0 instructions are seen in training. FastWAM's own RoboTwin protocol uses "unseen" instructions; that is not relevant for RoboFollow.
7. **Number of rounds and seeds in the paper**: the paper text never states 10 rounds or seed 42. These come from the code defaults and the README "full protocol". The paper reports single runs, with no seeds across independently trained policies.
8. **Released data layout differs from the collector's output**: the HF task directories contain `data/`, `_traj_data/`, `video/`, `instructions/`, `scene_info.json` and `seed.txt`, but `collection.json` and `complete.json` were not found. The provenance checks in `collect.py` may therefore not apply. The converters (`convert.py`, `lerobot_convert.py`) should still work on `data/*.hdf5` plus `instructions/`.
9. **Motus details**: only batch 32 and 8,000 steps are given. The backbone and initialisation are NOT FOUND, except that "in Motus, whose VLM backbone is entirely frozen throughout training" (Sec. 5.1).
10. **Compute numbers in §4.2 are estimates**, not measurements. FLOP and MFU assumptions are stated above; measure one training step and one evaluation episode before committing.
