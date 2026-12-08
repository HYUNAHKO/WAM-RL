# WAM-RL: When the Scene Overrides the Instruction

## 한국어로 시작하기

| 무엇을 보려면 | 바로 열기 |
|---|---|
| **실험별 결과 폴더** · 원저자 실험, attention 조건, 물리 롤아웃, 데이터·DPO | [실험별 결과 폴더 지도](results/EXPERIMENTS.md) |
| **전체 연구 결과** · 원저자 실험부터 attention, 실제 롤아웃, 영상 디퓨전, DPO까지 | [한국어 보고서](results/WAM_RL_STUDY_KO.md) · [한국어 PDF](results/WAM_RL_STUDY_KO.pdf) · [English report](results/WAM_RL_STUDY_EN.md) · [English PDF](results/WAM_RL_STUDY_EN.pdf) |
| 원본 FastWAM과 Optional-IDM에서 영상 디퓨전이 실제 물체 선택·배치를 바꾸는가? | [변경된 물체를 실제 집은 영상과 선호 학습 데이터](results/libero_gt/plate_stove_video_refinement/README.md) |
| **후속 실험** · 새로운 초기 상태 10개에서 접시를 스토브에 더 가까이 놓았는가? | [잡기·운반 단계별 attention과 독립 평가, 와인병 보조 실험](results/libero_gt/plate_stove_bilateral_eval/README.md) |
| 접시를 먼저 잡도록 attention을 강화하면 운반과 내려놓기까지 개선되는가? | [단계별 개발과 새로운 초기 상태의 평가](results/libero_gt/plate_on_stove_guidance_study/README.md) |
| **앞선 접시 실험** · 접시와 스토브 위치를 알려준 세 조건에서 로봇이 어디서 멈췄는지 | [실제 시뮬레이션 결과](results/libero_gt/plate_on_stove_idm_closed_loop/README.md) · [비교 조건 A/B/C](notes/plate_stove_idm_request_ko.md) |
| **이전 실험** · RWR 학습 뒤 목표 물체를 고른 113/120회와 들어 올린 횟수 | [학습 전후 결과](results/libero_gt/rwr/eval_r1_report.txt) · [첫 접촉 이후 분석](results/libero_gt/rwr/after_touch_report.txt) |
| **attention 영상** · 모델이 상상한 미래에서 접시 단어 확률이 변한 위치 | [5조건 영상 열기](results/libero_gt/attention_video/plate_on_stove_attention_delta_4fps.mp4) · [시각화 재현](scripts/libero_gt/attention_video/README.md) |
| **다른 실험 찾기** · N3, N4, X4, RWR 등의 이름과 원자료 | [한국어 실험별 결과 목록](results/README.md) · [실험 코드 해설](notes/attention_inference.md) |

### 저장소에서 어디를 열까?

| 경로 | 이 안에 있는 자료 |
|---|---|
| [results/](results/README.md) | 공개 보고서, 에피소드별 표, 검증을 마친 대표 영상. LIBERO 근거는 `libero_gt/`, 후속 학습은 `final/`, 초기 RoboTwin 평가는 `phase3/`, RoboFollow 연결 점검은 [robofollow_setup/](results/robofollow_setup/README.md) |
| `runs/` | **로컬 원자료**. `runs/libero_goal/plate_on_stove/`에서 `bilateral_eval_01/`은 새 상태와 단계별 attention, `guidance_study_01/`은 앞선 개입, `closed_loop_01/`은 앞선 세 조건의 실제 영상·행동·접촉·목표 판정이다. 생성 영상의 단어별 확률은 `runs/attention_video/plate_on_stove/`에 있다 |
| [scripts/libero_gt/](scripts/libero_gt) · [scripts/final/](scripts/final) · [configs/](configs) | 시뮬레이터, 모델 추론, 학습·평가 실행기와 설정 |
| [notes/](notes) · [slides/](slides/midterm_deck/speaker_script.md) · [초기 재현 보고서](REPORT.md) | 실험 설계, 기술 해설, 발표 자료, RoboFollow와 RoboTwin을 사용한 초기 단계 |
| `data/` · `checkpoints/` · `third_party/` · `envs/` | **로컬 실행 준비물**. 과제 설정·초기 상태, 모델 가중치, 외부 구현, Python 환경 순이다. 받는 곳과 버전은 아래 Setup에서 확인할 수 있다 |


Exploration-guided RL for a World Action Model (course project, AI 611 Deep Reinforcement Learning, Fall 2026).

**Question.** Fast-WAM generates a short future video and then acts on it. If only the object named in the
instruction changes while the scene stays the same, does the model follow the new instruction, or does it repeat the
task it learned in that scene?

**Short answer.** It repeats the memorised task in 61% of episodes. The failure is in the generated future, which
the actions then follow. Resampling never produces a correct future, so on-policy RL has no reward signal. We open
exploration by intervening on the text attention of the video model, and train with reward-weighted regression (RWR)
on the rewarded rollouts. The trained model then goes to the instructed object without any intervention
(40% → 94% of held-out episodes). Task success does not improve yet.

This repository holds the code, the configuration, the text reports of every experiment, and the slide sources.
It does **not** hold checkpoints, datasets, rollouts, or third-party code.

## Main results

All numbers use the official Fast-WAM Optional-IDM LIBERO checkpoint, LIBERO-Pro task-change conditions
(6 from LIBERO-Goal, 10 from LIBERO-Object), and the changed instruction as the prompt.
"Grounding" = the first object the robot displaces by more than 2 cm is the instructed one (simulator state).

| Finding | Number | Report |
|---|---|---|
| Changed-goal success of the original model | 7.5% (160 episodes) | `results/libero_gt/rollouts/rollout_report.txt` |
| Original task completed despite the changed instruction | 60.6% | same |
| Generated futures that go to the instructed object | 25% | same |
| Agreement of the generated future with the real behaviour | 94.7% (82.0% with pre-motion frames only) | same |
| Action follows the video when video and action text disagree | 98.8% | `results/libero_gt/imagination/swap/swap_report.txt` |
| Best of 16 seeds / text CFG 7 / negative-prompt guidance | 28.7% / 23.8% / 27.8% | `results/libero_gt/bestofn`, `neggd` |
| Attention injection, closed loop, Goal conditions | grounding 36.7% → 90.0% | `results/libero_gt/rollouts/inject_report_inits0-4.txt` |
| RWR, held-out initial states, no injection | grounding 40.0% → 94.2% (91.7–95.0 over 3 training seeds) | `results/final/SUMMARY.md` |
| Original tasks after RWR (20 tasks) | Goal 96% → 99%, Object 99% → 98% | `results/final/SUMMARY.md` |
| Unseen instructions in the same scene (train 4, test 2) | 8 → 37–49 of 80 | `results/final/SUMMARY.md` |
| Changed-goal success after RWR | 3.3% → 3.3% | `results/libero_gt/rwr/eval_r1_report.txt` |

Ablation on the six Goal conditions (grounding on held-out initial states, no injection at test time):

| Model | Rollouts used | Reward filter | Grounding | Plate → stove | Plate → cabinet |
|---|---|---|---|---|---|
| Original | none | none | 40.0% | 0/20 | 0/20 |
| RWR without exploration | own rollouts, no injection | yes | 58.3% | 0/20 | 0/20 |
| Exploration, no reward filter | injected | no | 82.5% | 4/20 | 19/20 |
| RWR (exploration + reward) | injected | yes | 94.2% | 17/20 | 20/20 |

Position experiment (Object suite, original model): grounding is 85% when the instructed object stands within 5 cm
of its own training position, 42.5% at 5–10 cm, and at most 10% beyond 10 cm.

## Known limits

- Task success does not rise. After reaching the right object the robot fails to lift or carry it
  (`results/libero_gt/rwr/after_touch_report.txt`).
- One RWR round is close to reward-filtered imitation of the exploration policy. A second round on the model's own
  rollouts gave no gain because the binary reward was saturated.
- The attention injection uses the object position from the simulator. It is an exploration tool, not a deployable method.
- Everything is measured on one model (Fast-WAM), 10–20 episodes per condition, one to three seeds.

## Repository layout

```
scripts/libero_gt/   ground-truth table, future-frame judge, model server, rollouts, RWR training and evaluation
scripts/final/       orchestration of the later experiments (seeds, ablations, forgetting, positions, GRPO smoke test)
scripts/             earlier RoboFollow / RoboTwin stage (environment setup, data conversion, evaluation)
configs/             Fast-WAM configs for the RoboFollow stage
notes/               protocol and literature notes
results/             text reports and small tables of every experiment (no rollouts, no weights)
slides/midterm_deck/ slide sources, figures, speaker script
REPORT.md            report of the earlier RoboFollow stage
```

Key files:

| File | Role |
|---|---|
| `scripts/libero_gt/lp_common.py` | LIBERO-Pro environment helpers, projection to image coordinates |
| `scripts/libero_gt/build_gt_table.py` | Table of conditions: instructed / original objects and their pixels |
| `scripts/libero_gt/judge_eval.py` | Rule that decides which object a gripper track goes to |
| `scripts/libero_gt/imag_server.py` | Model server: IDM / first-frame inference, per-request seed, CFG, negative prompt, attention injection, trained cross-attention weights |
| `scripts/libero_gt/imag_rollout.py` | Closed-loop rollout client and all arms (baseline, injection, placements, logging for training) |
| `scripts/libero_gt/imag_swap.py` | Video-swap experiment |
| `scripts/libero_gt/rwr_train.py` | Reward-weighted regression on the video cross-attention |
| `scripts/libero_gt/rwr_eval.py`, `after_touch.py` | Behaviour tables from rollouts |
| `scripts/final/night1.py` … `night4.py` | Experiment drivers; `orch.py` starts servers and clients |
| `scripts/final/place_gen.py` | Randomised object placements with collision / table / camera checks |
| `scripts/final/grpo_smoke.py` | Flow-GRPO-style SDE sampling with mixed on-policy / off-policy groups (smoke test only) |
| `scripts/final/summarize.py` | Builds `results/final/SUMMARY.md` |

## Attention on a predicted video

From one observation of a public LIBERO demonstration, Fast-WAM predicts nine frames for “Put the plate on the stove.” Each clip shows the decoded video beside a 7×7 grid. A cell's label identifies the word with the largest measured cross-attention there. Both clips use the same prediction at 4 fps.

- Rank the words in the task instruction. [Instruction-word video](results/libero_gt/attention_video/plate_on_stove_instruction_4fps.mp4)
- Include the fixed prompt template in the ranking. [Full-prompt video](results/libero_gt/attention_video/plate_on_stove_prompt_4fps.mp4)
- Prepare the public observation and reproduce the capture and render. [Visualization guide](scripts/libero_gt/attention_video/README.md)
- Check the sample source, model revision, word counts and video checksums. [Example provenance](results/libero_gt/attention_video/provenance.json)
- Read how the original study measured attention, modified inference and tested the resulting actions. [Experiment and code notes in Korean](notes/attention_inference.md)
- See how the current plate location biases text attention during video generation and how the simulator updates it after ten actions. [Diagram in Korean](results/libero_gt/n4_inject/n4_plate_attention_bias_ko.png) · [Vector version](results/libero_gt/n4_inject/n4_plate_attention_bias_ko.svg)

### What changes when the plate word receives a bias?

The N4 intervention has two controls. The word control adds 2 to the logit for `plate` at every video cell, including cells away from the plate. The location control adds a further 3 in the nine agent-view cells around the plate. In the original 80-observation experiment, the future-video judge picked the instructed object in 20 cases without injection, 25 with the word control alone, 27 with the location control alone, and 32 with both. The counts measure the judged gripper direction in generated clips. [Original N4 comparison](results/libero_gt/n4_inject/n4_inject_report.txt)

The video uses one observation from public LIBERO `demo_0`, the instruction “Put the plate on the stove” and seed 42. Each chapter pairs the same baseline with a different bias and shows their decoded RGB predictions. The right panel shows `100 × (p_condition − p_baseline)` in percentage points. Colors use the same nonlinear scale in all chapters. The negative global condition begins at 11.25 seconds. [Five-condition heatmap video](results/libero_gt/attention_video/plate_on_stove_attention_delta_4fps.mp4) · [Measurements and cell counts](results/libero_gt/attention_video/plate_on_stove_attention_delta.json)

| Global, local logit bias | Mean `plate` probability in the 9 nearby cells | Mean in the 40 outside cells | `plate` ranks first among instruction words | `plate` ranks first among full prompt words |
|---|---:|---:|---:|---:|
| 0, 0 | 0.104% | 0.101% | 1/147 | 0/147 |
| +2, 0 | 0.647% | 0.612% | 147/147 | 10/147 |
| +2, +3 | 5.994% | 0.617% | 147/147 | 34/147 |
| 0, +3 | 1.472% | 0.100% | 28/147 | 27/147 |
| −2, +3 | 0.265% | 0.016% | 26/147 | 0/147 |

The 147 measurements cover 49 agent-view cells at three latent times across nine RGB frames. Each cell normalizes over the full model context. The target in this demonstration projects to column 3, row 5 (zero-based). Removing the +2 global bias kept the mean outside the target neighborhood close to baseline. Setting it to −2 lowered the outside mean by 0.085 percentage points and raised the nearby mean by 0.161 percentage points relative to baseline. This five-condition run generated predictions only. The authors separately executed actions in simulation for up to 400 steps and recorded changed-goal success in 6/80 baseline episodes and 5/80 episodes with the (+2, +3) bias. [Episode-level results](results/libero_gt/rollouts/inject_rows_inits0-4.csv)

With the model and environment prepared, run the complete example from the repository root. The launcher writes a new local run under `runs/attention_video/plate_on_stove/`.

```bash
bash scripts/libero_gt/attention_video/run_example.sh --compare-n4
```

## Setup

Third-party code is not vendored. Clone each repository into `third_party/` at the commit we used. None of them is modified.

| Directory | Repository | Commit |
|---|---|---|
| `third_party/FastWAM` | https://github.com/yuantianyuan01/FastWAM | `7faa711` |
| `third_party/LIBERO-PRO` | https://github.com/Zxy-MLlab/LIBERO-PRO | `eafdb80` |
| `third_party/co-tracker` | https://github.com/facebookresearch/co-tracker | `82e02e8` |
| `third_party/RoboFollow` (earlier stage only) | https://github.com/AutoLab-SAI-SJTU/RoboFollow | `f642e3d` |
| `third_party/RoboTwin` (earlier stage only) | https://github.com/RoboTwin-Platform/RoboTwin | `6dde571` |
| `third_party/EWMBench` (earlier stage only) | https://github.com/AgibotTech/EWMBench | `3a5531c` |

Other inputs:

- Checkpoint: `libero_optional_idm_2cam224.pt` and its `_dataset_stats.json` from https://huggingface.co/yuanty/fastwam,
  placed in `checkpoints/fastwam_release/`.
- LIBERO-Pro task-change BDDL and initial states: Hugging Face `zhouxueyang/LIBERO-Pro`, placed under `data/libero_pro/`
  (see `results/libero_gt/README.md` for the exact layout).
- Two Python environments, because Fast-WAM and LIBERO need different packages:
  `envs/fastwam` (Fast-WAM requirements, torch 2.7) and `envs/liberopro` (LIBERO-PRO, robosuite 1.4.1, mujoco 3.1.6, torch 2.9).
  The model runs in the first and the simulator in the second; they talk over a local socket.

**Set the repository root before running anything:**

```bash
export WAM_ROOT=/path/to/this/repository
source $WAM_ROOT/scripts/libero_gt/env.sh     # simulator side: sets $LPY, EGL, LIBERO paths
source $WAM_ROOT/scripts/fw_env.sh            # model side: sets $FWPY
```

`MUJOCO_EGL_DEVICE_ID` (default 0) selects the GPU used for rendering and is machine specific.
`ORCH_NGPU` (default 2) tells the drivers how many GPUs to spread model servers over.

## Reproducing the main experiments

```bash
# 1. ground-truth table of the conditions
$LPY scripts/libero_gt/build_gt_table.py --variants all --out results/libero_gt/gt_all24

# 2. model server (model env) and closed-loop rollouts (simulator env)
$FWPY scripts/libero_gt/imag_server.py --port 6100 &
$LPY scripts/libero_gt/imag_rollout.py --port 6100 --arms idm_instructed ff_instructed idm_original
$LPY scripts/libero_gt/imag_rollout_eval.py

# 3. exploration rollouts with attention injection, logged for training
$LPY scripts/libero_gt/imag_rollout.py --port 6100 --arms idm_inj_a2_s3 --inits $(seq 0 29) \
     --conditions <the six Goal tasks> --full-until 200 --out results/libero_gt/rwr/r1

# 4. reward-weighted regression on the video cross-attention
$FWPY scripts/libero_gt/rwr_train.py --rwr results/libero_gt/rwr/r1/idm_inj_a2_s3 \
     --replay results/libero_gt/rwr/r1/idm_original --out results/libero_gt/rwr/r1_train

# 5. evaluate the trained weights on held-out initial states, no injection
$FWPY scripts/libero_gt/imag_server.py --port 6200 --xattn results/libero_gt/rwr/r1_train/xattn_step1500.pt &
$LPY scripts/libero_gt/imag_rollout.py --port 6200 --arms idm_instructed --inits $(seq 30 49) --out results/libero_gt/rwr/eval_r1
$LPY scripts/libero_gt/rwr_eval.py base=results/libero_gt/rwr/eval_base/idm_instructed rwr=results/libero_gt/rwr/eval_r1/idm_instructed

# later experiments (seeds, ablations, forgetting, positions, GRPO smoke test)
$LPY scripts/final/night1.py && $LPY scripts/final/night2.py && $LPY scripts/final/night3.py
```

One RWR training run takes about 16 minutes and 50 GB of GPU memory on a B200; one model server takes about 24 GB.
A 400-step episode takes two to three minutes.

## Experiment log

Newest first. Paths are under `results/`.

| Date | Experiment | Size | Outcome | Results |
|---|---|---|---|---|
| Dec 2 | On-policy RWR rounds on moved objects | 3 rounds × 120 episodes + test | Running at the time of writing | `final/6_onpolicy_position` |
| Dec 2 | RWR without exploration (on-policy, no injection) | 180 rollouts, 3 models, 200 eval episodes | 58.3%; plate conditions stay 0 of 20 | `final/2c_onpolicy` |
| Dec 2 | GRPO smoke test | 60 iterations, 1 condition | Runs; 3.9 s per iteration, 55 GB | `final/5_grpo` |
| Dec 2 | Position experiment, Object suite | 240 + 80 episodes | Grounding 85% at 0–5 cm, at most 10% beyond 10 cm | `final/4_position` |
| Dec 2 | Forgetting check on 20 original tasks | 400 episodes | Goal 96% → 99%, Object 99% → 98% | `final/3_forgetting` |
| Dec 2 | Exploration without the reward filter | 3 models, 200 eval episodes | 82.5%; plate onto stove 4 of 20 | `final/2a_nofilter` |
| Dec 2 | RWR with training seeds 1 and 2 | 6 models, 400 eval episodes | 95.0%, 91.7%; unseen conditions 42 and 37 of 80 | `final/1_eval_seed` |
| Dec 1 | Sampling seeds 1 and 2 | 640 episodes | 94.2% on both | `libero_gt/rwr/eval_seed*_report.txt` |
| Dec 1 | Leave-two-out generalisation | 2 models, 80 episodes | Unseen conditions 8 → 49 of 80 | `libero_gt/rwr/eval_split_report.txt` |
| Dec 1 | After-contact analysis | 113 episodes | Never lifted 30%, carried part way 50%, success 3.5% | `libero_gt/rwr/after_touch_report.txt` |
| Dec 1 | RWR round 2 (own rollouts) | 180 rollouts, 180 eval episodes | 95.8%; reward saturated | `libero_gt/rwr/eval_r2_report.txt` |
| Dec 1 | RWR round 1 | 180 + 60 rollouts, 1500 steps, 180 eval episodes | 40.0% → 94.2%; original task kept | `libero_gt/rwr/eval_r1_report.txt` |
| Dec 1 | Attention injection, closed loop | 160 episodes | Goal 36.7% → 90.0%; Object unchanged | `libero_gt/rollouts/inject_report_inits0-4.txt` |
| Dec 1 | Attention injection, open loop | 480 futures | Strong setting breaks the video and fools the judge | `libero_gt/n4_inject` |
| Dec 1 | Original object removed from the scene | 320 futures | Correct futures 24.4% → 44.7% | `libero_gt/n2_remove` |
| Dec 1 | Cross-attention maps | 80 observations | Weak evidence only (7×7 grid) | `libero_gt/n3_attn` |
| Dec 1 | Negative-prompt guidance | 1280 futures | 27.8% at w = 5 | `libero_gt/neggd` |
| Nov 30 | Best-of-16 seeds and text CFG | 1600 futures | pass@16 28.7%; CFG 7 23.8% | `libero_gt/bestofn` |
| Nov 30 | Closed-loop baseline, three settings | 480 episodes | 7.5% success, 60.6% original task | `libero_gt/rollouts/rollout_report.txt` |
| Nov 30 | Video-swap | 80 observations | Action follows the video in 98.8% | `libero_gt/imagination/swap` |
| Nov 30 | Future frames for both instructions | 80 pairs | 32 pairs practically identical | `libero_gt/imagination` |
| Nov 27–30 | Ground-truth table and future-frame judge | 20 conditions, demonstrations | Judge 96–97% on demonstrations | `libero_gt/gt_all24`, `judge_check` |
| Nov 18–26 | RoboFollow / RoboTwin stage: environment, data conversion, Fast-WAM fine-tuning and evaluation | see `REPORT.md` | Moved to LIBERO-Pro because no RoboFollow checkpoint of Fast-WAM is public | `REPORT.md`, `phase3` |

Things that went wrong along the way and are worth knowing:

- The official LIBERO evaluation passes the original instruction (`task.language`) even on task-change suites. We set the changed instruction ourselves.
- The future-frame judge is unreliable on a single 9-frame chunk; two stitched chunks (17 frames) are used.
- A strong attention injection breaks the generated video, and the tracker-based judge then reports 71% correct. Rewards are taken from simulator behaviour only.
- `text_cfg_scale` is ignored by the released IDM inference code; CFG and negative-prompt guidance were added on the video stage in `imag_server.py`.
- No demonstration exists for any of the six changed Goal tasks, so demonstration fine-tuning could not be run as a baseline.

## Acknowledgements

Built on Fast-WAM, LIBERO and LIBERO-PRO, CoTracker3, RoboFollow and RoboTwin 2.0. Please refer to their licences.
