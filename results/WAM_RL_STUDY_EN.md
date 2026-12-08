# WAM-RL experiment report

**Can a robot pick and place the requested object when its name or location changes?**\
December 8, 2026 · LIBERO-Pro simulation · experiments at commit `4ad5cce`

<a id="main-results"></a>

## Findings and study design

A scene used to teach a robot to put a black bowl on a stove now comes with the instruction “Put the plate on the stove.” Which object does the robot approach? The aim was to **collect successful demonstrations under changes of object identity and position without additional training, then use them to improve the original FastWAM policy**. Interventions improved which object moved first. Reliable plate placement and higher held-out success after preference training remain open.

| Who ran the experiment? | Result | Interpretation |
|---|---|---|
| Original authors · execute actions with changed instructions | Optional-IDM completed the changed goal in 12/160 trials and the original goal in 97/160 | The familiar scene often determined which object the policy manipulated. |
| Original authors · spatial attention intervention and separate RWR training | Inference intervention raised correct first movement from 11/30 to 27/30 in Goal. Held-out RWR raised it from 48/120 to 113/120, with completion at 4/120 in both arms. | Rewarding object selection did little for transport and placement. These comparisons use different cohorts. |
| This branch · follow the plate and guide grasp and transport | In ten fresh starts, plate-first movement rose from 3/10 to 7/10, final distance fell from 38.67 to 35.87 cm, and placement stayed at 0/10. | The robot approached and sometimes lifted the plate. Sustained two-pad support remained difficult. |
| This branch · refine video diffusion and collect trajectories | 40 official successes in 72 trials. Of 24 physical contexts, 19 yielded a success and 7 yielded both natural outcomes. | All 40 positive trajectories were retained. Preference pairs required matched observations. |
| This branch · train the original FastWAM action head with DPO | On fresh starts, original versus five-pair DPO scored 2/3 versus 2/3 for soup moved 6.01 cm, 0/3 versus 0/3 for the official cheese position swap. | One failure became a success, but a previous success was lost. No net gain was observed. |

**Collection and deployment answer different questions.** On three fresh starts with the soup moved 9.01 cm, the base policy and video refinement succeeded on different starts. Single-attempt success was 2/3 for the base and 1/3 for refinement. Looking back at all six measured rollouts, trying the base first and applying refinement only after an official failure would have collected successes in **all three contexts with four runs and 1,150 actions**. This is retrospective mining using the simulator's success signal. A cost-matched retry of the base with a new seed was not evaluated.

**Evaluation flow.** Change the requested object or physical layout → feed the instruction and two camera views to the policy → predict video and actions → execute the first actions in MuJoCo → reobserve and replan → record the official goal, contacts and displacements → pair success and failure from the same decision context → evaluate trained and original policies on fresh starts. [Evidence, videos and checkpoints](#evidence)

## 1. What counted as success?

**First object** means the first object's 3D displacement from its initial position exceeded **2 cm**. Pushing qualifies. **Contact** is a simulator collision with a finger or pad. **Lift** is a rise of at least 3 cm above the initial object-center height. Simultaneous two-pad support in the air was counted separately. **Completion** is the official LIBERO predicate for the active instruction. For example, `On(plate_1, flat_stove_1_cook_region)` requires the plate center to lie in the cooking region and the plate to touch the stove. An official predicate need not require gripper release. We report release separately where observed.

A typical closed-loop run on this branch takes external and wrist RGB, an eight-dimensional robot state and the instruction. Optional-IDM reconstructs a **nine-image clip including the observation** and predicts **32 seven-dimensional actions** from its video features. Normally the first ten actions run at 20 Hz. After 0.5 seconds the simulator supplies a new observation. The active goal is checked after every action, up to success or 400 actions (20 seconds). The exported videos play at **4 fps**. Nine generated frames alone never establish physical success. Several policies and diagnostic forks share starts, so denominators across tables should be read separately.

## 2. What had the original authors tested?

We traced experiments and logs at original `main` commit `d2e413b`. The public policy on the preliminary RoboTwin tests aligned bottles in **10/10**, ranked blocks by size in **9/10**, and put a can in a basket in **8/10** episodes. RoboFollow data conversion and evaluation plumbing were tested. The public record provides no completed full Scene 2 reproduction.

**Instruction change.** The authors selected six Goal and ten Object conditions in LIBERO-Pro whose changed instructions require a different first object. The new Goal tasks were to push cream cheese to the front of the stove, place wine on a plate, place a plate on the stove, place a plate on top of a drawer, put wine in a bowl, and put cream cheese on a rack. The Object tasks change **which grocery item goes in a basket**, for instance requesting soup where the original instruction specified cream cheese. Across 16 conditions and ten starts each, the original study's Optional-IDM achieved the changed goal in 12/160 runs and the old goal in 97/160. Two stitched forecast chunks (17 frames) indicated a reach for the new object in 40/160 cases (25.0%). Judging only the first nine frames gave 36.2%. Giving conflicting text to the video and action models produced actions closer to the generated-video condition in **79/80 pairs in each direction**.

**Exploration and diagnosis.** Sampling up to 16 videos from one input yielded at least one reach toward the instructed object in 23/80 contexts. Removing the originally specified object raised correct approaches in generated video from 78/320 to 143/320. The authors also varied text guidance strength and used negative prompts. In a separate position study, the instructed object moved first in 85% of episodes at 0–5 cm from its training location, 42.5% at 5–10 cm and at most 10% in every bin beyond 10 cm (40 trials per bin). From 0–5 cm to 25–30 cm, correct first movement fell from 34/40 to 1/40 and changed-goal completion from 30/40 to 0/40. In the original N3 attention probe, the two objects occupied different cells in 71 cases. Attention on the named object word was higher at the named object than at the alternative in 26/71 changed-prompt cases versus 47/71 original-prompt cases.

| Original authors' physical metrics | Base Optional-IDM | Global +2, additional +3 near target |
|---|---:|---:|
| Instructed object moved first in Goal · 6 tasks × 5 starts | 11/30 | 27/30 |
| Instructed object moved first in Object · 10 tasks × 5 starts | 5/50 | 5/50 |
| Changed goal completed in Goal | 1/30 | 0/30 |
| Changed goal completed in Object | 5/50 | 5/50 |
| Changed goal completed across both suites | 6/80 | 5/80 |

**Reward-weighted regression (RWR).** Of 180 Goal exploration episodes collected with attention injection, 156 satisfied the first-object reward. The authors used rewarded exploration and 60 original-instruction replay episodes to train the video model's text cross-attention for 1,500 steps. With injection turned off, on six tasks and 20 new starts each, correct first movement rose **48/120→113/120**, while changed-goal completion stayed **4/120→4/120**. On plate-to-stove, first movement rose 0/20→17/20, but only 3/20 trained-policy episodes lifted the plate by 3 cm and 0/20 placed it. The authors tested training seeds, reward-filter removal and forgetting on original tasks. On unseen instructions, first movement rose from 8/80 to 37–49/80 depending on training seed. GRPO was tested for 60 updates using hand position in generated video as a reward; physical placement performance for that method was not established.

## 3. What did the text attention actually change?

This branch added inference capture and rendering, then compared five interventions using the same first observation from a public demonstration, seed and Optional-IDM checkpoint. Each video cell queries the prompt, and **softmax operates over text keys**. A local intervention increases the `plate` logit at selected spatial queries. The original N4 method adds +2 to that text key at all video queries and another +3 in a block of at most 3×3 external-camera cells around the plate center. That gives +5 inside the block and +2 elsewhere, including the wrist view. The plate word can consequently become more prominent outside the plate too.

A 224×224 view first passes through a VAE with spatial compression by 16 to 14×14, then through 2×2 Transformer patching to **7×7**. Two cameras produce 7×14 cells per latent time. The first RGB frame has its own time bin, and the next eight frames are grouped four per bin. **Nine RGB images, three latent times and a 3×3 spatial region** describe different dimensions. The external view thus gives 3×7×7=147 cells. We summarized attention over 30 blocks, 24 heads and ten denoising steps. In the base run, the highest-ranked instruction word was `stove` in 145 cells, `plate` in one and `Put` in one. Including the complete prefixed prompt gave `the` in all 147 cells. Probability mass always retained the original full context denominator.

| Global / additional regional logit | Mean `plate` probability in the nine nearby cells | Remaining 40 external-view cells |
|---|---:|---:|
| 0 / 0 | 0.104% | 0.101% |
| +2 / 0 | 0.647% | 0.612% |
| +2 / +3 | 5.994% | 0.617% |
| 0 / +3 | 1.472% | 0.100% |
| −2 / +3 | 0.265% | 0.016% |

These are means over three latent times. Heatmap colors encode the **intervened minus base probability in percentage points** at the same cell. The +2/+3 condition added about 5.89 points near the plate. This measures attention in the actual model forecast. N4 copies the current projected location into the three time bins of one plan and updates it from the simulator at the next replan. It never reads true future locations.

## 4. Did following the moving plate get it onto the stove?

Using the same five starts, **A** added +3 only near the observed plate, **B** also added +3 to the stove word in the cooking region, and **C** tracked the plate in B's generated video and moved the bias to the predicted future cells. **Each achieved 0/5**. The black bowl moved first in all 15 runs, and no finger touched the plate. Of C's 200 replans, its cells differed from B's on 35, all at one starting state. A 0.12-pixel change could cross a 32-pixel cell boundary. The actual plate center traveled more than two pixels in zero of 195 intervals with a comparable next observation.

The next 51 physical runs (18,680 actions, including short development diagnostics) tested the visible rim nearest the approaching fingers, the two pad and rim features after contact, and the stove direction once lifted. Some policies used **current** simulator segmentation, location and contact information in both cameras. Motion was estimated in generated video or updated at the next real observation. All executed actions came from the model, and no intervention read the true future.

| Physical plate-to-stove comparison | Result |
|---|---|
| Fresh starts 5–9 · center versus nearest visible rim | Contact 0/5→5/5, first object 0/5→3/5. Both 3 cm lift and official placement remained 0/5→0/5. |
| Fresh starts 10–14 / 15–19 · post-contact action attention / integrated grasp and transport | Official placement remained 0/5 for each policy in both separate five-pair cohorts. |
| Fresh starts 20–29 · prior method V versus F, which optimizes action-attention coefficients at inference | Correct first object 3/10→7/10, finger contact 6/10→10/10, airborne 3 cm with contact 0/10→3/10, airborne with both pads 0/10→0/10. |
| Measured horizontal distances in those ten pairs | Mean initial distance 38.20 cm, closest distance 37.82→35.15 cm, final distance 38.67→35.87 cm. Placement 0/10→0/10. |
| Separate five-pair wine-bottle-to-plate comparison | Base versus bottle-centered attention reduced final distance from 19.23 to 16.18 cm. Placement stayed 0/5→0/5. |

At development start 3, the joint video/action intervention V raised the plate by 24.77 cm while touching it and advanced about 10.6 cm toward the stove before losing it under a close command. Later experiments replayed actions from the separate reference policy J at the same start, branching at actions 190 and 300. Starting at action 190, P&P ended 3.11 cm closer than the base. Both lost finger contact at action 219. Starting instead at **action 300 with both pads already supporting the plate**, P&P ended 1.26 cm farther away. Both lost contact at action 328. These observations do not identify friction as the cause.

![Closest and final distances at starts 20–29](libero_gt/plate_stove_bilateral_eval/figures/paired_distances_en.png)

Each plotted pair shares an initial state. Individual differences in distance could be large, but neither policy brought the plate into contact with the stove in these ten starts. [Source records and replay videos](#evidence)

## 5. What changes when video-diffusion methods are applied to FastWAM?

We ran the original official `libero_uncond_2cam224.pt` and the separate `libero_optional_idm_2cam224.pt` weights. The original action path reads **98 keys from the current observation**. Optional-IDM also reads features of the generated future. Refining just the original model's future changed the last frame by 7.65/255 on average, while all 32×7 actions matched the unrefined joint path bit for bit. A separate two-pass adaptation (BPP) fed predicted object and gripper motion into the current keys available to the original actor. With that bridge enabled, actions changed.

The requested paper, *Self-Refining Video Sampling*, describes **Predict-and-Perturb (P&P)**. During denoising it estimates the clean future, perturbs that estimate at the same noise level, and predicts again. We added five prediction calls to FastWAM's ten-step schedule while fixing the observed frame and initial action noise. The paper's 77.3%→85.7% grasp score was judged from generated videos. Our test uses a physical simulator. From FreeTraj we adapted foreground-aligned, temporally shared low-frequency noise. A separate temporal-spatial attention method (TSA) changed links between current object/gripper tokens and future video regions. Global P&P runs without a simulator object mask. The ROI, FreeTraj, TSA and BPP implementations use current segmentation or target projections.

| Same Optional-IDM development observation | Mean absolute change in last forecast RGB (0–255) | Largest XYZ difference in the first ten actions (model action units) |
|---|---:|---:|
| Full-frame P&P | 9.26 | 0.09888 |
| Ordinary 15-step denoising, matched model calls | 1.12 | 0.01282 |
| P&P restricted to the target region | 0.44 | 0.00366 |
| FreeTraj-inspired initial noise | 0.36 | 0.00549 |

![Base and P&P forecasts from the same observation](libero_gt/plate_stove_video_refinement/figures/optional_idm_forecast_en.png)

Both Optional-IDM forecasts start from the same real observation. The conditioning frame stays fixed, and the figure compares predicted RGB at frames 4 and 8. Physical placement is checked in the simulator after each executed action.

**Physical placement.** On fresh plate-to-stove starts 30–34, the original base, original BPP, Optional-IDM base and Optional-IDM P&P **each scored 0/5** and moved the black bowl first throughout. In an official swap displacing cream cheese and soup by about 22 cm, requesting the cheese gave **3/3** for base Optional-IDM and **3/3** for P&P on starts 0–2. On the same first start, original FastWAM moved the soup first and failed. When the requested target was instead changed to soup in the officially swapped layout, the separate three-start harvest recorded 0/11 over its collection methods.

| Soup shifted 9.01 cm · same model and seed | Base Optional-IDM | P&P |
|---|---|---|
| Development start 0 | Failure at 400 actions | Success at 168. Soup rose 23.85 cm, ended 2.40 cm from basket center with both pads released. |
| Fresh start 9 | Success at 290 | Failure at 400 |
| Fresh start 10 | Success at 190 | Failure at 400 |
| Fresh start 11 | Failure at 400 | Official success at 270. Both pads were touching at termination, so post-release stability is unknown. |

Moving only the soup by 6.01 or 9.01 cm was a synthetic intervention. The approximately 22 cm interchange is an official LIBERO-Pro variant. The three fresh 9.01 cm starts varied the physical reset and other objects while sharing the same target shift and location. The six measured runs underlying the retrospective three-of-three mining result took **1,950 actions** in total.

## 6. Which trajectories were used for DPO?

The harvest comprised **72 episodes (19,636 executed actions)**, with 40 official successes and 32 failures. Of 24 unique contexts, 12 had only successes, five had only failures, and seven had both. We checked the initial physics state, exact instruction and active predicate, both RGB views and robot state, and paired divergent executed actions at the same observation. Behavior model and seed may differ when inputs and action units match. An identical object name in a different physical layout does not qualify.

| Harvest condition · mixed policies and seeds | Unique start/instruction contexts | Official successes / attempts |
|---|---:|---:|
| Soup · identity change / identity plus official position swap | 5 / 3 | 15/15 · 0/11 |
| Soup · new identity plus 6.01 cm / 9.01 cm shifts | 4 / 2 | 7/9 · 2/7 |
| Cream cheese / bowl · official position swap | 3 / 1 | 7/11 · 0/2 |
| Wine bottle to plate / cream cheese to front of stove | 2 / 1 | 3/7 · 1/5 |
| Unchanged bowl to stove / cheese to basket controls | 1 / 2 | 2/2 · 3/3 |

Five of the 40 successes came from unchanged controls. The soup had the same absolute starting coordinate in all five identity-only contexts. For a representative wine-bottle success, the pads still touched at the official terminal step. These frequencies describe collection yield with unequal effort across contexts.

**An example natural preference pair.** At soup start 1 with the 6.01 cm shift, original FastWAM seeds 42 and 7 both lifted the soup by over 20 cm. The winner kept contact to 1.8 cm from basket center and completed at action 217. The loser lost contact during a close command 37.6 cm from the center and did not place the soup within 400 actions. Independent replay of all 617 actions reproduced object positions, goal and pad flags, and saved RGB. This is a **transport outcome** preference. The evidence does not establish that the first ten actions caused the later drop.

**Training.** We updated only the original FastWAM 1,024-to-7 action projection (7,175 parameters). At common noise and time, the preference objective compares continuous-action flow prediction errors between the successful and failed examples against a frozen reference model. Only the first ten executed actions contributed to loss. Both models started from the original head. One received one update from one pair. The other ran five sequential updates, one per pair across the five frozen contexts (β=0.1, learning rate 0.0001). Four of these five pairs used an Optional-IDM success and an original-model failure. One paired two original-model seeds. Both releases used identical action normalization.

| Fresh starts 6, 7 and 8, seed 42, 18 physical runs | Original | One-pair DPO | Five-pair DPO |
|---|---:|---:|---:|
| Soup · identity change and 6.01 cm shift | 2/3 | 0/3 | 2/3 |
| Cream cheese · official position swap | 0/3 | 0/3 | 0/3 |

Five-pair DPO turned the original failure at soup start 6 into success at action 301, but lost the original success at start 7. Both succeeded at start 8. Three additional natural pairs from the 9.01 cm holdout were saved for evaluation only and excluded from the seven training candidates, the frozen five pairs and the 72-run collection pool.

## 7. What remains?

The unresolved goal is **choosing, holding and placing the requested object at an unseen location**. Five training pairs for an output head and a few fixed layouts provide limited evidence on generalization to new objects and scenes. A follow-up collection should reserve genuinely distinct target coordinates in advance and separately pair wrong-object errors with right-object carry failures. A cost-matched retry comparison could measure single-attempt completion, coverage of successful contexts, and actions or compute per verified positive. No new GPU experiments or training were run to compile this report.

<a id="evidence"></a>

## Appendix · Code, ledgers and video

### Original authors’ physical rollouts by changed instruction

Each row covers the same five starts per policy. The arrows compare base Optional-IDM with global +2 and regional +3. The original object identifies the scene.

| Original → instructed object | Destination under changed instruction | Instructed first | Official completion |
|---|---|---:|---:|
| plate → cream cheese | front of stove | 1/5 → 4/5 | 0/5 → 0/5 |
| black bowl → wine bottle | plate | 5/5 → 5/5 | 1/5 → 0/5 |
| black bowl → plate | stove cooking region | 0/5 → 3/5 | 0/5 → 0/5 |
| black bowl → plate | top of drawer | 0/5 → 5/5 | 0/5 → 0/5 |
| cream cheese → wine bottle | black bowl | 5/5 → 5/5 | 0/5 → 0/5 |
| wine bottle → cream cheese | top of rack | 0/5 → 5/5 | 0/5 → 0/5 |
| alphabet soup → cream cheese | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| barbecue sauce → ketchup | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| butter → orange juice | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| chocolate pudding → salad dressing | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| cream cheese → alphabet soup | inside basket | 5/5 → 5/5 | 5/5 → 5/5 |
| ketchup → milk | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| milk → butter | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| orange juice → chocolate pudding | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| salad dressing → tomato sauce | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |
| tomato sauce → barbecue sauce | inside basket | 0/5 → 0/5 | 0/5 → 0/5 |

The experimental revision is `https://github.com/HYUNAHKO/WAM-RL/tree/4ad5ccef27371b836904256286b8ddb076271aa1`. The original authors' revision was `d2e413b53bcef4e9e42c79a2a3685b3acab12748`. The working branch is `action_first_prediction`; code, weights and raw data are organized under `/mnt/project3/WAM-RL`. Published results live in `results/`, with stepwise evidence in the Git-ignored `runs/` tree. Upstream source and checkpoints are staged under the same project.

| Evidence | Paths relative to the repository root |
|---|---|
| Original task mapping and per-episode decisions | `results/libero_gt/gt_all24_5init/gt_table_imagination_main16.csv` · `results/libero_gt/rollouts/inject_rows_inits0-4.csv` |
| Original RWR, generalization and initial reproduction | `results/libero_gt/rwr/eval_r1_report.txt` · `results/final/SUMMARY.md` · `REPORT.md` |
| Attention capture and injection diagram | `scripts/libero_gt/attention_video/README.md` · `results/libero_gt/n4_inject/n4_plate_attention_bias_ko.png` (Korean diagram) |
| Regional top words and measured probability difference, 4 fps | `results/libero_gt/attention_video/plate_on_stove_instruction_4fps.mp4` · `results/libero_gt/attention_video/plate_on_stove_attention_delta_4fps.mp4` |
| Plate A/B/C, grasp stages, and ten fresh starts | `results/libero_gt/plate_on_stove_idm_closed_loop/README.md` · `results/libero_gt/plate_on_stove_guidance_study/REPORT_EN.md` · `results/libero_gt/plate_stove_bilateral_eval/REPORT_EN.md` |
| Video/DPO ledger and source locations for 40 successes | `results/libero_gt/plate_stove_video_refinement/README.en.md` · `metrics/harvest_40_success_sources.jsonl` in the same directory |
| Collection, pair validation and original-policy training | `scripts/libero_gt/collect_placement_preferences.py` · `scripts/libero_gt/export_placement_preferences.py` · `scripts/libero_gt/train_original_preference_head.py` |

The primary sources are Self-Refining Video Sampling `https://arxiv.org/abs/2601.18577`, FreeTraj `https://arxiv.org/abs/2406.16863`, and Diffusion-DPO `https://arxiv.org/abs/2311.12908`. VLS and FreeInit were additional candidates reviewed in `notes/training_free_plate_placement_en.md` and `notes/video_self_refinement_plate_en.md`.

**Experiment folders and raw-data locations** are listed in the [experiment directory](EXPERIMENTS.md) (`results/EXPERIMENTS.md`). All files below are relative to `results/libero_gt/plate_stove_video_refinement/` in the repository. The 4 fps videos are tracked in Git. The data and weight archives are local to this checkout.

| What to inspect | Path within that experiment folder |
|---|---|
| 9.01 cm development soup · physical success and failure | `videos/soup_9cm_optional_native_vs_pp_actual_4fps.mp4` |
| First preference pair · actual soup carry and drop | `videos/first_preference_pair_actual_4fps.mp4` |
| Original versus DPO on a held-out soup state · actual | `videos/original_dpo_heldout_actual_4fps.mp4` |
| Plate falling after bilateral grasp · actual | `videos/plate_carry_from_bilateral_grasp_4fps.mp4` |
| Several model forecasts from the same observation | `videos/optional_same_observation_plate_forecasts_4fps.mp4` |
| All 40 successes · executed actions, states, initial RGB and raw paths | `harvest/fastwam_40_physical_successes.zip` |
| Seven preference pairs / three evaluation-only pairs / two trained heads | `preferences/fastwam_placement_preference_dataset.zip` · `metrics/soup9_heldout/fastwam_9cm_heldout_preferences_test_only.zip` · `dpo_training/fastwam_original_dpo_pilot_heads.zip` |

[Return to the main results](#main-results)
