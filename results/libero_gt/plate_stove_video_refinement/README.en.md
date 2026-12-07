# Can video refinement help FastWAM pick and place a renamed or relocated object?

**On one development start, Predict-and-Perturb (P&P) turned a failed physical placement into a success.** We moved the instructed soup can horizontally by 9.01 cm. Given identical cameras, proprioception, prompt, physical state, model weights and seed, the released Optional-IDM baseline moved the can first but never made contact with both pads at once. It raised the can by up to 8.21 cm and finished 60.86 cm from the basket. P&P maintained simultaneous pad contact for 90 physical states, raised the can by 23.85 cm, and completed the official containment predicate at control 168. Both pads had released at completion, 2.40 cm from the basket center. **On three newly registered independent starts, native scored 2/3 and P&P 1/3.** One failure turned into success and two successes turned into failures. The development example is excluded from those rates. [Actual native and P&P rollouts](videos/soup_9cm_optional_native_vs_pp_actual_4fps.mp4) · [Independent physical replay](metrics/matched_soup9_native_pp_cpu_replay.json)

**We also trained the original FastWAM action head.** From 72 completed physical rollouts we obtained seven unique matched preferences and trained on five preregistered pairs. On new starts the baseline and five-pair head each achieved 2/3 for the 6.01 cm soup shift, with one gained and one lost success. Both scored 0/3 on the official cheese swap. The four training-free plate-to-stove policies each scored 0/5. [Per-start physical results](metrics/heads_heldout/episodes.csv)

## What changed across tasks?

A changed identity means that both the instruction and the active simulator goal refer to the new object. With the original cheese-to-basket instruction replaced by soup-to-basket on the same layout, original FastWAM succeeded on start 0 with both policy seeds, reaching the predicate at controls 169 and 171. Other start IDs sometimes keep the target at the same coordinates. In a separate physical intervention we moved only the soup, keeping its rotation and all other objects fixed, by 6.01 or 9.01 cm. These two offsets are controlled synthetic conditions. [Changed-goal actual rollout](videos/target_change_soup_init00_seed42_actual_4fps.mp4) · [6.01 cm geometry](metrics/soup_6cm_reset_geometry.json) · [9.01 cm geometry](metrics/soup_9cm_reset_geometry.json)

The **official LIBERO-Pro position swap** shifts the cream cheese by 21.74 cm and the soup by 22.02 cm on start 0, with the same cheese-to-basket instruction. Optional-IDM native and Optional-IDM P&P both completed 3/3 starts. Completion steps for native/P&P were 144/140, 138/140 and 134/141. A temporal attention perturbation, TSA, reached the goal at 143 in its one development trial. For P&P on start 0, the cheese rose 25.65 cm and ended inside the basket, 1.59 cm from its center, with neither pad touching. Original FastWAM targeted the distractor in its matched start-0 trials. In another development case the Optional-IDM achieved the wine-bottle-on-plate predicate at 105 steps under the released schedule and at 112 under the author's schedule. Both pads still touched the bottle at those terminal states. [Actual 4-fps native/P&P comparison on the official swap](videos/official_position_cheese_native_vs_pp_4fps.mp4) · [Cheese replay](metrics/official_swap_preference_cpu_replay.json) · [Wine replay](metrics/second_natural_pair_cpu_replay.json)

## Prospective confirmation on the 9.01 cm soup shift

After seeing development start 0, we registered starts 9, 10 and 11 before evaluating them. Each comparison shared the complete physical reset, input images, 8D state, prompt, official Optional-IDM checkpoint and seed 42. We verified the 9.01 cm horizontal offset with fixed yaw and no reset overlap with the training pairs. [Preregistration and geometry](metrics/pp9_confirmatory_registration.json) · [All six physical episodes](metrics/soup9_heldout/episodes.csv) · [Paired statistics](metrics/soup9_heldout/summary.json)

| Unseen start | Released Optional-IDM native | P&P |
|---|---:|---:|
| 9 | Success at 290 | Failure at 400 |
| 10 | Success at 190 | Failure at 400 |
| 11 | Failure at 400 | Success at 270 |
| **Official basket containment** | **2/3 (66.7%)** | **1/3 (33.3%)** |

All six policies moved the correct soup first. P&P on start 11 raised the soup by 24.89 cm; both pads still touched it when the active containment predicate became true, so subsequent stability after release is unknown. Both winning native trials had released the pads at termination. The net paired difference was −33.3 percentage points, with one gain and two losses (exact two-sided p=1). Exact 95% intervals are 9.4–99.2% for 2/3 and 0.8–90.6% for 1/3. P&P supplied a usable successful demonstration in development, but the new small cohort showed no overall success-rate advantage.

For demonstration collection, a retrospective rule would first try the native model on each state and use P&P once after an official failure. On these observed outcomes it would collect at least one success in 3/3 settings using four rollouts and 1,150 controls (290+190+400+270). We reconstructed this from six actual trials totaling 1,950 controls. Native first-attempt success remains 2/3 and P&P first-attempt success remains 1/3. An equal-budget retry with a different native seed was not evaluated. The three new matched preferences are test-only and excluded from all seven training candidates and both optimization runs. [Retrospective cost](metrics/soup9_heldout/retrospective_harvest_rule.json) · [Test-only pairs](metrics/soup9_heldout/evaluation_only_preferences.jsonl)

## What does P&P change?

The paper reports a **generated-video grasp score** of 77.3%→85.7% on Wan2.2. A Gemini judge evaluated videos from 155 grasp prompts. Our adapted 10-step flow sampler repeats denoising at the same noise level on steps 2, 3 and 4 with 3, 1 and 1 extra calls. The original noise and action seeds are 42, auxiliary noise seed 7391, threshold zero. The observed image remains fixed. Neither the external video judge nor future simulator states enter the policy. [Paper, Tables 2 and 6](https://arxiv.org/html/2601.18577v2) · [Author implementation](https://github.com/agwmon/self-refine-video/blob/271be8d1cbc8ca38e48263b46b9568b74ca023aa/functions/pipeline_wan_i2v_pnp.py#L849-L897) · [Methods and related work](../../../notes/video_self_refinement_plate_en.md)

| Model or control | Mechanism and measured same-observation change |
|---|---|
| **Released original FastWAM** | Native action queries read only the 98 observed image keys, using shift 5. In a native joint diagnostic the refined final frame changed by 7.65/255 mean absolute RGB error while the 32×7 action sequence stayed bit-identical. The BPP extension connects motion in the predicted foreground to current observed keys before a second native action pass. A zero bridge matched native 32×7 exactly. The active bridge changed the initial action sequence by up to 0.01465. |
| **Released Optional-IDM** | Separate weights, shift 1. Its 32-step action generator reads all predicted video features. P&P changed the last predicted frame by 9.26/255 mean absolute RGB and the first ten XYZ actions by up to 0.09888 on the same start-3 observation. |
| **Other video controls** | Equal-compute 15-step ODE, spatially restricted P&P, and FreeTraj-inspired trajectory noise gave final-frame/first-ten changes of 1.12/0.01282, 0.44/0.00366 and 0.36/0.00549, respectively. TSA modified spatiotemporal attention logits between current target, hand and future cells at early steps; on the shifted cheese start it changed the first ten XYZ by at most 0.01465. |

Full-frame P&P requires no simulator oracle mask. The original BPP bridge, restricted ROI, trajectory noise and TSA experiments used current MuJoCo target/gripper segmentation; trajectory methods also project the current destination when needed. A real deployment would require corresponding perception. No subsequent simulated physical states enter these policies. [Current-state geometry](../../../scripts/libero_gt/placement_video_geometry.py)

The panels below show predicted frames. The linked simulator clips show actual observations as the policy replanned at 20 Hz, executing ten of its 32 native controls per observation. [All raw same-observation measurements](same_observation_video_controls.json) · [Six predicted futures](videos/optional_same_observation_plate_forecasts_4fps.mp4)

![Native versus P&P predicted RGB at three times](figures/optional_idm_forecast_en.png)

## Does the plate reach the stove?

Starts 30–34 were reserved before outcomes were examined. For original native, original BPP, Optional-IDM native and Optional-IDM P&P, each arm scored **0/5** on the official plate-on-stove predicate. Each completed all 400 controls. The black bowl moved first every time. No arm contacted the plate with a finger or the burner with the plate. The mean final horizontal distance was 37.64 cm in every group. The five final distances were 36.28, 38.19, 37.96, 38.02 and 37.76 cm. There were no discordant pairs within either model. The exact two-sided 95% interval for each 0/5 rate is 0–52.2%. [All 20 trials](metrics/heldout/plate_heldout_episodes.csv) · [Paired intervals and counts](metrics/heldout/plate_heldout_summary.json) · [Original start 30](videos/plate_original_init30_actual_4fps.mp4) · [Optional-IDM start 30](videos/plate_idm_init30_actual_4fps.mp4)

A separate rescue diagnostic replayed identical historical start-3 actions up to step 190 with the plate already raised against one finger pad. Each branch applied 210 newly inferred controls. Starting from 37.71 cm away, final distances to the burner were 27.70 cm for native, 24.59 cm for P&P and 27.42 cm for trajectory noise. Each branch recorded 29 states with a finger touching the raised plate free of scene contact. None achieved simultaneous airborne dual-pad contact or stove contact, and all failed the official placement predicate. At the final finger contact (step 218), P&P was 26.28 cm from the target versus 28.49 cm for native. The plate then fell onto the cream cheese at step 223 in the P&P branch. The final distance incorporates motion after contact was lost. [Full 1,200-control replay and geometry](plate_carry_from_measured_lift.json)

At a later development fork, step 300, the plate was simultaneously touching both pads and free of table support. Each policy used the same 300 preceding actions and physical state and generated 100 new controls. The plate started 32.37 cm from the burner and ended 31.58 cm away with native or 32.85 cm with P&P. Both lost finger contact at step 328 despite commanding closure. Respective airborne dual-pad state counts were 19 and 20. Neither branch touched the burner or completed the goal. [Actual two-pad start video](videos/plate_carry_from_bilateral_grasp_4fps.mp4) · [Physical replay and measurements](plate_carry_from_bilateral_grasp.json)

## What can become a preference?

The development harvest produced 72 completed rollouts and 40 official successes across 24 unique prompt/reset contexts. Nineteen contexts had a success. Twelve had only successes, five only failures, and seven had both outcomes. We retained one verified pair per mixed context. The 40/72 ratio describes the collection budget over unequal model, seed and task allocations. For the soup task with both the changed identity and full official object swap, none of 11 exploratory attempts succeeded. [72 physical trajectories and provenance](metrics/harvest_episodes.jsonl) · [Seven matched action pairs](metrics/harvest_pairs.jsonl) · [Counts](metrics/harvest_summary.json)

The first matched pair was collected from original FastWAM itself, on the 6.01 cm moved soup at start 1. Both seeds selected and lifted the instructed soup. The successful seed retained pad contact until step 214, 1.8 cm from the basket center, and reached the official goal at 217. The unsuccessful seed last touched with its right pad at step 180, 37.6 cm from the basket; it lost contact at 181 while commanding closure, finishing 30.44 cm away. Replaying all 617 controls reproduced 619 goal, pad and object states and all 157 saved physical RGB images. Their common first ten controls are labelled with the episode outcome; this does not identify the first ten controls as the cause of later failure. [Both physical trials](videos/first_preference_pair_actual_4fps.mp4) · [Physical replay receipt](metrics/first_natural_pair_cpu_replay.json) · [First portable preference](preference_examples/matched_prefixes.npz)

The exporter requires an identical active task, actual initial simulator state, RGB and proprioception, and assigns the episode outcome to the first differing action prefix with identical observation and executed history. No unmatched later observations enter the objective. We registered the frozen original FastWAM's 1,024→7 action projection with 7,175 trainable parameters. The continuous-action flow preference objective shares timestep and noise between chosen/rejected, compares the frozen reference to the policy, and supervises only the ten executed controls; the unexecuted tail uses common noise. Public action normalization statistics are byte-identical for both release checkpoints. Early trajectories without continuous gripper margins use their executed binary command in dataset units. The one-pair and five-context pilots both start from the original release. Each pair is visited once with β 0.1, learning rate 0.0001, seed 2026. [Five-pair registration](metrics/dpo_multi_pilot_registration.json) · [Working native-model trainer](../../../scripts/libero_gt/train_original_preference_head.py) · [Preference objective and design](../../../notes/placement_preference_data_en.md)

For a separate transport-stage diagnostic, we replayed the 6.01 cm soup winner up to control 140 and branched the untrained original policy from the identical observation. Seeds 7, 42 and 97 all succeeded after 77 new controls (absolute step 217), with released pads and final distance 1.77–1.80 cm. Seed 42 reproduced the entire original suffix exactly. All three continuations share one physical state, and with no losing continuation they yield no additional transport preference. [Actual fork outcomes](metrics/development_soup_carry_forks.json)

| Harvested setting | Physical contexts | Actual successful attempts / attempts |
|---|---:|---:|
| Soup, changed identity | 5 | 15/15 |
| Soup, changed identity plus official position swap | 3 | 0/11 |
| Soup, changed identity and 6.01 cm / 9.01 cm controlled shift | 4 / 2 | 7/9 and 2/7 |
| Cheese, official position swap | 3 | 7/11 |
| Bowl, official position swap | 1 | 0/2 |
| Wine on plate / cream cheese to the front of the stove | 2 / 1 | 3/7 and 1/5 |
| Original bowl on stove / original cheese in basket | 1 / 2 | 2/2 and 3/3 |

The fraction with any positive (19/24 unique settings) uses the entire mixed collection budget. Running the same frozen policy once per held-out state measures single-trial success instead.

Every one of the 40 successes has its own source manifest entry with task, policy, seed, stored array keys and original SHA. Resolve `source_relative_to_run` under `runs/libero_goal/plate_on_stove/placement_search_01`. The companion `fastwam_40_physical_successes.zip` contains all 40 executed action sequences, physical states and first RGB, plus the on-machine source path. The complete decision RGB and observed RGB timelines remain in the original NPZ files. [All 40 successful physical sources](metrics/harvest_40_success_sources.jsonl)

### Actual original FastWAM optimization

The one-pair update changed 7,111/7,175 coefficients after BF16 deployment rounding and its same-sample preference loss fell slightly, 0.69314718→0.69314545. Training including original release loading took 149.63 seconds. The five-pair run started from the same pristine frozen model, took another 0.82 seconds and changed 6,565/7,175 coefficients. Each of the five updates lowered the corresponding example's deployed loss on the sampled noise and time. Peak Torch allocation was 23.35 GiB on one H100. Both heads are 16,461-byte files. This checks actual continuous-action optimization; closed-loop outcomes come from the independent physical evaluation. Restoring the pristine head recovers the archived 32×7 native actions bit-for-bit before and after both weight swaps. For the one-step and five-step heads, the maximum first-ten XYZ difference was 0.02197 and 0.04028. [Head parity receipt](metrics/head_service_parity.json) · [One update](metrics/first_head_pilot_training_receipt.json) · [Five updates](metrics/multi_head_pilot_training_receipt.json)

## Physical generalization of the trained heads

The same original backbone, policy seed 42, reset, RGB and 8D state were used for each comparison. We validated the actual head identity, full native controls and terminal predicates of all 18 trials. Entries show the first successful physical control, or failure at 400. [All 18 trials](metrics/heads_heldout/episodes.csv) · [Paired statistics](metrics/heads_heldout/summary.json)

| Previously untested condition | Original head | One-pair head | Five-pair head |
|---|---:|---:|---:|
| Soup, 6.01 cm, start 6 | Fail | Fail | Success 301 |
| Soup, 6.01 cm, start 7 | Success 212 | Fail | Fail |
| Soup, 6.01 cm, start 8 | Success 301 | Fail | Success 346 |
| **Soup success** | **2/3** | **0/3** | **2/3** |
| Official cheese swap, starts 6, 7, 8 | All failed | All failed | All failed |
| **Cheese success** | **0/3** | **0/3** | **0/3** |

On soup start 6 the original raised the can by only 1.01 cm. The five-pair head lifted it by 24.11 cm, released both pads, and completed the placement 1.02 cm from the basket center. On start 7 it lost a baseline success: the original completed 1.45 cm from the center, whereas the five-pair head ended 41.77 cm away. One gain and one loss leave the net rate unchanged. All three heads moved the distractor soup first in every official cheese trial. Exact two-sided 95% intervals are 0–70.8% for 0/3 and 9.4–99.2% for 2/3. The video presents the lowest-numbered outcome-changing start. An independent simulator replayed all 701 controls in that pair and recovered every camera, goal and pad reading with zero object position error. [Independent physical replay](metrics/original_dpo_heldout_init06_cpu_replay.json) · [Physical original and five-pair comparison](videos/original_dpo_heldout_actual_4fps.mp4)

## Reproduction

Use the original release checkpoint and normalization for `WAM_MODEL_KIND=original`, and the official Optional-IDM release for `WAM_MODEL_KIND=optional-idm`. After the LIBERO simulator, camera assets and model environment are available, run these commands from the repository root. Training writes a new small output projection and a receipt. [Asset sources](../../../scripts/libero_gt/placement_task_assets.json) · [Physical launcher](../../../scripts/libero_gt/run_plate_stove.sh)

```bash
WAM_MODEL_KIND=original bash scripts/libero_gt/run_plate_stove.sh --arms BASE BPP --inits 30 31 32 33 34 --max-steps 400 --record-predictions
WAM_MODEL_KIND=optional-idm bash scripts/libero_gt/run_plate_stove.sh --arms IDM PP --inits 30 31 32 33 34 --max-steps 400 --record-predictions
python scripts/libero_gt/train_original_preference_head.py results/libero_gt/plate_stove_video_refinement/preference_examples runs/repeat_original_first_pair --steps 1 --beta 0.1 --lr 0.0001 --seed 2026
```

[Full reproduction instructions, synthetic placement preparation and head loading](REPRODUCE.md)
