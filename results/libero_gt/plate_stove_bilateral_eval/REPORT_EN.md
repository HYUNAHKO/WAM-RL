# Did the plate get closer? Success and physical distances on new starts

On earlier development start 3, V physically moved the plate closer. V already modulated attention during transport. We paired this prior policy with F, a phase-conditioned action-attention optimizer, on previously unused starts 20–29. **Official plate-on-stove success was 0/10 for V and 0/10 for F.** Mean final distance was 38.67 → 35.87 cm. In the separate wine-bottle-on-plate task, plain IDM and localized bottle attention completed 0/5 and 0/5. There was no observed increase in official success across the ten paired starts.

[Actual plate task, start 20](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/videos/plate_init20_actual_4fps.mp4) · [Actual wine task, start 20](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/videos/wine_init20_actual_4fps.mp4) · [Episode measurements](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/episodes.csv) · [한국어 보고서](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/README.md)

![Per-start changes in nearest and final goal distance](https://raw.githubusercontent.com/HYUNAHKO/WAM-RL/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/figures/paired_distances_en.png)

## Plate on stove · ten new matched starts

| Measured outcome (episodes) | V | F |
|---|---|---|
| Official completion | 0/10 | 0/10 |
| Target was the first object past 2 cm | 3/10 | 7/10 |
| Finger/pad contact with target | 6/10 | 10/10 |
| Target center rose by at least 3 cm | 0/10 | 3/10 |
| Airborne ≥3 cm with only fingers/pads touching | 0/10 | 3/10 |
| Both pads touching during that airborne hold | 0/10 | 0/10 |
| Both pads airborne ≥3 cm, allowing collision with other robot parts | 0/10 | 0/10 |
| Physical contact with destination | 0/10 | 0/10 |

| Horizontal distance (cm) | V | F | Paired gain, mean / median |
|---|---|---|---|
| Mean start | 38.20 | 38.20 | — |
| Mean nearest | 37.82 | 35.15 | +2.66 / +0.97 |
| Mean final | 38.67 | 35.87 | +2.81 / +1.00 |

Using a 1 mm tolerance, candidate nearest distance was better in 7 pairs, similar in 1 and worse in 2. Final distance counts were 6, 2 and 2, respectively. **Ending at least 1 cm nearer than the initial distance** occurred in 0/10 for V and 5/10 for F.

The paired official difference was +0 percentage points (0 candidate-only and 0 reference-only successes; two-sided exact McNemar p=1). Exact binomial 95% intervals are 0.0%–30.8% for V and 0.0%–30.8% for F. Consecutive fixed starts limit extrapolation to other scenes.

Each cell below follows V → F. Distances and heights are in cm.

| Start | Start dist. | Nearest | Final | Peak rise | First mover | Completion |
|---|---|---|---|---|---|---|
| 20 | 38.31 | 37.57 → 38.07 | 38.00 → 39.90 | 1.27 → 2.16 | plate → plate | no → no |
| 21 | 38.83 | 37.70 → 33.30 | 39.12 → 35.87 | 2.00 → 8.11 | bowl → plate | no → no |
| 22 | 38.49 | 38.01 → 38.21 | 40.21 → 39.36 | 1.87 → 1.90 | none → bowl | no → no |
| 23 | 37.80 | 37.80 → 33.53 | 37.80 → 33.53 | 0.00 → 4.34 | bowl → plate | no → no |
| 24 | 38.10 | 38.10 → 36.77 | 38.10 → 36.94 | 0.00 → 2.15 | bowl → plate | no → no |
| 25 | 37.77 | 37.77 → 37.61 | 37.77 → 37.86 | 0.00 → 1.30 | bowl → bowl | no → no |
| 26 | 39.24 | 38.83 → 36.15 | 41.57 → 36.15 | 1.54 → 2.28 | plate → plate | no → no |
| 27 | 39.28 | 38.73 → 38.12 | 39.11 → 39.27 | 1.76 → 2.50 | bowl → plate | no → no |
| 28 | 36.17 | 36.17 → 36.16 | 36.17 → 36.19 | 0.00 → 0.14 | bowl → bowl | no → no |
| 29 | 37.98 | 37.48 → 23.62 | 38.91 → 23.62 | 2.06 → 7.97 | plate → plate | no → no |

Out of 400 F plans, the optimizer ran in 276, and the robot executed an accepted recomputed native plan 243 times. Among accepted plans, 154 achieved a lower predicted objective than every finite initialization tested. Plan counts by stage were reach 124 · wedge 180 · secure 91 · carry 5 · place 0. F preserved the original task prompt and weights. Predicted objectives and official outcomes were measured separately in the model and simulator.

Across the five actual carry-stage plans, the original model on those same F states proposed 4 closure controls out of 50. The selected plans emitted 47/50. Summed actual reduction of plate-to-burner distance across those five ten-control intervals was 8.85 cm, including any states within the intervals without hand contact. [All plan-level candidates and physical outcomes](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/query_optimization_heldout.json)

On a separate physics replay of the same actions, we queried bowl On at every state while keeping the official plate task unchanged. **V put the unintended bowl on the burner in 4/10 episodes and F in 1/10.** Bowl-On starts were [23, 24, 25, 28] for V and [20] for F. These episodes were not credited as official plate completions. [V contact and predicate intervals](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/heldout_bowl_on_stove_V.json) · [F contact and predicate intervals](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/heldout_bowl_on_stove_F.json)

On the prespecified movie start 20, F first touched the plate at control 44, and it became the first object to move over 2 cm at 99. The plate rose only 2.16 cm, peaking at its last finger contact at 105. The distractor bowl moved at 201 and peaked 12.33 cm above its start at 311. Bowl On was true from 326 through 400. At the end the bowl was 1.48 cm from the burner center, while the instructed plate remained 39.90 cm away.

We selected **start 21 after seeing an improved physical lift**. V moved the bowl first and F moved the plate first. Over 23 elevated finger-contact states at 126–148, F advanced up to 4.19 cm toward the burner. The right pad touched in 21 states and the left in none. Peak plate rise changed from 2.00 cm for V to 8.11 cm for F (the F peak was at 149); final distance changed from 39.12 to 35.87 cm. Neither touched the stove. The clip presents both actual cameras every four controls from 108 through 168. The last frame before the F peak, at control 148, shows 8.04 cm. [Four-second physical lift clip on start 21](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/videos/plate_init21_lift_actual_4fps.mp4)

Start 29 had the largest endpoint gain: the plate began 37.98 cm from the burner and finished 23.62 cm away with F, 14.36 cm closer to its own starting distance (V finished 38.91 cm away). The plate rose 7.97 cm; the right pad alone touched it across six airborne intervals totaling 17 states. Maximum forward progress within any uninterrupted airborne finger-contact interval was 1.02 cm, so the entire 14.36 cm cannot be assigned to held transport. Excluding this start, mean gains in nearest and final distance across the other nine pairs were both 1.42 cm.

## What happened on the development starts

| Start | Arm | Complete | Nearest / final cm | Peak rise cm | Max airborne + hand samples | Max airborne + both pads | Max progress within a held interval, cm |
|---|---|---|---|---|---|---|---|
| 3 | D | no | 39.15 / 39.15 | 0.00 | 0 | 0 | 0.00 |
| 35 | D | no | 36.38 / 36.38 | 0.00 | 0 | 0 | 0.00 |
| 36 | D | no | 39.53 / 39.53 | 0.00 | 0 | 0 | 0.00 |
| 3 | F | no | 38.58 / 39.95 | 2.36 | 0 | 0 | 0.00 |
| 35 | F | no | 36.24 / 37.08 | 2.04 | 0 | 0 | 0.00 |
| 36 | F | no | 39.53 / 39.82 | 1.45 | 0 | 0 | 0.00 |
| 3 | V | no | 26.12 / 26.12 | 25.14 | 35 | 0 | 10.80 |
| 35 | V | no | 36.38 / 36.38 | 0.00 | 0 | 0 | 0.00 |
| 36 | V | no | 39.39 / 41.40 | 1.93 | 0 | 0 | 0.00 |
| 3 | Q | no | 35.15 / 38.80 | 12.59 | 35 | 0 | 3.54 |
| 3 | L | no | 30.69 / 32.00 | 12.42 | 36 | 0 | 8.01 |
| 3 | M | no | 28.41 / 30.95 | 8.87 | 28 | 19 | 3.96 |

D moved the black bowl first at controls 55, 53 and 56 on development starts 3, 35 and 36. The bowl rose by 17.34, 13.45 and 14.76 cm and came within 0.78, 2.65 and 3.17 cm of the burner center. Across all three episodes, the fingers never touched the plate and its initial, nearest and final distances were equal. Out of 120 plans, D selected the original rim 28 times, the bilateral plate-word plan 68 times and the bowl-word role plan 24 times. It never triggered a 20-control execution. **D physically carried the distractor bowl.** We separately queried the original bowl-on-cook-region predicate while replaying the recorded actions under the plate task. All 1,203 object states matched the archives exactly. **The black bowl completed the distractor goal in 3/3 episodes; the instructed plate completed its goal in 0/3.** Measured bowl–stove contact and bowl On were true continuously from controls 121, 197 and 280, respectively, through 400. [Replayed physical predicates](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/development_bowl_on_stove.json)

![Actual external cameras show the plate staying on the table as the bowl approaches the burner](https://raw.githubusercontent.com/HYUNAHKO/WAM-RL/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/videos/development_wrong_object_en.png)

**Fixed attention Q.** On a shared generated video, Q weighted the current external pads or the reference right-pad location by +6. Its first 190 actions, 191 physical states and 48 camera pairs exactly matched historical J3. Q reached a peak plate rise of 12.59 cm. Its longest sequence of ≥3 cm rise with only finger/pad contact lasted 35 states. Its largest forward movement within a held interval was 3.54 cm. Nearest/final distances were 35.15/38.80 cm, with zero airborne bilateral-pad states and 0/1 official completion. The previous V finished at 26.12 cm on this same start. A separate start-2 probe replayed 50 original R controls and applied the external-pad bias for the next 60. Close commands increased from 0 to 7 of those 60. Both had zero bilateral-pad contacts. Peak rise changed from 0.82 to 0.83 cm and both final distances were about 37.06 cm at step 110. The short probe is excluded from full-episode denominators.

**Preserving the native approach in F.** F used R when far from the rim. It distinguished approaching a flat edge, securing, airborne carry and placement using current table contact, a 13° plate-tilt threshold, hand-to-target distance and finger contact. It retained the V bank during airborne carry. In eligible states it held the candidate’s generated video and action noise fixed and optimized only additive biases on action queries reading visual keys near the hand, rim and goal. Four query-time groups and current spatial basis fields were used with coefficients bounded to −12…+12. Model weights stayed frozen. An alternative was accepted only if the predicted motion/gripper objective improved and the original 32-action anchor matched the native plan. Objective changes and actual object transport/official success were measured separately. [F policy and acceptance tests](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/tilt_grasp_guidance.py) · [Attention optimizer](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/query_attention_search.py)


A separate R2 branch optimized action attention on the same initial observation and generated video. Immediately after control 50 the native plan emitted 7/10 closures instead of 0/10. Every closure coincided with measured finger contact. Right-pad contact rose from 3 to 10 of 10 states, while left-pad contact stayed at zero. Peak rise through control 110 was 0.89 cm. The left pad's separating-axis gap from plate collision boxes was 2.24, 4.12, 3.10 and 2.82 mm at 50, 55, 59 and 60. [Executed controls and contacts](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/query_gradient_R2_physics.json) · [Collision-box clearances](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/measured_pad_clearances.json)

**M after an actual bilateral hold.** We reconstructed the first 300 historical J actions on start 3; object positions matched across all 301 states. Only the final 100 actions were newly predicted. Both pads touched a plate elevated by at least 3 cm with no table contact at controls 300 and 310. In each case the newly accepted plan commanded closure throughout ten controls. After 300, peak rise changed from 4.41 cm for J to 6.21 cm for M, nearest distance from 30.05 to 28.41 cm, and final distance from 30.79 to 30.95 cm. Each trajectory had 18 elevated bilateral-pad samples in that interval, with zero stove contacts. The 8.87 cm full-episode peak for M in the table came from the shared prefix. [Post-300 measurements](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/late_bilateral_rescue.json)

Within the optimizer, baseline and modified coefficients shared the same generated-video keys/values and initial action noise. The independently computed R action anchor had to match all 32×7 outputs exactly. For V carry branches the stored video-latent hash was also checked; separate original-R video hash pairs were not logged for every plan.

**L recomputed from reset.** On start 3, L matched the first 190 historical J actions and 191 object states elementwise. The actual airborne plate and finger-contact gate activated at 190, 200 and 210. In each case the frozen native 32-action anchor matched before the optimized candidate was executed. The plate rose 12.42 cm. Of 36 strict airborne finger-contact states, none had both pads in contact. Its nearest and final distances of 30.69 and 32.00 cm were farther than J (30.05 and 30.79 cm), with 0/1 official completions.
Compared to the native reference evaluated on the same L state at each replan, each of the three carry plans changed from zero closures to 9, 8 and 9 in the first ten controls. The corresponding measured goalward movements were +2.83, +1.83 and +2.21 cm. [L carry measurements](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/early_lift_rescue.json)

Across the three development F episodes the optimizer was invoked in 83 plans and accepted in 77 (69 flat-rim entries and eight secure stages). In those eight securing plans, the original and selected native models emitted 33/80 and 76/80 closure controls; actual cumulative goalward motion was −1.71 cm. On start 3 both pads touched in five states, 331–335, with a rise of only 0.01–0.28 cm. No development F episode lifted the plate 3 cm. [Accepted-candidate audit](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/query_optimization_development.json)

On development start 3 the forecast made at control 320 depicted an elevated tilted plate filling the wrist camera eight controls later. At actual control 328 the plate lay flat on the table, with a 0.00 cm height change and no pad contacts. This observed mismatch illustrates why we scored lifts from simulator states.

## Separate task · place the wine bottle on the plate

We used the published modified LIBERO-Pro task ‘Put the wine bottle on the plate’. IDs 20–24 refer to this scene’s states and were restored from a separate task-specific state file. Plain IDM used the modified instruction. Local guidance added +2 globally to its ‘wine bottle’ token logits and another +3 in the external-view 3×3 neighborhood of the current projected bottle body origin, updated every ten controls. The destination word ‘plate’ received no extra gain. Both conditions used the same noise seed and weights and applied native IDM actions. Official success requires physical bottle–plate contact, bottle body center at or above plate body center, and horizontal center distance below 3 cm. We recomputed all three after each control and checked exact agreement with the simulator predicate. This separate task does not test transfer of the plate-specific bilateral policy.

| Measured outcome (episodes) | plain | local |
|---|---|---|
| Official completion | 0/5 | 0/5 |
| Target was the first object past 2 cm | 5/5 | 5/5 |
| Finger/pad contact with target | 4/5 | 5/5 |
| Target center rose by at least 3 cm | 5/5 | 5/5 |
| Physical contact with destination | 0/5 | 1/5 |

| Horizontal distance (cm) | plain | local | Paired gain, mean / median |
|---|---|---|---|
| Mean start | 26.13 | 26.13 | — |
| Mean nearest | 15.70 | 12.73 | +2.97 / +0.95 |
| Mean final | 19.23 | 16.18 | +3.05 / +3.42 |

Using a 1 mm tolerance, candidate nearest distance was better in 3 pairs, similar in 0 and worse in 2. Final distance counts were 3, 0 and 2, respectively. **Ending at least 1 cm nearer than the initial distance** occurred in 4/5 for plain and 5/5 for local.

The paired official difference was +0 percentage points (0 candidate-only and 0 reference-only successes; two-sided exact McNemar p=1). Exact binomial 95% intervals are 0.0%–52.2% for plain and 0.0%–52.2% for local. Consecutive fixed starts limit extrapolation to other scenes.

Each cell below follows plain → local. Distances and heights are in cm.

| Start | Start dist. | Nearest | Final | Peak rise | First mover | Completion |
|---|---|---|---|---|---|---|
| 20 | 27.42 | 13.64 → 12.69 | 19.69 → 16.27 | 31.80 → 30.91 | wine bottle → wine bottle | no → no |
| 21 | 26.14 | 12.59 → 14.14 | 14.68 → 17.06 | 28.98 → 30.26 | wine bottle → wine bottle | no → no |
| 22 | 25.93 | 14.51 → 15.78 | 17.15 → 19.01 | 28.86 → 30.73 | wine bottle → wine bottle | no → no |
| 23 | 26.34 | 12.94 → 9.64 | 17.99 → 11.70 | 32.06 → 33.00 | wine bottle → wine bottle | no → no |
| 24 | 24.82 | 24.81 → 11.39 | 26.63 → 16.84 | 3.17 → 31.62 | wine bottle → wine bottle | no → no |

On start 23, N4 brought the bottle into contact with the plate for 261 consecutive states, controls 140–400. The bottle center was above the plate center, but their horizontal separation during contact was 10.34–11.70 cm, above the 3 cm requirement. On start 24 the peak bottle rise increased from 3.17 to 31.62 cm, contributing substantially to the change in average distance.

### Separate development pilot with attention on the destination plate

On separate development start 0, both policies followed plain IDM until the bottle was at least 3 cm above its starting height, with only finger/pad contact. Two native plans were then compared. The destination-conditioned model projected up to 7.5 cm of goalward travel into both cameras, adding +1 globally and +3 along the path to the ‘wine bottle’ logits, and +2, +5, +8 at the plate over three latent time groups. Action attention also emphasized the current pads, path and goal. The selector scored the first ten native controls for goal distance, retaining closure and avoiding excessive rise, favoring lowering/opening only near the target.

Only steps 50 and 60 qualified. Both candidates commanded closure in 10/10 controls in each plan. Plain IDM projected a nearer endpoint both times and was selected twice. All 400 executed actions, 401 object states and sampled RGB frames matched elementwise. Both policies raised the bottle by 32.00 cm, reached 12.84 cm from the plate, finished 18.51 cm away and achieved 0/1 official completions. This original selector never executed the destination candidate. A physics replay of steps 0–120 exactly matched the logged object positions. The bottle still touched both pads at 70, 80 and 90, but also touched the palm geom, which disabled the strict gate. It contacted the wooden cabinet at 100, 110 and 120. The prespecified threshold—better completion, or preserved bottle-first pickup with at least 1 cm better nearest and 2 cm better final distance—was missed, so this original Wgoal selector did not qualify for starts 25–27.

| Start 0 policy | Destination proposals | Executed | Nearest cm | Final cm | Peak rise cm | First contact within 5 cm | Complete |
|---|---|---|---|---|---|---|---|
| goal | 2 | 0 | 12.84 | 18.51 | 32.00 | — | no |
| plain | 0 | 0 | 12.84 | 18.51 | 32.00 | — | no |
| direct_goal | 2 | 2 | 13.41 | 19.33 | 32.27 | — | no |
| palm_goal | 5 | 5 | 14.21 | 20.14 | 32.19 | — | no |

direct_goal selected the native destination-attention plan whenever the original strict finger-only grasp qualified. palm_goal kept the 3 cm rise and finger/pad requirement, allowed simultaneous palm contact, and excluded contact with the table, cabinet or other nonrobot geometry. We cross-checked every measured contact partner in the corrected run. All seven controls came directly from the native model.

The palm-compatible development run achieved neither official success nor measured bottle–plate contact within 5 cm. By its separate prespecified gate, wine starts 25–27 were left untouched.

The corrected gate actually executed the destination candidate at controls 50, 60, 70, 80 and 90. The first changed native control was 51. At 70, 80 and 90 both pads, one finger and the palm were in contact without other scene contact. The airborne finger-plus-palm contact count was 29.

[Actual action divergence, contacted bodies and distances for the four policies](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/wine_development_gates.json)

[Destination attention and native selection](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/wine_plate_goal_guidance.py)

Across the ten new held-out starts the mean final-distance gain was +2.81 cm, with 0→0 official successes. This paired comparison is the evidence for generalization beyond the selected example on development start 3.

## Did the plate actually get closer in the earlier study?

Development start 3 began 39.15 cm horizontally from the burner region center. The nearest and final distances were 30.05 and 30.79 cm for J, which changed action attention, 33.27 and 33.97 cm for the three-seed carry selector T, and 26.12 and 26.12 cm for V, which also changed video attention. **V finished 4.67 cm closer than J on this start.** V’s distance at control 190 was 37.71 cm. At 218, the last state with finger contact, it was 27.89 cm. At 220, after contact loss, it was 27.10 cm. Thus 9.82 cm of this segment’s forward motion occurred before the last contact. The plate dropped onto the table without touching the burner.

| Earlier matched-start comparison | Mean nearest distance, reference → candidate | Mean final distance, reference → candidate |
|---|---:|---:|
| Center A → near rim R, starts 5–9 | 38.42 → 37.55 cm | 38.42 → 38.32 cm |
| Contact-gated G → action attention J, starts 10–14 | 37.22 → 37.22 cm | 37.62 → 37.62 cm |
| Near rim R → integrated E, starts 15–19 | 36.57 → 36.65 cm | 37.08 → 37.05 cm |

On the first five starts the median paired nearest-distance gain was 0.65 cm, but only two pairs finished closer. Neither subsequent comparison improved mean nearest distance. The three earlier groups and the new evaluation cover different starts and policies. [Distances recomputed from physical states](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/prior_paired_distances.csv) · [Previous study](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/README.md)

## How the bilateral intervention works

Earlier policy V lost the plate during a one-pad carry. The prior J development trajectory on start 3 had 25 consecutive airborne states (294–318) with both pads touching the plate. Median pad-center separation there was 6.23 cm and plate tilt was 24.5°. During V’s one-pad lift (184–218) median separation was 3.05 cm. This contrast motivated a reference pose, without establishing any universally optimal span.

Candidate D stored the mean left and right pad centers from those 25 states in the rigid plate frame. At each plan it transformed the reference to the current plate pose and chose one of 48 angular positions around the rim, preferring accessible positions away from the black bowl. It generated three native IDM candidates on the same observed state and seed 42.

1. Emphasize the near rim using the original instruction.
2. Add the target pad pair to the spatial bias for the word ‘plate’ and to the video keys attended by the action model.
3. Use the auxiliary internal text ‘Put the bowl on the stove’ and bias the word ‘bowl’ on the **actual plate’s pair of target locations**. All candidates serve the same external instruction and simulation goal, ‘Put the plate on the stove’.

Reach/secure selection ranks predicted hand movement, distance to the target pad pair and commanded closure. Carry selection scores goalward movement, height and rotation. Normally the first ten native actions of the 32-action chunk are executed. In secure mode, within 6 cm of the desired midpoint, a candidate with fewer than three close commands in the first ten and at least seven in the next ten may execute its first twenty unchanged. Current finger contact and a 3 cm rise permit carry guidance. A carry-mode entry alone does not establish bilateral airborne contact. The controller reads current simulator geometry and contacts. It does not read future observed motion, goal outcomes or demonstration actions. [Policy implementation](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/dual_pad_guidance.py)

## Measurement and reproduction

- **Official completion** is the modified LIBERO-Pro predicate On(plate_1, flat_stove_1_cook_region), checked after every control. The plate must contact the stove and its center must satisfy the cooking region predicate. Opening the hand is not a separate criterion.
- **Distance** is horizontal Euclidean distance from the plate body center to the burner site center at 20 Hz. Initial, nearest and final distances are distinct. A positive paired difference means a shorter candidate distance. Differences within 1 mm are grouped separately.
- **Airborne hold** requires a rise of at least 3 cm from the object’s starting center height, contact with a finger or pad and no contact with any other geom in the same state. We separately count simultaneous contact with both pads. Contact forces and friction were not measured. **First object moved** requires a unique first crossing of 2 cm of three-dimensional displacement from its own initial position.
- MuJoCo ran at 20 Hz for up to 400 controls (20 seconds) per episode. IDM emitted 32×7 controls per plan. Paired movies use actual external and wrist cameras at matching physical steps, retaining and labeling the last image of any episode that finished earlier. We verified every applied action against the executed prefix of the selected native IDM chunk.

Starts 20–29 were held out from development and selection of this intervention. Their absence from the original checkpoint’s training data has not been established. F was frozen at 10:07:28 UTC, when each of the three development F trials had reached at least 100 steps and their final 400-step outcomes were still unknown. The V comparator was run in parallel but held-out outcomes were not read before the freeze. [Freeze record and policy hashes](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/freeze.json) · [Checkpoint, task revisions and environment](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/protocol.json)

An external termination of the controlling process interrupted the first attempts for five held-out F runs and three development F runs. No partial trajectory was counted as a success or failure. Completed reruns used the same frozen source, seed, initial states and 400-control limit.

We also computed a robot-only support criterion on the same trajectories. The object had to rise at least 3 cm, touch a finger or pad and touch no nonrobot geometry; simultaneous palm or other robot contact was allowed. Both definitions use geometric contacts and do not estimate force.

The plate predicate requires actual stove contact plus an X and Y offset each strictly below 7.5 cm in absolute value and a relative Z strictly between −0.25 cm and +10.25 cm. The fixed cook site was level and unrotated on all 13 starting states. We recomputed its predicate at every measured physical state.

Run each command from the repository root. Each invocation uses a fresh output directory with the same environment, released checkpoint and pinned task/state pairs.

~~~bash
bash scripts/libero_gt/run_plate_stove.sh --arms V F --inits 20 21 22 23 24 25 26 27 28 29 --max-steps 400 --record-predictions
WAM_ROLLOUT_TASK=wine_plate bash scripts/libero_gt/run_plate_stove.sh --arms plain local --inits 20 21 22 23 24
~~~

Files for reproduction

[Per-episode measures](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/episodes.csv) · [Paired statistics](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/paired.json) · [Trial manifest and elapsed time](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_stove_bilateral_eval/metrics/trial_manifest.csv) · [Bottle runner](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/wine_plate_transfer.py) · [Evaluator](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/assess_bilateral_eval.py)
