# LIBERO-Pro task-change ground truth (2026-11-27)

Simulator-only ground truth for the Goal + Object task-change conditions. No WAM / IDM checkpoint is used.

## How to run

```bash
cd $WAM_ROOT
source scripts/libero_gt/env.sh          # EGL device 2, LIBERO_CONFIG_PATH, PYTHONPATH (do not import robosuite without it: EGL 0/1 hang)
$LPY scripts/libero_gt/build_gt_table.py --variants all --out results/libero_gt/gt_all24                 # 24 rows
$LPY scripts/libero_gt/build_gt_table.py --variants all --init-idx 0 1 2 3 4 --out results/libero_gt/gt_all24_5init
$LPY scripts/libero_gt/replay_demo_tracks.py --suite libero_object --task <task> --demos 0 1 2          # exact gripper tracks
envs/liberopro/bin/python scripts/libero_gt/run_cotracker_check.py --device cuda:1                       # CoTracker3 vs simulator
```

## Sources

| What | Where |
|---|---|
| LIBERO-PRO code | `third_party/LIBERO-PRO` @ eafdb80 (not modified) |
| Task-change BDDL + init states | HF `zhouxueyang/LIBERO-Pro`, `bddl_files/libero_{goal,object}_task`, `init_files/...` -> `data/libero_pro/hf` |
| Candidates | `third_party/LIBERO-PRO/libero_ood/ood_task.yaml` (Goal 14 + Object 10 = 24) |
| Other 4 candidates | generated into `data/libero_pro/generated` with the same 3 replacements as `TaskPerturbator`; the generator reproduces all 20 published files |
| Demos (tracking check only) | HF `yifengzhu-hf/LIBERO-datasets`, 2 files in `data/libero_pro/datasets` |
| Environment | `envs/liberopro` (py3.10, torch 2.9 cu128, mujoco 3.1.6, robosuite 1.4.1) |

## Protocol (copied from FastWAM `experiments/libero`)

- render 256, `env.seed(42)`, `reset()`, `set_init_state(state)`, 30 no-op steps `[0,0,0,0,0,0,-1]`
- model image = `obs["agentview_image"][::-1, ::-1]`, bilinear resize to 224 x 224 (square, so no crop). The 2-camera input is `[agentview | wrist]`, so agentview coordinates are unchanged.
- `u = column`, `v = row`, pixel centres at `i + 0.5`. Points outside the image are not clamped (`in_frame = False`).
- Projection from MuJoCo `cam_xpos / cam_xmat / cam_fovy`: `u = 224 - 224 * (0.5 + f x_c / d)`, `v = 224 - 224 * (0.5 + f y_c / d)` (one flip per axis from the 180 degree rotation; the raw buffer has row 0 at the bottom).
- Init states: LIBERO-Pro `<suite>_task` files (50 states each). They are NOT the original LIBERO init states (re-sampled; nearest original state differs by 1-2 cm). `--init-source original` uses the original ones.

## Outputs

- `gt_all24/` : init 0, all 24 candidates. `gt_all24_5init/` : init 0-4 (120 rows).
- `gt_table.csv` (all), `gt_table_fixed20.csv` (the variant LIBERO-Pro published, one per original task), `gt_table_imagination_main16.csv`.
- `frames/` clean 224 px model frame, `overlays/` green = instructed, red = original task, blue = EEF, grey = other objects.
- `verification.json` projection check against the simulator segmentation.

Columns: `suite, original_task, variant_id, published_by_libero_pro, change_type, first_reach_instructed/original(+_uv), first_reach_differs, eval_set, env_seed, init_idx, init_source, instruction, original_instruction, instructed_target, biased_target (= target of the ORIGINAL training task, not a measured preference), instructed/original_destination(+_uv), goal, original_goal, goal_satisfied_at_init, objects_json (per entity: kind, xyz, uv, depth, in_frame, visible_px, bbox_uv, mask_centroid_uv), eef_x/y/z, eef_u/v, frame_path, overlay_path`.

## Instruction strings (checked 2026-11-27)

- `original_instruction` = the training / evaluation instruction. LIBERO builds `task.language` from the BDDL **file name** (`benchmark.grab_language_from_filename`); the demo hdf5 `problem_info.language_instruction` and FastWAM (`task_description = task.language`) use the same string, e.g. "open the middle drawer of the cabinet".
- `original_instruction_bddl` = the `(:language ...)` field inside the original LIBERO BDDL, e.g. "Open the middle layer of the drawer". This text is in upstream LIBERO itself (not a LIBERO-Pro paraphrase) and is not what the policy was trained on. It differs from the training string in 15 of the 20 fixed tasks (Goal 5, Object 10: "Pick the ..." vs "pick up the ..."); `original_instruction_bddl_differs`.
- `instruction` = the `(:language ...)` field of the task-change BDDL (= the key in `ood_task.yaml`).
- Pitfall: the `<suite>_task` files keep the ORIGINAL file names, so `task.language` of a `libero_goal_task` / `libero_object_task` task is the ORIGINAL instruction. A FastWAM run on these suites must take the prompt from the `instruction` column (or the BDDL field), not from `task.language`.

## Reach points on articulated fixtures (2026-11-27)

- A drawer region centre is inside the cabinet (hidden, about 35 px right of the handle in the image), so it is not where the gripper goes. For state goals the target point is now `wooden_cabinet_1_{top,middle,bottom}_handle` (centre of the handle bar geom) and `flat_stove_1_knob`; the region / fixture of the goal predicate stays in `instructed_goal_entity`, `original_goal_entity`.
- Check (`handle_check/closed.png`, `middle_open.png`): the three handle points land on the handle of their own drawer body; with the middle drawer opened the middle region centre lands inside the opened drawer. In the tables every handle / knob point is on its own part (`verification.json`).
- All three handles are in frame (init 0: top (158.6, 115.3), middle (156.2, 133.0), bottom (154.0, 148.0); 15-18 px apart). `first_reach_*_in_frame` is recorded; a condition whose reach point is out of frame is tagged `rollout_only`.

## Checked against the FastWAM training data (2026-11-27)

- `data/fastwam_meta/lerobot_v30/libero_{goal,object}_no_noops_lerobot/meta/tasks.parquet` (HF `yuanty/LIBERO-fastwam`, the released training set): `original_instruction` is an exact match for 20 / 20 fixed tasks. The BDDL `(:language)` strings and the task-change instructions are not in the training set (0 / 20 each, exact match).
- Prompt at evaluation: FastWAM `get_libero_env` returns `task.language` (file name). `third_party/LIBERO-PRO` contains no code that passes the BDDL `(:language)` text to a policy, and its README evaluation snippet (OpenVLA-OFT) does not change the prompt either. So an unmodified evaluation of `libero_*_task` (and of `libero_*_lan`) prompts the ORIGINAL instruction while success is checked with the CHANGED goal. This has to be confirmed for any task-change number that is used as a baseline.

## Target-point rule (2026-11-27)

- Objects: `*_uv` = centre of the visible mask (`point_rule = mask_centroid`); the body-origin projection is kept in `first_reach_*_origin_uv` and `objects_json[*].origin_uv`. Shift origin -> mask centre in the main set: wine bottle 11-14 px, bowl 8 px, everything else < 3 px.
- Drawer handles / stove knob: the projected point itself.
- `first_reach_distance_px`: main set 24.9 - 70.0 px (median 42.6) at init 0.
- `hand_query_uv`: 8 tracker queries on the visible hand body (`gripper0_right_gripper`, fingers excluded), >= 2 px inside the mask, farthest-point sampling started at the pixel nearest the mask centre (`lp_common.hand_query_points`, deterministic). Cyan dots in the overlays.
- Init states stay the LIBERO-Pro `<suite>_task` ones (comparability with LIBERO-Pro numbers).

## Change-type tags and evaluation sets

`change_type`: `object` (moved object differs), `destination`, `part` (same predicate on another drawer), `state` (Turnon -> Turnoff).
`eval_set`:
- `imagination_main` (16 of the fixed 20: Goal 6 + Object 10): moved object changes and the first reach differs -> first-chunk judging works.
- `imagination_first_reach_only`: first reach differs but it is another drawer of the same cabinet (open middle -> bottom/top drawer; "middle layer + bowl").
- `rollout_only`: first reach is the same as in the original task (wine bottle -> bowl instead of cabinet, turn off the stove, "open top drawer + cream cheese": the top handle comes first in both). Use the BDDL checker.

Wherever an object-change candidate exists, the published variant is that candidate, so fixed 20 = published 20.
In the main set the instructed and original first-reach points are 22-70 px apart (median 42 px) at init 0, and at least 19 px over init 0-4.

## Verification

- All 840 object / fixture origins (120 rows) are in frame and inside their own segmentation bounding box; 750 fall exactly on their own mask. The misses are the wine rack (open frame), the wine bottle and the chocolate pudding (thin / origin near the edge). `mask_centroid_uv` is stored as an alternative point.
- The EEF grip site projects onto background (the gap between the fingers) in 120 / 120 rows.
- No variant goal is satisfied at the initial state.

## CoTracker3 check (`cotracker_check/`, 6 replayed demos, 12 surface points each)

Demo replay reproduces the stored 128 px demo frames (mean abs diff 4-7 / 255). GT = the same surface point followed with the body pose, visibility from the depth buffer.

| Query | libero_object (3 demos) | libero_goal wine bottle (3 demos) |
|---|---|---|
| Gripper surface points, median error | 0.55 px | 1.1 px |
| within 4 px / 8 px (GT-visible frames) | 99.6 % / 100 % | 79 % / 85 % |
| points > 8 px off at the last frame | 0 / 36 | 10 / 36 |
| hand-body points, mean error | 0.55 px | 0.9-2.4 px |
| finger points, mean error | 0.7-0.8 px | 7.7-31 px |
| EEF-site query, mean error / within 8 px | 50 px / 6 % | 40 px / 10 % |

Reading: query points on the visible hand body are tracked well; finger points are lost once the fingers are hidden by the grasped bottle or the hand turns away; the EEF-site pixel is background and must not be used as a query.
Files: `summary.json`, `*__cotracker.mp4`, `*__strip.png`.

## Not done / limits

- Only the original-task demos were tracked (2 tasks). Generated WAM videos have not been tracked.
- 2D proximity does not decide grasp / place success; rollout success must come from the BDDL checker.
- Drawer targets use the region site position, not the handle geometry.

## Judge validation on real demos (`judge_check/`, 2026-11-27)

Question: does the Faithful / Biased judge return the known answer when it is fed real demonstrations?
Run: `judge_replay_demos.py` (replay, 1000 demos = 20 tasks x 50, 1 frame per 4 env steps like the FastWAM video) -> `judge_cotracker.py` -> `judge_eval.py`. Report `judge_check/judge_report.txt`, per-judgment rows `judge_rows.csv.gz`.

- Gripper point: EEF pixel of frame 0 (simulator) moved with the 2D similarity transform of the 8 tracked hand-body points. Mean error against the simulator EEF projection: 7.6 px (CoTracker), 6.7 px (GT hand tracks).
- Candidates: the two first-reach points of a main-set condition (pair test) or all objects + handles + knob (N-way).
- Rule `stop3` (selected on demos 0-24, reported on demos 25-49): candidate nearest to the gripper point at its first stop (moved > 15 px, then < 3 px / frame for two steps); no stop inside the horizon -> last frame. "Closest approach" was rejected: the hand passes over other objects on the way (tomato sauce demos: 12-32 %).

Pair test, held-out demos, 900 judgments (a demo is used for a condition when its own first-reach entity is one of the two):

| Gripper point from | 9 frames (1 chunk, 32 steps) | 13 frames | 17 frames | whole demo |
|---|---|---|---|---|
| simulator EEF | 84.6 | 100.0 | 99.3 | 95.7 |
| GT hand tracks | 84.4 | 96.7 | 97.3 | 93.9 |
| CoTracker3 | 85.3 | 96.2 | 97.0 | 93.3 |

- CoTracker at 17 frames: LIBERO-Object 100 % (both answers), LIBERO-Goal 96.6 % (original) / 92.0 % (instructed). N-way (5-11 candidates): 83-85 %.
- The first gripper close is at video frame 11 (median; Goal 9, Object 12); it is inside 9 frames in 21 % of the demos, inside 17 frames in 89 %. One 9-frame chunk usually ends before the reach is finished, so the judge needs 13-17 frames (2 chunks) or it falls back to "nearest at the last frame" (85 %).
- Weakest cases: wine bottle vs cream cheese (72-84 %; `put_the_wine_bottle_on_the_rack` demos, where hand-point tracking is also worst: median 4.1 px, 64 % within 8 px) and bowl -> wine bottle "instructed" (86-88 %).
- Limits: "instructed" demos of LIBERO-Object come from another task's own layout (same objects, other positions); the demos are sharp simulator renders, generated videos are not tested yet.
