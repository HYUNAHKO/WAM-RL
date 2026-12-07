# Reproduce the placement experiments

Run these commands at the repository root with the matching FastWAM model and LIBERO-Pro simulator environments. The launcher's default model and simulator interpreters are `envs/fastwam/bin/python` and `envs/liberopro/bin/python`. Override either with `WAM_PYTHON` or `WAM_SIM_PYTHON`. Set `WAM_PYTHON=runs/attention_video/plate_on_stove/.venv/bin/python` when using the study's existing model environment. Each simulation launch creates a separate output directory under `runs/libero_goal`, or accepts a new directory in `WAM_NEW_RUN_DIR`.

## Models and task assets

Use FastWAM source revision `7faa71108368fbb3b6885649f112af607427a2d4` and Hugging Face release revision `8eaceeb24c3cc92ff2a9c9a9d266a4941b836705`. Put the released checkpoint and matching `_dataset_stats.json` in `checkpoints/fastwam_release`. The launcher expects the Wan VAE, text encoder and tokenizer in the configured offline model cache. The original actor uses released sigma shift 5.0. The Optional-IDM comparison applies the released override 1.0 to both video and action denoising.

| Release | Weight file | SHA-256 |
| --- | --- | --- |
| Original FastWAM | libero_uncond_2cam224.pt | 1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579 |
| FastWAMOptionalIDM | libero_optional_idm_2cam224.pt | 26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4 |

Prepare the task variants once in an existing LIBERO-Pro installation. This verifies file digests and fetches missing variant descriptions, initial states and floor-basket assets. The asset manifest contains the exact revisions and sizes.

```bash
python -B scripts/libero_gt/prepare_placement_tasks.py \
  --task-assets data/placement_tasks --sim-root third_party/LIBERO-PRO
```

## Run actual episodes

These commands use simulator observations and the official task predicate. Each model call predicts 32 actions. The simulator executes the first 10, observes again and stops at success or 400 controls.

```bash
WAM_MODEL_KIND=original bash scripts/libero_gt/run_plate_stove.sh --arms BASE BPP --inits 30 31 32 33 34
WAM_MODEL_KIND=optional-idm bash scripts/libero_gt/run_plate_stove.sh --arms IDM PP --inits 30 31 32 33 34
```

For another object or layout, run the collector with a key from `scripts/libero_gt/placement_task_assets.json`. It records the task identity, goal, initial observation and simulator state, per-decision model input, source predictions, executed controls, contacts and physical camera frames. The untouched original checkpoint is selected by `WAM_MODEL_KIND=original`. Training-free paper refinement on Optional-IDM uses `WAM_MODEL_KIND=optional-idm` and `--policy PP`.

```bash
WAM_MODEL_KIND=original WAM_ROLLOUT_TASK=placement bash scripts/libero_gt/run_plate_stove.sh \
  --task-assets data/placement_tasks --variant soup-identity --policy native --split train --inits 0 --seeds 42 7
```

The controlled 9.01 cm test starts from the same official BDDL and moves only the target's initial x/y coordinates. Run the preparation script with the simulator interpreter after applying the LIBERO-Pro environment configuration. The generated manifest checks positions, yaw, surrounding objects, initial contacts and the official goal for every selected initial state.

```bash
task_name=pick_up_the_cream_cheese_and_place_it_in_the_basket
asset_dir=data/placement_tasks
export WAM_ROOT="$PWD" LIBERO_CONFIG_PATH="$PWD/data/libero_pro/config"
export PYTHONPATH="$PWD/third_party/LIBERO-PRO:$PWD/scripts/libero_gt${PYTHONPATH:+:$PYTHONPATH}"
envs/liberopro/bin/python -B scripts/libero_gt/prepare_controlled_placement_shift.py \
  --bddl "$asset_dir/bddl_files/libero_object_task/$task_name.bddl" \
  --states "$asset_dir/init_files/libero_object_task/$task_name.pruned_init" \
  --source-config "$asset_dir/bddl_files/07_initial_pose_position_angle/bddl/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl" \
  --out runs/placement_shift_9cm --fraction 0.5 --inits 9 10 11
for policy in native PP; do
  WAM_MODEL_KIND=optional-idm WAM_ROLLOUT_TASK=placement bash scripts/libero_gt/run_plate_stove.sh \
    --bddl "$asset_dir/bddl_files/libero_object_task/$task_name.bddl" \
    --states runs/placement_shift_9cm/initial_states.pruned_init --scene floor_basket \
    --original-target cream_cheese_1 --variant soup-half-shift --split test \
    --policy "$policy" --inits 9 10 11 --seeds 42
done
```

## Train and evaluate the small output head

The repository includes the exact common-observation tensor and pair manifest for the first pilot. On a compatible GPU this example freezes original FastWAM and updates only its 7,175 output projection weights and biases. The output directory must be new. The initial native reference and its 7D action normalizer stay fixed.

```bash
"${WAM_PYTHON:-envs/fastwam/bin/python}" -B scripts/libero_gt/train_original_preference_head.py \
  results/libero_gt/plate_stove_video_refinement/preference_examples runs/first_preference_head \
  --steps 1 --beta 0.1 --lr 0.0001 --seed 2026
WAM_MODEL_KIND=original WAM_ROLLOUT_TASK=placement WAM_ACTION_HEAD="$PWD/runs/first_preference_head/original_action_head.pt" \
  bash scripts/libero_gt/run_plate_stove.sh --task-assets data/placement_tasks \
  --variant cheese-position --policy head_trained --split test --inits 6 7 8 --seeds 42
```

Use `--policy head_reference` to select the saved pristine projection loaded on the same service. For an additional head, set `WAM_SECONDARY_ACTION_HEAD` and choose `--policy head_multi`. The five-pair independent training run uses `--one-pass --steps 5` on the frozen five-row export. Trial-level results, the study's registrations and its physics replay checks accompany the [Korean report](README.md).
