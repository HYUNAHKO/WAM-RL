#!/bin/bash
# Phase 3 sanity: released FastWAM RoboTwin ckpt, official FastWAM->RoboTwin eval path, demo_clean.
# usage: run_phase3.sh <task> <n_episodes> <gpu>
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
source $W/envs/render_env.sh
source $W/scripts/fw_env.sh
export LD_LIBRARY_PATH=$W/envs/nvdrv/lib:$LD_LIBRARY_PATH
cd $W/third_party/FastWAM
$W/envs/robotwin/bin/python -u experiments/robotwin/eval_robotwin_single.py \
  ckpt=$W/checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  EVALUATION.dataset_stats_path=$W/checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
  EVALUATION.task_name=$1 EVALUATION.task_config=demo_clean EVALUATION.eval_num_episodes=$2 \
  EVALUATION.robotwin_root=$W/third_party/RoboTwin_fastwam \
  EVALUATION.output_dir=$W/results/phase3/$1 gpu_id=$3
echo PHASE3_EXIT=$?
