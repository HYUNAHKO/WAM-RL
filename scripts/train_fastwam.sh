#!/bin/bash
# FAST-WAM fine-tune on RoboFollow (single GPU, ZeRO-1 via FastWAM's accelerate config).
# usage: train_fastwam.sh <run_name> <gpu> [hydra overrides...]
source "${WAM_ROOT:?set WAM_ROOT to the repository root}"/scripts/fw_env.sh
RUN=$1; GPU=$2; shift 2
cd $W/third_party/FastWAM
export CUDA_VISIBLE_DEVICES=$GPU PATH=$W/envs/fastwam/bin:$PATH
$W/envs/fastwam/bin/accelerate launch --config_file ${ACC_CFG:-scripts/accelerate_configs/accelerate_zero1_ds.yaml} --num_processes 1 \
  --main_process_port $((29500 + GPU)) scripts/train.py "hydra.searchpath=[file://$W/configs]" \
  task=robofollow_uncond_3cam_384_1e-4 output_dir=$W/runs/$RUN wandb.enabled=false "$@"
echo TRAIN_EXIT=$?
