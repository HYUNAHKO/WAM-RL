#!/bin/bash
source "${WAM_ROOT:?set WAM_ROOT to the repository root}"/scripts/fw_env.sh
cd $W/third_party/FastWAM
CUDA_VISIBLE_DEVICES=0 $FWPY -u scripts/preprocess_action_dit_backbone.py --model-config $W/configs/model_fastwam_localpth.yaml --output $W/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt --device cuda --dtype bfloat16
echo BACKBONE_EXIT=$?
