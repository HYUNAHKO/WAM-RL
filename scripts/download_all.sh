#!/bin/bash
# Disk-aware sequential downloads. Stops if lustre free space < MIN_FREE_GB.
set -e
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
HF="${HF:-hf}"          # huggingface CLI
MIN_FREE_GB=150
guard(){ f=$(df --output=avail -BG "$WAM_ROOT" | tail -1 | tr -dc 0-9); echo "[$(date +%H:%M)] free=${f}G before: $1"; [ "$f" -ge $MIN_FREE_GB ] || { echo "ABORT: free ${f}G < ${MIN_FREE_GB}G"; exit 3; }; }
export HF_HUB_ENABLE_HF_TRANSFER=0
# 1. RoboTwin assets (no background textures: protocol uses clean background)
guard robotwin_assets
cd $W/third_party/RoboTwin/assets
$HF download TianxingChen/RoboTwin2.0 --repo-type dataset embodiments.zip objects.zip --local-dir .
for z in embodiments objects; do [ -d $z ] || unzip -q $z.zip; rm -f $z.zip; done
du -sh embodiments objects
# 2. Tokenizer only from Wan2.1-T2V-1.3B; Wan2.2-TI2V-5B full
guard wan
$HF download Wan-AI/Wan2.1-T2V-1.3B --include "google/*" --local-dir $W/checkpoints/Wan-AI/Wan2.1-T2V-1.3B
$HF download Wan-AI/Wan2.2-TI2V-5B --exclude "examples/*" --exclude "assets/*" --local-dir $W/checkpoints/Wan-AI/Wan2.2-TI2V-5B
# 3. RoboFollow demos (skip preview videos), scene2 first
for s in scene2 scene1 scene3 scene4; do
  guard robofollow_$s
  $HF download AutoLab-SJTU/robofollow-data --repo-type dataset --include "$s/*" --exclude "*/video/*" --local-dir $W/data/robofollow_train
  du -sh $W/data/robofollow_train/$s
done
# 4. FAST-WAM RoboTwin ckpt for Phase 3 sanity check
guard fastwam_ckpt
$HF download yuanty/fastwam robotwin_uncond_3cam_384.pt robotwin_uncond_3cam_384_dataset_stats.json --local-dir $W/checkpoints/fastwam_release
guard done
echo ALL_DOWNLOADS_DONE
