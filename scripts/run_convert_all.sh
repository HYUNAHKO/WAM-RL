#!/bin/bash
# wait for scene4 download, then convert all 4 scenes (3,750 episodes) into one FastWAM LeRobot dataset
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
until grep -qE "free=.*before: fastwam_ckpt|ALL_DOWNLOADS_DONE|ABORT" $W/logs/download_all.log; do sleep 30; done
grep -q ABORT $W/logs/download_all.log && { echo "download aborted"; exit 1; }
cd $W/third_party/RoboTwin
$W/envs/fastwam/bin/python $W/scripts/robofollow_to_fastwam_lerobot.py --input $W/data/robofollow_train --output $W/data/robofollow_fastwam --scenes scene1,scene2,scene3,scene4
echo CONVERT_DONE
