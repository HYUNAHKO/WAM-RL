#!/bin/bash
# After training finishes: evaluate final ckpt (step 15000, chosen without looking at L1-L3) in priority order.
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
RUN=$W/runs/fastwam_robofollow_full_b64_15k
CKPT=$RUN/checkpoints/weights/step_015000.pt
STATS=$RUN/dataset_stats.json
N=${N_SHARDS:-12}; GPU=${EVAL_GPU:-0}
E=$W/results/quan/eval
log(){ echo "$(date '+%m-%d %H:%M') $*" | tee -a $W/logs/pipeline.log; }
until [ -f $CKPT ] && ! tmux has-session -t wam_train 2>/dev/null; do sleep 120; done
log "ckpt ready: $CKPT ($(sha256sum $CKPT | cut -c1-16))"
run(){ # name mode levels port
  [ -f $E/$1/DONE ] && { log "skip $1 (done)"; return; }
  log "start $1 ($2, $3)"
  bash $W/scripts/run_robofollow_eval.sh $CKPT $STATS $E/$1 $2 $N $GPU $3 $4 ${N_SERVERS:-2} > $W/logs/eval_$1.log 2>&1
  $W/envs/fastwam/bin/python $W/scripts/summarize_eval.py $E/$1 >> $W/logs/pipeline.log 2>&1
  touch $E/$1/DONE; log "done $1"
}
run normal_L0L1T1   normal   L0,L1,T1 9100
$W/envs/fastwam/bin/python $W/scripts/l1_taxonomy.py $E/normal_L0L1T1 $W/results/quan/taxonomy_L1_normal.json L1 >> $W/logs/pipeline.log 2>&1
$W/envs/fastwam/bin/python $W/scripts/l1_taxonomy.py $E/normal_L0L1T1 $W/results/quan/taxonomy_T1_normal.json T1 >> $W/logs/pipeline.log 2>&1
$W/envs/fastwam/bin/python $W/scripts/make_figures.py overlay $W/figures/l1_shortcut_overlay.png $E/normal_L0L1T1 $W/results/quan/taxonomy_L1_normal.json >> $W/logs/pipeline.log 2>&1
run shuffled_L0L1   shuffled L0,L1    9120
$W/envs/fastwam/bin/python $W/scripts/make_figures.py mirage $W/figures/mirage_grid.png $E/normal_L0L1T1 $E/shuffled_L0L1 >> $W/logs/pipeline.log 2>&1
run blank_L0L1      blank    L0,L1    9140
$W/envs/fastwam/bin/python $W/scripts/make_figures.py blank $W/figures/blank_instruction.png $E/blank_L0L1 >> $W/logs/pipeline.log 2>&1
run normal_L2L3     normal   L2,L3    9160
run shuffled_L2L3   shuffled L2,L3    9180
run blank_L2L3      blank    L2,L3    9200
log "PIPELINE_DONE"
