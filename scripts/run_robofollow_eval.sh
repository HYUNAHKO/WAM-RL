#!/bin/bash
# Parallel RoboFollow eval of a FAST-WAM ckpt: M shared model servers (scripts/serve_shared.py), N sim workers
# (one per shard); sim i talks to server i % M.
# usage: run_robofollow_eval.sh <ckpt> <dataset_stats> <out_dir> <lang_mode> <n_shards> <gpu> [levels] [base_port] [n_servers]
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
CKPT=$1; STATS=$2; OUT=$3; MODE=$4; N=$5; GPU=$6; LEVELS=${7:-L0,L1,L2,L3}; BASE=${8:-9100}; M=${9:-2}
MAP=""; [ "$MODE" = shuffled ] && MAP="--lang-map $W/configs/instruction_map_shuffled_scene2.json"
mkdir -p $OUT/logs
SERVERS=""
for j in $(seq 0 $((M-1))); do
  P=$((BASE+j))
  KW="{\"ckpt\": \"$CKPT\", \"dataset_stats\": \"$STATS\", \"log_dir\": \"$OUT/policy_calls/server$j\"}"
  if [ -n "$FACTORY" ]; then   # test mode: plain robofollow.serve with a toy factory (one client per server)
    CMD="-m robofollow.serve --factory $FACTORY --port $P --kwargs ${FACTORY_KWARGS:-{\}}"
  fi
  ( source $W/scripts/fw_env.sh
    export PYTHONPATH=$PYTHONPATH:$W/third_party/RoboTwin:$W/scripts CUDA_VISIBLE_DEVICES=$GPU
    cd $W/third_party/RoboTwin
    if [ -n "$FACTORY" ]; then exec $W/envs/fastwam/bin/python -u -m robofollow.serve --factory $FACTORY --port $P --kwargs "${FACTORY_KWARGS:-{\}}"
    else exec $W/envs/fastwam/bin/python -u $W/scripts/serve_shared.py --port $P --kwargs "$KW"; fi ) > $OUT/logs/server$j.log 2>&1 &
  SERVERS="$SERVERS $!"
done
for j in $(seq 0 $((M-1))); do until grep -q "Policy server" $OUT/logs/server$j.log; do sleep 10; grep -q Traceback $OUT/logs/server$j.log && { echo "server $j failed"; kill $SERVERS; exit 1; }; done; done
echo "servers up $(date)"
SIMS=""
for i in $(seq 0 $((N-1))); do
  ( source $W/envs/render_env.sh; cd $W
    exec $W/envs/robotwin/bin/python -W ignore scripts/eval_robofollow.py --scene scene2 --levels $LEVELS --port $((BASE + i % M)) \
      --shard $i --num-shards $N --gpu $GPU --lang-mode $MODE $MAP --video --output $OUT/shard$i ) > $OUT/logs/sim$i.log 2>&1 &
  SIMS="$SIMS $!"
done
wait $SIMS
echo "sims done $(date)"
kill $SERVERS 2>/dev/null
echo EVAL_DONE
