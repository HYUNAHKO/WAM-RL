#!/bin/bash
# Keep only the newest *complete* trainer state (has trainer_state.json) of our own run; never touch weights/.
# If free space < 100 GB while a new state is being written, drop the older complete state early.
RUN=$WAM_ROOT/runs/fastwam_robofollow_full_b64_15k/checkpoints/state
while true; do
  free=$(df --output=avail -BG "$WAM_ROOT" | tail -1 | tr -dc 0-9)
  if [ -d "$RUN" ]; then
    done_states=$(ls -d $RUN/step_* 2>/dev/null | while read d; do [ -f $d/trainer_state.json ] && echo $d; done | sort)
    all_states=$(ls -d $RUN/step_* 2>/dev/null | sort)
    n=$(echo "$done_states" | grep -c step_)
    if [ "$n" -gt 1 ]; then
      echo "$done_states" | head -n $((n-1)) | while read d; do echo "$(date +%H:%M) prune $d"; rm -rf "$d"; done
    elif [ "$n" -eq 1 ] && [ "$free" -lt 100 ] && [ "$(echo "$all_states" | tail -1)" != "$(echo "$done_states" | tail -1)" ]; then
      d=$(echo "$done_states" | tail -1); echo "$(date +%H:%M) LOW SPACE ${free}G: early prune $d while new state is written"; rm -rf "$d"
    fi
  fi
  WD=$(dirname $RUN)/weights
  if [ "$free" -lt 50 ] && [ $(ls $WD/step_*.pt 2>/dev/null | wc -l) -gt 2 ]; then
    old=$(ls $WD/step_*.pt | sort | head -1); echo "$(date +%H:%M) LOW SPACE ${free}G: delete oldest intermediate weights $old"; rm -f "$old"
  fi
  echo "$(date +%H:%M) free=${free}G"
  sleep 60
done
