#!/usr/bin/env bash
# Run the released FastWAM Optional-IDM in the modified LIBERO-Pro simulation.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WAM_ROOT="$(cd -- "$script_dir/../.." && pwd)"
cd -- "$WAM_ROOT"
if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash scripts/libero_gt/run_plate_stove.sh [--arms A B C W S P R H G KG KR J T E U V Z] [--inits 0 1 2 3 4] [--max-steps 400] [--record-predictions]'
    echo 'Set WAM_NEW_RUN_DIR to a new directory to choose the output location.'
    echo 'The default output is a new directory under runs/libero_goal/plate_on_stove.'
    exit 0
fi
for flag in "$@"; do
    case "$flag" in --out|--port) echo 'This launcher allocates its own output directory and port.' >&2; exit 2;; esac
done
model_python="${WAM_PYTHON:-$WAM_ROOT/envs/fastwam/bin/python}"
if [[ -z ${WAM_PYTHON:-} && ! -x $model_python ]]; then
    model_python="$WAM_ROOT/runs/attention_video/plate_on_stove/.venv/bin/python"
fi
sim_python="${WAM_SIM_PYTHON:-$WAM_ROOT/envs/liberopro/bin/python}"
for program in "$model_python" "$sim_python"; do
    [[ -x $program ]] || { echo "Missing Python executable: $program" >&2; exit 1; }
done
config_path="${LIBERO_CONFIG_PATH:-$WAM_ROOT/data/libero_pro/config}"
for file in "$config_path/config.yaml" "$WAM_ROOT/data/libero_pro/root/bddl_files/libero_goal_task/put_the_bowl_on_the_stove.bddl" \
    "$WAM_ROOT/data/libero_pro/root/init_files/libero_goal_task/put_the_bowl_on_the_stove.pruned_init" \
    "$WAM_ROOT/checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"; do
    [[ -s $file ]] || { echo "Missing required input: $file" >&2; exit 1; }
done
base="$WAM_ROOT/runs/libero_goal/plate_on_stove"
mkdir -p -- "$base"
if [[ -n ${WAM_NEW_RUN_DIR:-} ]]; then
    mkdir -p -- "$(dirname -- "$WAM_NEW_RUN_DIR")"
    mkdir -- "$WAM_NEW_RUN_DIR" || { echo "A new output directory is required: $WAM_NEW_RUN_DIR" >&2; exit 1; }
    out="$(cd -- "$WAM_NEW_RUN_DIR" && pwd)"
else
    out="$(mktemp -d "$base/run.XXXXXXXX")"
fi
export TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="${WAM_RUNTIME_CACHE:-$base/cache}"
mkdir -- "$TMPDIR"
echo "Writing to $out"
export DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$WAM_ROOT/checkpoints}"
(
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    export PYTHONPATH="$WAM_ROOT/scripts/sitecustom:$WAM_ROOT/third_party/FastWAM/src:$WAM_ROOT/third_party/FastWAM${PYTHONPATH:+:$PYTHONPATH}"
    exec "$model_python" -Bu "$script_dir/imag_server.py" --port 0
) > "$out/model_server.log" 2>&1 &
model_pid=$!
stop_model() {
    if kill -0 "$model_pid" 2>/dev/null; then kill "$model_pid" 2>/dev/null || true; fi
    wait "$model_pid" 2>/dev/null || true
}
trap stop_model EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
port=''
while [[ -z $port ]]; do
    if ! kill -0 "$model_pid" 2>/dev/null; then cat "$out/model_server.log" >&2; exit 1; fi
    port="$(awk '$1=="ready" && $2+0>0 {print $2; exit}' "$out/model_server.log")"
    [[ -n $port ]] || sleep 1
done
export LIBERO_CONFIG_PATH="$config_path"
export PYTHONPATH="$WAM_ROOT/third_party/LIBERO-PRO:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$base/cache/numba}"
osmesa_dir="${WAM_OSMESA_LIBRARY_DIR:-$WAM_ROOT/envs/liberopro/osmesa}"
if [[ -s $osmesa_dir/libOSMesa.so.8 && ${MUJOCO_GL:-osmesa} == osmesa ]]; then
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
    export LD_LIBRARY_PATH="$osmesa_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    sim_preload="${WAM_SIM_PRELOAD:-$osmesa_dir/libstdc++.so.6}"
    if [[ -s $sim_preload ]]; then export LD_PRELOAD="$sim_preload${LD_PRELOAD:+:$LD_PRELOAD}"; fi
else
    export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
fi
"$sim_python" -Bu "$script_dir/plate_stove_rollout.py" --port "$port" --out "$out" "$@" 2>&1 | tee "$out/rollout.log"
