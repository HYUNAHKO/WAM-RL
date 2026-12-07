#!/usr/bin/env bash
# Reproduce the public LIBERO plate-on-stove prediction from the repository.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WAM_ROOT="$(cd -- "$script_dir/../../.." && pwd)"
local_run="$WAM_ROOT/runs/attention_video/plate_on_stove"
sample_dir="$local_run/samples"
case_id=libero_goal__put_the_bowl_on_the_stove__public_demo0_frame0

if [[ "${1:-}" == "--help" ]]; then
    echo 'Usage: bash scripts/libero_gt/attention_video/run_example.sh [--out NEW_DIRECTORY]'
    echo 'Model runtime: WAM_PYTHON or repo-local environment. CPU renderer: WAM_RENDER_PYTHON or python3.'
    exit 0
fi
if (( $# != 0 )) && [[ $# -ne 2 || "$1" != "--out" ]]; then
    echo 'Expected optional --out NEW_DIRECTORY' >&2
    exit 2
fi
if [[ -n "${WAM_PYTHON:-}" ]]; then
    model_python="$WAM_PYTHON"
elif [[ -x "$WAM_ROOT/envs/fastwam/bin/python" ]]; then
    model_python="$WAM_ROOT/envs/fastwam/bin/python"
else
    model_python="$local_run/.venv/bin/python"
fi
render_python="${WAM_RENDER_PYTHON:-python3}"
if ! command -v "$model_python" >/dev/null || ! command -v "$render_python" >/dev/null; then
    echo 'Set WAM_PYTHON and WAM_RENDER_PYTHON to the configured model and CPU Python executables.' >&2
    exit 1
fi
policy="$WAM_ROOT/checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"
if [[ ! -s "$policy" || ! -s "${policy%.pt}_dataset_stats.json" ]]; then
    echo "Stage the released checkpoint and dataset statistics under $WAM_ROOT/checkpoints/fastwam_release/." >&2
    exit 1
fi
if [[ ! -d "$WAM_ROOT/third_party/FastWAM/src/fastwam" ]]; then
    echo 'Stage the FastWAM source at the revision listed in the repository README.' >&2
    exit 1
fi
if (( $# )); then
    if [[ -e "$2" || -L "$2" ]]; then
        echo "Output already exists: $2" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$2")"
    mkdir -- "$2"
    output="$(cd -- "$2" && pwd)"
else
    mkdir -p -- "$local_run"
    output="$(mktemp -d "$local_run/run.XXXXXXXX")"
fi
echo "Writing to $output"
export TMPDIR="$output/tmp"
mkdir -- "$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export DIFFSYNTH_SKIP_DOWNLOAD=true
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$WAM_ROOT/checkpoints}"
export PYTHONPATH="$WAM_ROOT/scripts/sitecustom:$WAM_ROOT/third_party/FastWAM/src:$WAM_ROOT/third_party/FastWAM${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export XDG_CACHE_HOME="${WAM_RUNTIME_CACHE:-$local_run/cache}"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"

# Keep an incomplete shared sample untouched. Each run can recover using a fresh
# directory; a concurrent preparation cannot leave this run with half a sample.
if [[ ! -s "$sample_dir/obs.npz" || ! -s "$sample_dir/table.csv" || ! -s "$sample_dir/provenance.json" ]]; then
    sample_dir="$output/sample"
    "$render_python" -B "$script_dir/prepare_public_sample.py" --out "$sample_dir"
fi
"$model_python" -B "$script_dir/capture.py" \
    --obs "$sample_dir/obs.npz" --table "$sample_dir/table.csv" \
    --source-metadata "$sample_dir/provenance.json" \
    --condition "$case_id" --prompt changed --seed 42 --check-forward \
    --out "$output/attention.npz" 2>&1 | tee "$output/capture.log"
for scope in instruction prompt; do
    "$render_python" -B "$script_dir/render.py" "$output/attention.npz" \
        --view agentview --scope "$scope" --out "$output/plate_on_stove_${scope}_4fps.mp4"
done
