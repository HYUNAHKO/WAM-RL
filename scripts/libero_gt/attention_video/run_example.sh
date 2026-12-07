#!/usr/bin/env bash
# Reproduce the public LIBERO plate-on-stove prediction from the repository.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WAM_ROOT="$(cd -- "$script_dir/../../.." && pwd)"
local_run="$WAM_ROOT/runs/attention_video/plate_on_stove"
sample_dir="$local_run/samples"
case_id=libero_goal__put_the_bowl_on_the_stove__public_demo0_frame0

compare_n4=false
selected_output=""
while (( $# )); do
    case "$1" in
        --help)
            echo 'Usage: bash scripts/libero_gt/attention_video/run_example.sh [--compare-n4] [--out NEW_DIRECTORY]'
            echo 'For the Korean comparison movie, set WAM_KOREAN_FONT to a Hangul font if needed.'
            exit 0 ;;
        --compare-n4) compare_n4=true; shift ;;
        --out) (( $# >= 2 )) || { echo 'Expected a new output directory.' >&2; exit 2; }
            selected_output="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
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
if [[ -n "$selected_output" ]]; then
    if [[ -e "$selected_output" || -L "$selected_output" ]]; then
        echo "Output already exists: $selected_output" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$selected_output")"
    mkdir -- "$selected_output"
    output="$(cd -- "$selected_output" && pwd)"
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
capture_options=()
if [[ "$compare_n4" == true ]]; then
    reference="$WAM_ROOT/results/libero_gt/attention_video/plate_on_stove_attention_delta.json"
    "$render_python" -B - "$reference" "$output/coordinate.json" <<'PYTHON'
import json
from pathlib import Path
import sys
with Path(sys.argv[2]).open("x") as destination:
    json.dump(json.loads(Path(sys.argv[1]).read_text())["coordinate"], destination)
PYTHON
    capture_options=(--compare-n4 plate --coordinate "$output/coordinate.json")
fi
"$model_python" -B "$script_dir/capture.py" \
    --obs "$sample_dir/obs.npz" --table "$sample_dir/table.csv" \
    --source-metadata "$sample_dir/provenance.json" \
    --condition "$case_id" --prompt changed --seed 42 --check-forward \
    "${capture_options[@]}" --out "$output/attention.npz" 2>&1 | tee "$output/capture.log"
if [[ "$compare_n4" == true ]]; then
    font="${WAM_KOREAN_FONT:-NotoSansCJK-Regular.ttc}"
    if [[ -z "${WAM_KOREAN_FONT:-}" && -s "$XDG_CACHE_HOME/fonts/NotoSansCJK.otf" ]]; then
        font="$XDG_CACHE_HOME/fonts/NotoSansCJK.otf"
    fi
    "$render_python" -B "$script_dir/render_intervention.py" "$output/attention.npz" \
        --font "$font" --out "$output/plate_on_stove_attention_delta_4fps.mp4" \
        --metadata "$output/plate_on_stove_attention_delta.json"
    exit 0
fi
for scope in instruction prompt; do
    "$render_python" -B "$script_dir/render.py" "$output/attention.npz" \
        --view agentview --scope "$scope" --out "$output/plate_on_stove_${scope}_4fps.mp4"
done
