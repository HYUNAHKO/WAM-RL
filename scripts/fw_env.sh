# source before running FastWAM code
export W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
export DIFFSYNTH_MODEL_BASE_PATH=$W/checkpoints
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
unset PYTHONPATH LD_LIBRARY_PATH
export FWPY=$W/envs/fastwam/bin/python
export LD_LIBRARY_PATH=$WAM_ROOT/envs/fastwam/lib/python3.10/site-packages/nvidia/npp/lib
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$WAM_ROOT/scripts/sitecustom
