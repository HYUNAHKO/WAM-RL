# source this before running the LIBERO-PRO GT scripts
export WAM_ROOT="${WAM_ROOT:?set WAM_ROOT to the repository root}"
unset LD_LIBRARY_PATH PYTHONPATH CUDA_VISIBLE_DEVICES DISPLAY
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}   # GPU index used for EGL rendering; machine specific
export LIBERO_CONFIG_PATH="$WAM_ROOT/data/libero_pro/config"
export PYTHONPATH="$WAM_ROOT/third_party/LIBERO-PRO:$WAM_ROOT/scripts/libero_gt"
export LPY="$WAM_ROOT/envs/liberopro/bin/python"
