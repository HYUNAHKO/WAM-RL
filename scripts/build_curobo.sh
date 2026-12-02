#!/bin/bash
set -ex
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
cd $W/third_party/RoboTwin/envs
[ -d curobo ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo
export TORCH_CUDA_ARCH_LIST="10.0" CUDA_HOME=/usr/local/cuda MAX_JOBS=8
unset PYTHONPATH LD_LIBRARY_PATH
uv pip install --python $W/envs/robotwin/bin/python -e . --no-build-isolation
$W/envs/robotwin/bin/python -c 'import curobo, torch; from curobo.wrap.reacher.motion_gen import MotionGen; print("CUROBO_OK", curobo.__file__)'
