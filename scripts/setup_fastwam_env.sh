#!/bin/bash
set -ex
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
export UV_LINK_MODE=copy
uv venv -p 3.10 $W/envs/fastwam
PY=$W/envs/fastwam/bin/python
uv pip install --python $PY torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $PY -e $W/third_party/FastWAM --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
$PY -c "import torch, fastwam; print(torch.__version__, torch.cuda.get_arch_list())"
echo DONE_FASTWAM_ENV
