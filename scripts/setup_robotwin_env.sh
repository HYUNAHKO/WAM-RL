#!/bin/bash
# RoboTwin sim env. Deviation: torch 2.4.1 (upstream pin) has no sm_100 (B200) kernels -> torch 2.9.1+cu130.
set -ex
W="${WAM_ROOT:?set WAM_ROOT to the repository root}"
RT=$W/third_party/RoboTwin
uv venv -p 3.10 $W/envs/robotwin
PY=$W/envs/robotwin/bin/python
export UV_LINK_MODE=copy
uv pip install --python $PY torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu130
grep -v -E '^(torch|torchvision)' $RT/scripts/requirements.txt > $W/envs/rt_req.txt
uv pip install --python $PY -r $W/envs/rt_req.txt
uv pip install --python $PY -r $W/third_party/RoboFollow/requirements-core.txt toppra==0.6.9 pip setuptools wheel ninja
# sapien / mplib source patches from scripts/_install.sh (applied to installed site-packages, not the repo)
SP=$($PY -c "import sapien,os;print(os.path.dirname(sapien.__file__))")
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SP/wrapper/urdf_loader.py
MP=$($PY -c "import mplib,os;print(os.path.dirname(mplib.__file__))")
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MP/planner.py
echo DONE_BASE
