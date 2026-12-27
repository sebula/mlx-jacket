#!/bin/bash
# [CUDA_BUILD=b-cuda2] build.sh [OUT]: apply.py, both builds, and the Python package in OUT (default work/py)
set -euo pipefail; cd "$(dirname "$0")"; export CUDA_PATH=$PWD/work/toolkit
export JACKET_ROOT="${JACKET_ROOT:-$HOME/Library/Application Support/Jacket/runtime/root}" JACKET_LXRUN="${JACKET_LXRUN:-$HOME/Library/Application Support/Jacket/runtime/lxrun}"
python3 apply.py work/src work/deps
C=${CUDA_BUILD:-b-cuda3}
for b in b-metal $C; do t=all; [ $b = $C ] && t=libmlx.dylib
  nice ninja -C work/$b $t > work/$b.log 2>&1 || { /usr/bin/grep "error:" work/$b.log | head; exit 1; }; done
./python.sh work/$C work/b-metal work/whl/x/mlx/lib/mlx.metallib "${1:-work/py}" > work/py-link.log 2>&1; echo built
