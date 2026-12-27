#!/bin/bash
# python.sh CUDA_BUILD METAL_BUILD METALLIB OUT: OUT/mlx, the Python package with both GPUs (put OUT on PYTHONPATH).
# METAL_BUILD is configured with -DMLX_BUILD_PYTHON_BINDINGS=ON for the Python it is for.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$1" && pwd) M=$(cd "$2" && pwd) K=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
mkdir -p "$4/mlx"; O=$(cd "$4" && pwd)
rsync -a --exclude __pycache__ "$S/work/src/python/mlx/" "$O/mlx/"
cp -c "$M"/core.cpython-*.so "$O/mlx/"
"$S/card/link.sh" "$C" "$M" "$K" "$O/mlx"
