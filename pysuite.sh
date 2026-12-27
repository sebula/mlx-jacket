#!/bin/bash
# [DEVICE=card] pysuite.sh PACKAGE OUT [JOBS] [TEST...]: MLX's Python tests, a process per file, JOBS at a time (default 2),
# then the ones that use many GB, one by one
S=$(cd "$(dirname "$0")" && pwd); P=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd); J=${3:-2}; shift 3 2>/dev/null || shift $#
export PYTHONPATH=$P:$S/card PY=$S/work/venv/bin/python O CUDA_PATH=${CUDA_PATH:-$S/work/toolkit} PYTHONDONTWRITEBYTECODE=1
[ "$DEVICE" = card ] && export ARGS="-p pytest_card"; unset DEVICE
cd "$S/work/src/python/tests"; [ $# -gt 0 ] || set -- test_*.py
BIG='test_(fast_sdpa|fft|ops|compile|blas|quantized|memory|conv|conv_transpose)\.py'
run() { xargs -P "$1" -n1 bash -c 'f=$0; s=$(date +%s); perl -e "alarm 600; exec @ARGV" $PY -m pytest -q -p no:cacheprovider $ARGS $f > $O/$f.log 2>&1; r=$?; echo "$f: exit $r, $(($(date +%s)-s)) s, $(tail -1 $O/$f.log)"'; }
printf '%s\n' "$@" | /usr/bin/grep -vE "$BIG" | run "$J"; printf '%s\n' "$@" | /usr/bin/grep -E "$BIG" | run 1
