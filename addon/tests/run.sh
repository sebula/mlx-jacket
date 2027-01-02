#!/bin/bash
# run.sh SCRIPT [args]: a test with the official MLX (OFF) and, for the card's program, ours (MLX_JACKET_CARD)
S=$(cd "$(dirname "$0")" && pwd); W=$S/../../work; export MLX_JACKET_CARD=${MLX_JACKET_CARD:-$W/pynew} CUDA_PATH=${CUDA_PATH:-$W/toolkit}
PYTHONPATH=${OFF:-$W/off}:$S/.. exec perl -e 'alarm($ENV{LIMIT} || 100); exec @ARGV' "$W/venv/bin/python" "$S/$1" "${@:2}"
