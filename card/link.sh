#!/bin/bash
# link.sh CUDA_BUILD METAL_BUILD METALLIB OUT: OUT/lib with the Metal build's libmlx.dylib, its kernels, and the CUDA
# side's objects as libmlx_cuda.dylib; OUT/include with the headers for kernels compiled at run time (links).
# What it doesn't define itself (arrays, operations, streams) it takes from that libmlx.dylib (built with
# MLX_EXPORT_ALL_SYMBOLS=ON).
set -euo pipefail
export CUDA_PATH=${CUDA_PATH:-$(cd "$(dirname "$0")/../work/toolkit" && pwd)}
C=$(cd "$1" && pwd) M=$(cd "$2" && pwd) K=$(cd "$(dirname "$3")" && pwd)/$(basename "$3"); D=$(cd "$(dirname "$0")/../work/deps" && pwd)
mkdir -p "$4/lib" "$4/include"; O=$(cd "$4" && pwd); cp -c "$M/libmlx.dylib" "$O/lib/"; ln -sf "$K" "$O/lib/mlx.metallib"
ln -sfn "$D/cutlass-src/include/cute" "$O/include/cute"; ln -sfn "$D/cutlass-src/include/cutlass" "$O/include/cutlass"; ln -sfn "$D/cccl-src/include" "$O/include/cccl"
rm -rf "$O/include/standin"; cp -R "$(cd "$(dirname "$0")" && pwd)/standin" "$O/include/standin"
cmd=$(ninja -C "$C" -t commands libmlx.dylib | tail -1); cmd=${cmd#: && }; cmd=${cmd% && :}
python3 -I - "$C" "$O/lib" "$cmd" <<'P'
import shlex, subprocess, sys
c, o, cmd = sys.argv[1:]
out = []
for a in shlex.split(cmd):
    if a.endswith(".o") and "mlx/backend/cuda/" not in a and "mlx/backend/gpu/" not in a: continue
    if a == "libmlx.dylib": a = o + "/libmlx_cuda.dylib"
    if a == "@rpath/libmlx.dylib": a = "@rpath/libmlx_cuda.dylib"
    if a.endswith("libgguflib.a"): continue
    out.append(a)
out += [o + "/libmlx.dylib", "-Wl,-rpath,@loader_path"]
sys.exit(subprocess.run(out, cwd=c).returncode)
P
