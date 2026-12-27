#!/bin/bash
# pack.sh PACKAGE OUT [CORE]: OUT/mlx_jacket, the add-on with the card's program in it (PACKAGE: what python.sh made;
# CORE: the binding of another Python in place of its own, from core.py), without
# links, the Mac's kernels (the user's own MLX has them) and the build machine's folders
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd) P=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd)/mlx_jacket
rm -rf "${O:?}"; rsync -a --exclude __pycache__ "$S/addon/mlx_jacket" "$(dirname "$O")/"
mkdir "$O/card"; rsync -aL --exclude __pycache__ --exclude mlx.metallib --exclude '*.pyi' "$P/mlx" "$O/card/"
cp "$(find "$S/work/b-metal" -name libjaccl.dylib | head -1)" "$O/card/mlx/lib/"  # MLX's own, for several Macs over Thunderbolt
[ -z "${3:-}" ] || { rm "$O"/card/mlx/core.cpython-*.so; cp "$3" "$O/card/mlx/"; }
for f in "$O"/card/mlx/*.so "$O"/card/mlx/lib/*.dylib; do
  strip -x "$f" 2>/dev/null || true
  otool -l "$f" | awk '/cmd LC_RPATH/ { getline; getline; sub(/^ *path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print }' | sort -u | while IFS= read -r r; do
    case "$r" in @*|"/Library/Application Support/Jacket/"*) ;; *) install_name_tool -delete_rpath "$r" "$f";; esac; done
  # file names of the build machine in error texts: another beginning of the same length
  python3 - "$f" "$S/work" <<'P'
import sys
f, w = sys.argv[1], sys.argv[2].encode()
b = open(f, "rb").read(); open(f, "wb").write(b.replace(w, b"/mlx".ljust(len(w), b"/")))
P
  codesign -f -s - "$f" 2>/dev/null
done
# ready-made kernels (ready.py), the ones that this list and these sources give
K=${KERNELS:-$S/work/kernels}; python3 "$S/ready.py" --check "$P" "$K" "$O/card/mlx/kernels"
mkdir "$O/licenses"; cp "$S/LICENSE" "$O/licenses/mlx_jacket.txt"; cp "$S/work/src/LICENSE" "$O/licenses/mlx.txt"; cp "$S/work/src/ACKNOWLEDGMENTS.md" "$O/licenses/mlx-acknowledgments.md"
cp "$S/card/licenses/cccl.txt" "$O/licenses/"  # its download has none
for d in cudnn cutlass fmt gguflib json nanobind nvtx3; do f=$(ls "$S/work/deps/$d-src"/LICENSE* | head -1); cp "$f" "$O/licenses/$d.txt"; done
# All that a library asks for is in the package, the system's or Jacket's
for f in "$O"/card/mlx/*.so "$O"/card/mlx/lib/*.dylib; do
  otool -L "$f" | sed 1d | awk '{print $1}' | while IFS= read -r l; do
    case "$l" in /usr/lib/*|/System/*|@rpath/libjacket-forward.dylib) ;;
      @rpath/*) [ -f "$O/card/mlx/lib/${l#@rpath/}" ] || { echo "missing: $l in $f"; exit 1; };;
      *) echo "outside the package: $l in $f"; exit 1;; esac; done; done
! grep -rl "$S" "$O" || { echo "the build machine's folder is in the files above"; exit 1; }
