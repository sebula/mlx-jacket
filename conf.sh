#!/bin/bash
# conf.sh BUILD_DIR METAL(ON/OFF) CUDA(ON/OFF) [more cmake options]
# ARCHS: the card generations, by default RTX 30 (86), 40 (89) and 50 (120a); one alone builds three times faster. -real is machine code (needs JACKET_LXRUN and JACKET_ROOT when it builds, no card); with
# -virtual NVIDIA's driver compiles each kernel in every program that uses it: 10 s for the first sort instead of 0.01.
cd "$(dirname "$0")"; export CUDA_PATH=$PWD/toolkit; B=$1 M=$2 C=$3; shift 3
SDK=$(cd ../../jacket-sdk && pwd); F=()
for d in deps/*-src; do n=$(basename $d -src | tr a-z A-Z); F+=("-DFETCHCONTENT_SOURCE_DIR_$n=$PWD/$d"); done
nice cmake -S src -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DMLX_BUILD_METAL=$M -DMLX_EXPORT_ALL_SYMBOLS=$M -DMLX_METALLIB_READY=$M -DMLX_BUILD_CUDA=$C -DBUILD_SHARED_LIBS=ON \
 -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_TESTS=ON -DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON "${F[@]}" -DJACKET_SDK=$SDK \
 -DCMAKE_CUDA_COMPILER=$SDK/bin/nvcc -DMLX_CUDA_ARCHITECTURES="${ARCHS:-86-real;89-real;120a-real}" -DCMAKE_CUDA_ARCHITECTURES="${ARCHS:-86-real;89-real;120a-real}" "$@"
