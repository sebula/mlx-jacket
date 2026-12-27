#!/bin/bash
# [DEVICE=card] suite.sh BUILD OUT [JOBS]: MLX's C++ tests, one process per test file (90 s each at most), JOBS at a time
cd "$(dirname "$0")"; B=$1; O=$2; J=${3:-5}; mkdir -p "$O"; rm -f "$O"/*.log; export DYLD_LIBRARY_PATH=$PWD/../../jacket-sdk/lib B O
for t in src/tests/*_tests.cpp; do basename $t; done | /usr/bin/grep -vE 'jaccl|alloc_failure|residency' | xargs -P "$J" -n1 bash -c 'f=$0; s=$(date +%s); perl -e "alarm 90; exec @ARGV" $B/tests/tests -sf="*/$f" > $O/$f.log 2>&1; r=$?; echo "$f: exit $r, $(($(date +%s)-s)) s,$(/usr/bin/grep -a "test cases" $O/$f.log | sed "s/.*test cases://; s/|[^|]*skipped//")"'
