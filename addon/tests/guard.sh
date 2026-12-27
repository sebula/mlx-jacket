#!/bin/bash
# DATA=FOLDER guard.sh LAYERS NAME: big.py with the model FOLDER/models/NAME; stopped when the Mac's own disk has under 2.5 GB (swap)
S=$(cd "$(dirname "$0")" && pwd); D=${DATA:?}; export HF_HOME=$D/hf HF_HUB_OFFLINE=1
LIMIT=${LIMIT:-600} "$S/run.sh" big.py "$D/models/$2" "$1" "$D/$2.json" > "$D/run-$1.log" 2>&1 & P=$!
low=99999; while kill -0 $P 2>/dev/null; do f=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$f" -lt $low ] && low=$f; [ "$f" -lt 2500 ] && { kill $P; echo "stopped: disk $f MB"; }; sleep 1; done
grep -v lxrun: "$D/run-$1.log"; echo "lowest free disk: $low MB"
