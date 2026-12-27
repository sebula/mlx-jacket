#!/bin/bash
# run.sh OFFICIAL OURS [ROUNDS] [CARD_LAYERS dim layers]: the official MLX (rank 0, the Mac's GPU) and ours (rank 1, the card) as a cluster of
# two on this Mac, one model over both; every round must be free of nan and near the Mac alone. OFFICIAL, OURS: folders with the mlx package.
# A copy of the card's data taken too early went wrong in 13 of 24 rounds with 26 to 30 of 40 layers (dim 5120): run at least 10.
S=$(cd "$(dirname "$0")" && pwd); A=$(cd "$1" && pwd) B=$(cd "$2" && pwd); N=${3:-10}; shift 3 2>/dev/null || shift $#; [ $# = 3 ] || set -- 30 5120 40
PY=$S/../work/venv/bin/python; export CUDA_PATH=${CUDA_PATH:-$S/../work/toolkit}; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; export MLX_HOSTFILE=$T/hosts.json; bad=0
PYTHONPATH=$A $PY "$S/model.py" 0 $2 $3
for i in $(seq "$N"); do
  P=$((20000 + RANDOM % 20000)); echo "[[\"127.0.0.1:$P\"], [\"127.0.0.1:$((P+1))\"]]" > "$MLX_HOSTFILE"
  CARD=1 MLX_RANK=1 PYTHONPATH=$B perl -e 'alarm 90; exec @ARGV' $PY "$S/model.py" "$@" > "$T/1" 2>&1 & MLX_RANK=0 PYTHONPATH=$A perl -e 'alarm 90; exec @ARGV' $PY "$S/model.py" "$@" > "$T/0" 2>&1; wait
  ok=0; [ "$(cat "$T/0" "$T/1" | /usr/bin/grep -c 'first nan \[\]')" = 2 ] && [ "$(cat "$T/0" "$T/1" | /usr/bin/grep -c 'furthest from the Mac alone 0\.0')" = 2 ] && ok=1
  [ $ok = 1 ] || bad=$((bad+1)); echo "round $i: $([ $ok = 1 ] && echo ok || echo WRONG) $(/usr/bin/grep -h '^rank 0' "$T/0" | sed 's/.*prompt/prompt/; s/, tokens.*//')"
done; echo "cluster: $bad wrong"; exit $bad
