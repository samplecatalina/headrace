#!/usr/bin/env bash
# Admission and preemption against mini-sglang (commit 9a91cfa) on one H800 instance, Qwen3-0.6B:
# the same requests, as token ids, replayed through this engine (reference and fused operators,
# one process alternating them) and through mini-sglang's own offline entry point, in its own
# reference environment (autodl/ref/minisgl-9a91cfa.*). Three workloads, as on the workstation
# (the M7.2 matrix): chat (512 tokens declared out), chat128, unique (256 requests). The pool
# stays at 32,768 tokens, given explicitly: on an 80 GB card the default pool would hold every
# request and the comparison would no longer be about admission. mini-sglang's prefix cache is
# cleared before every timed run on the chat workloads.
#
# Order per workload: ours, blueprint, blueprint, ours, ... for ROUNDS processes each (default 5),
# 3 rounds inside every process; then one comparison table per operator arm.
#
#   bash autodl/m9_6.sh [WORKLOAD ...]        (default: chat chat128 unique)
# Rehearsal knobs: POOL, ROUNDS, INNER_ROUNDS (3), WARMUP_MIN_S (30), and W_<workload> to override a workload.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
WORKLOADS=${*:-chat chat128 unique}
POOL=${POOL:-32768} INNER_ROUNDS=${INNER_ROUNDS:-3} WARMUP_MIN_S=${WARMUP_MIN_S:-30}
BP=minisgl-9a91cfa
LOG=$LOGS/m9_6_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "m9_6: $WORKLOADS; pool $POOL"
m9_preflight "$BP"

OURS="--model 0.6B --max-running 256 --kv-pool-tokens $POOL --chunked-prefill-size 8192 --cuda-graph-max-bs 256
      --warmup-min-s $WARMUP_MIN_S --rounds $INNER_ROUNDS --ablate fused_ops --results-dir $RESULTS"
W_unique=${W_unique:-"--workload unique --groups 16 --per-group 16 --prefix-len 96 --suffix-len 32 --output-len 96"}
W_chat=${W_chat:-"--workload chat --groups 32 --per-group 16 --prefix-len 1024 --suffix-len 64 --output-len 512"}
W_chat128=${W_chat128:-"--workload chat --groups 32 --per-group 16 --prefix-len 1024 --suffix-len 64 --output-len 128"}
bp() { in_env "$BP" env PYTHONPATH="$REPO" python -m bench.blueprint "$@"; }

for w in $WORKLOADS; do
  wv=W_$w; [ -n "${!wv:-}" ] || { el "unknown workload $w"; FAILED+=("$w"); continue; }
  out=m9_6_bp_$w; wl=$DATA/cache/m9_6_w_$w.json; clear=""
  case $w in chat|chat128) clear="--clear-cache-each-run";; esac
  step "$w: requests as token ids" bp dump --out "$wl" ${!wv} || continue
  for r in $(seq 1 "$ROUNDS"); do
    for side in $(rotation "$r" ours blueprint); do
      if [ $side = ours ]; then
        step "$w, round $r: this engine" ms python -m bench.offline $OURS ${!wv} --out "$out"
      else
        step "$w, round $r: mini-sglang" bp run --workload "$wl" --out "$out" --rounds "$INNER_ROUNDS" \
          --kv-pool-tokens "$POOL" --warmup-min-s "$WARMUP_MIN_S" --results-dir "$RESULTS" $clear
      fi
    done
  done
  for arm in fused_off fused_on; do step "$w: table, $arm" bp table --out "$out" --arm "$arm" --results-dir "$RESULTS"; done
done

[ -n "$SELFSTOP" ] && selfstop m9_6_
finish
