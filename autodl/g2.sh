#!/usr/bin/env bash
# The measurement matrix (g2_cells.tsv), one process per cell, each cell a step: a failed
# cell is reported and the rest still run.
#
#   bash autodl/g2.sh [CELL ...]          default: every cell, in table order
#
# Environment: MODEL (DR-Tulu-8B), DRAFT (0.6B), TRACE (the recorded agent trace),
# CHAT_TRACE, CHAT_AGENTS and CHAT_TRAJ (the chat control: conversations in flight and in
# total, chosen so that its pressure and prompt tokens match the agent cells: for the recorded trace,
# 422 chat conversations carry the prompt tokens of the 40 measured agent trajectories and 119 in flight
# give the pressure of 16 agents), P_FULL
# (160000), RESULTS (results/h800), GPU (H800), ATTN_WS_MB (512: FlashInfer's scratch buffer in
# MiB, passed to every cell; an 8B model overflows the 128 MiB default in the speculative cells).
# Scaling for a rehearsal on a smaller GPU: POOL_SCALE multiplies every pool, POOL_CAP caps
# it, TRAJ caps the trajectories of a cell, ROUNDS replaces the rounds, MAX_CONTEXT drops
# trajectories with a call larger than that, WARMUP_MIN_S shortens the warm-up.
# WARMUP_MAX_S (300) bounds each cell's warm-up. A trace warm-up pass replays whole
# trajectories, and the per-pass settling rule compares two passes of the same arm, so a
# two-arm cell needs three passes: bench/offline.py's own 90 s is sized for short workloads.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
cd "$REPO"
export MODEL=${MODEL:-DR-Tulu-8B} DRAFT=${DRAFT:-0.6B} GPU=${GPU:-H800} P_FULL=${P_FULL:-160000} ATTN_WS_MB=${ATTN_WS_MB:-512}
export TRACE=${TRACE:-$DATA/traces/recorded.trace.jsonl} CHAT_TRACE=${CHAT_TRACE:-$DATA/traces/chat.trace.jsonl}
export CHAT_AGENTS=${CHAT_AGENTS:-119} CHAT_TRAJ=${CHAT_TRAJ:-422}
RESULTS=${RESULTS:-results/h800} LOGS=${LOGS:-$DATA/logs} CELLS=${CELLS:-$HERE/g2_cells.tsv}
POOL_SCALE=${POOL_SCALE:-1} POOL_CAP=${POOL_CAP:-} TRAJ=${TRAJ:-} ROUNDS=${ROUNDS:-} MAX_CONTEXT=${MAX_CONTEXT:-} WARMUP_MIN_S=${WARMUP_MIN_S:-}
WARMUP_MAX_S=${WARMUP_MAX_S:-300}
mkdir -p "$LOGS" "$RESULTS"
LOG=$LOGS/g2_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "g2: commit $(git rev-parse --short HEAD), model $MODEL, draft $DRAFT, trace $TRACE, chat $CHAT_TRACE x$CHAT_AGENTS/$CHAT_TRAJ, results $RESULTS, image ${MINISERVE_IMAGE_ID:-unset}"
for f in "$TRACE" "$CHAT_TRACE"; do [ -f "$f" ] && el "  $(sha256sum "$f" | cut -c1-16) $f"; done

# Expand one table line into the arguments of bench/offline.py, with the rehearsal scaling.
cell_args() {
  local raw=$1 a=() out=() i v
  eval "a=($raw)"   # the table is ours; this expands its ${VAR}s
  for ((i = 0; i < ${#a[@]}; i++)); do
    v=${a[i]}
    case $v in
      --kv-pool-tokens) v=$(awk -v x="${a[i+1]}" -v s="$POOL_SCALE" -v c="$POOL_CAP" 'BEGIN { v = int(x * s / 16) * 16; if (c != "" && v > c + 0) v = c + 0; print v }')
                        out+=(--kv-pool-tokens "$v"); i=$((i + 1));;
      --trajectories) v=${a[i+1]}; [ -n "$TRAJ" ] && [ "$TRAJ" -lt "$v" ] && v=$TRAJ; out+=(--trajectories "$v"); i=$((i + 1));;
      --rounds) out+=(--rounds "${ROUNDS:-${a[i+1]}}"); i=$((i + 1));;
      *) out+=("$v");;
    esac
  done
  if [ -n "$TRAJ" ] && [[ " ${out[*]} " == *" --workload trace "* ]] && [[ " ${out[*]} " != *" --trajectories "* ]]; then out+=(--trajectories "$TRAJ"); fi
  if [ -n "$MAX_CONTEXT" ] && [[ " ${out[*]} " == *" --workload trace "* ]]; then out+=(--max-context "$MAX_CONTEXT"); fi
  [ -n "$WARMUP_MIN_S" ] && out+=(--warmup-min-s "$WARMUP_MIN_S")
  out+=(--warmup-max-s "$WARMUP_MAX_S")
  printf '%q ' "${out[@]}"
}

run_cell() {
  local name=$1 out=$2 args=$3
  eval "python -m bench.offline --model \"$MODEL\" --results-dir \"$RESULTS\" --attn-workspace-mb \"$ATTN_WS_MB\" --out \"$out\" $args"
}

must "preflight" bash autodl/preflight.sh --gpu "$GPU"
want=" $* "
n=0
while IFS=$'\t' read -r cell out raw; do
  [ -z "$cell" ] || [ "${cell:0:1}" = "#" ] && continue
  [ $# -gt 0 ] && [[ "$want" != *" $cell "* ]] && continue
  args=$(cell_args "$raw") || { FAILED+=("$cell (arguments)"); continue; }
  el "cell $cell -> $out: $args"
  step "cell $cell" run_cell "$cell" "$out" "$args"
  n=$((n + 1))
done < "$CELLS"
el "$n cell(s) run"
finish
