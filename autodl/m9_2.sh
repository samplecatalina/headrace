#!/usr/bin/env bash
# The serving caliber against sglang 0.5.10 on one H800 instance: genai-bench, D(1024,256),
# concurrency 1 / 32 / 256, three servers -- this engine on its reference operators, the same
# on its fused operators, and sglang -- rotated A B C, C B A, ... for ROUNDS rounds (default 5).
# Every server setting is the cluster job's (psc/m7_3_serving.sbatch, part 2): pool 335,000
# tokens, prefill chunks of 4,096, a prefill budget of 16,384, 256 running, graphs to 256, FCFS,
# and sglang on its FlashInfer attention backend. SGLANG_EXTRA_ARGS adds to sglang's flags;
# EXTRA_ARMS="sglang-default" adds sglang with its own default attention backend as a fourth
# server in each round (recorded under its own label).
#
#   bash autodl/m9_2.sh [serving] [timelines]      (default: both)
#
# Before anything runs: preflight, this engine's environment against uv.lock, sglang's and
# genai-bench's against their images' package lists (autodl/ref/), the anchor of both operator
# paths on this GPU (tests/test_fused.py). Nothing is measured if one of them fails.
# Rehearsal knobs: MODEL (0.6B), POOL, CONCURRENCY, MAX_TIME (minutes per level),
# MAX_REQUESTS, WARMUP_S, SKIP_ANCHOR=1.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
PARTS=${*:-serving timelines}
part() { [[ " $PARTS " == *" $1 "* ]]; }
OUT=${OUT:-m9_2_serving}
MODEL=${MODEL:-0.6B}
POOL=${POOL:-335000} CHUNK=${CHUNK:-4096} PREFILL_TOKENS=${PREFILL_TOKENS:-16384} RUNNING=${RUNNING:-256} GRAPH_BS=${GRAPH_BS:-256}
CONCURRENCY=${CONCURRENCY:-"1 32 256"} MAX_TIME=${MAX_TIME:-2} MAX_REQUESTS=${MAX_REQUESTS:-4096} WARMUP_S=${WARMUP_S:-30}
SGLANG_EXTRA_ARGS=${SGLANG_EXTRA_ARGS:-} EXTRA_ARMS=${EXTRA_ARMS:-}
LOG=$LOGS/m9_2_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
MODEL_DIR=$(model_dir "$MODEL") && MODEL_ID=$(model_repo "$MODEL") || { el "unknown model $MODEL"; exit 1; }
el "m9_2: $PARTS; model $MODEL ($MODEL_ID); pool $POOL; concurrency $CONCURRENCY; extra arms ${EXTRA_ARMS:-none}"
m9_preflight sglang-v0.5.10 genai-bench-0.0.5
[ -d "$MODEL_DIR" ] || { el "no weights at $MODEL_DIR (autodl/weights.sh)"; exit 1; }

if [ -z "${SKIP_ANCHOR:-}" ]; then
  el "anchor: both operator paths (tests/test_fused.py)"
  ALOG=$LOGS/m9_2_anchor.log
  ms python -m pytest -q -s -p no:cacheprovider tests/test_fused.py > "$ALOG" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$ALOG"
  if [ $rc -ne 0 ] || grep -q " skipped" "$ALOG"; then el "anchor FAILED or incomplete (exit $rc): nothing else runs"; exit 1; fi
fi

COMMON=(--max-running "$RUNNING" --cuda-graph-max-bs "$GRAPH_BS" --chunked-prefill-size "$CHUNK"
        --max-prefill-tokens "$PREFILL_TOKENS" --schedule-policy fcfs)
LOADARGS=(--tokenizer "$MODEL_DIR" --concurrency $CONCURRENCY --scenario "D(1024,256)"
          --max-time-per-run "$MAX_TIME" --max-requests-per-run "$MAX_REQUESTS" --warmup-s "$WARMUP_S")
serve() {  # serve ENGINE: one rotation slot
  local engine=$1 kind=miniserve slog=$LOGS/m9_2_server_${1}_$(date +%H%M%S).log ok=0
  el "  $engine"
  case $engine in
    miniserve) start_miniserve "$slog" --model "$MODEL" --kv-pool-tokens "$POOL" "${COMMON[@]}" && ok=1;;
    miniserve-fused) start_miniserve "$slog" --model "$MODEL" --kv-pool-tokens "$POOL" "${COMMON[@]}" --fused-ops && ok=1;;
    sglang) kind=sglang; start_sglang "$slog" --model-path "$MODEL_DIR" --served-model-name "$MODEL_ID" \
              --max-total-tokens "$POOL" "${COMMON[@]/--max-running/--max-running-requests}" \
              --attention-backend flashinfer $SGLANG_EXTRA_ARGS && ok=1;;
    sglang-default) kind=sglang; start_sglang "$slog" --model-path "$MODEL_DIR" --served-model-name "$MODEL_ID" \
              --max-total-tokens "$POOL" "${COMMON[@]/--max-running/--max-running-requests}" $SGLANG_EXTRA_ARGS && ok=1;;
  esac
  [ $ok = 1 ] || { FAILED+=("$engine"); return 0; }
  serving_run "$engine" "$kind" "$slog" "$OUT" "$LOGS/m9_2_preflight.json" "${LOADARGS[@]}" \
    || { el "    load generator failed"; FAILED+=("$engine"); }
}

if part serving; then
  stop_server
  must "conditions (GPU idle)" load python -m bench.sidecar "$LOGS/m9_2_preflight.json"
  for r in $(seq 1 "$ROUNDS"); do
    el "round $r of $ROUNDS"
    for engine in $(rotation "$r" miniserve miniserve-fused sglang $EXTRA_ARMS); do serve "$engine"; done
  done
  stop_server
fi

if part timelines; then
  # A decode step at batch 32 on both operator paths, node level (one process per arm; the
  # rows go next to the report, not into results).
  D32="--workload unique --groups 32 --per-group 1 --prefix-len 480 --suffix-len 32 --output-len 256 --rounds 1
       --max-running 32 --cuda-graph-max-bs 32 --kv-pool-tokens 65536 --results-dir $PROF --ablate fused_ops"
  for arm in fused_off fused_on; do
    step "timeline: decode at batch 32, $arm" ms nsys profile -t cuda,nvtx --cuda-graph-trace=node --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m9_2_decode32_${arm}" -f true \
      python -m bench.offline --model "$MODEL" $D32 --arms $arm --out "m9_2_decode32_${arm}_rows"
  done
fi

[ -n "$SELFSTOP" ] && selfstop m9_2_
finish
