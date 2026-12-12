#!/usr/bin/env bash
# The feature ablations while serving on one H800 instance, with pools near the full pool and
# batches past 256.
#
#   http       genai-bench, D(1024,256), concurrency 256 / 512 / 1024 (2 minutes each, the first
#              30 s discarded, at most 16,384 requests), one server per arm, Qwen3-0.6B then
#              Qwen3-8B: decode CUDA Graphs on / off, overlap scheduling on / off, chunked prefill
#              2048 / off. Each pair runs ROUNDS rounds (default 5), on and off alternating (on off,
#              off on, ...). Every arm: reference operators, 1,024 running, prefill budget 8,192,
#              FCFS; graphs to 512 and chunks of 2,048 unless the arm turns them off; the 8B model
#              with a 512 MiB attention workspace. Each model's pool comes from the calibration
#              (plan m10_3: 0.99 of the full pool of the graphs-on build, the smallest of the
#              three builds, so every arm of that model fits the same pool).
#   timelines  nsys timelines of the engine-level overlap pair (bench.offline --ablate overlap),
#              Qwen3-0.6B at cap 512 with graphs to 512, 2,048 unique prompts of 480 + 32 tokens,
#              256 out, the same pool; one process per arm, OS runtime calls traced so the host
#              side of a step shows. Read for shape, not magnitude: the rows go next to the
#              reports in PROF, not into RESULTS.
#
#   bash autodl/m10_3.sh [http] [timelines]      (default: both)
#
# Before anything is measured, in this boot: the correctness anchors -- the batched engine on the
# reference operators (tests/test_engine.py) and the speculative case of the fused path on the 8B
# target (tests/test_fused.py); either failing stops the script with a non-zero exit.
# REHEARSAL=1: no anchors, one round per pair, concurrency 32 and 1,024 (the measurement's highest
# level) for 1 minute each (5 s discarded, at most 2,048 requests), failing on any failed request;
# timelines at cap 32 with 64 prompts and 32 tokens out. DRY=1 expands without
# running (autodl/m10_lib.sh). Every file written to RESULTS and PROF is named m10_3_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-http timelines}
part() { [[ " $PARTS " == *" $1 "* ]]; }
MODELS="0.6B 8B" PAIRS="graph overlap chunked"
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CONCURRENCY=(32 1024) MAX_TIME=1 MAX_REQUESTS=2048 WARMUP_S=5
  TL_CAP=32 TL_GROUPS=64 TL_OUT=32
else
  CONCURRENCY=(256 512 1024) MAX_TIME=2 MAX_REQUESTS=16384 WARMUP_S=30
  TL_CAP=512 TL_GROUPS=2048 TL_OUT=256
fi
LOG=$LOGS/m10_3_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do case $p in http|timelines) ;; *) el "unknown part $p (http, timelines)"; exit 2;; esac; done
el "m10_3: $PARTS; models $MODELS; pairs $PAIRS; rounds $ROUNDS; concurrency ${CONCURRENCY[*]}${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight genai-bench-0.0.5
must "workload parameters (plan m10_3)" plan m10_3

# anchor NAME ENV... -- PYTEST_ARGS...: a pytest run that must pass with nothing skipped.
anchor() {
  local name=$1; shift
  local envs=() alog=$LOGS/m10_3_anchor_$name.log rc
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  if [ -n "$DRY" ]; then ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@"; return 0; fi
  ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then
  must "anchor: batched engine, reference operators" anchor engine -- tests/test_engine.py
  must "anchor: fused speculative case, 8B target" anchor fused_8b MINISERVE_SPEC_ANCHOR_TARGET=8B -- \
    tests/test_fused.py::test_speculation_matches_the_reference
fi

tag_of() { case $1 in 0.6B) echo 06b;; 8B) echo 8b;; esac; }
pool_of() { case $1 in 0.6B) echo "$POOL3_06B";; 8B) echo "$POOL3_8B";; esac; }
arm_flags() {  # arm_flags ARM: the server flags of one arm, into ARM_FLAGS
  case $1 in
    graph_on|overlap_on|chunk_2048) ARM_FLAGS=(--cuda-graph-max-bs 512 --chunked-prefill-size 2048);;
    graph_off) ARM_FLAGS=(--disable-cuda-graph --chunked-prefill-size 2048);;
    overlap_off) ARM_FLAGS=(--cuda-graph-max-bs 512 --chunked-prefill-size 2048 --disable-overlap);;
    chunk_off) ARM_FLAGS=(--cuda-graph-max-bs 512 --chunked-prefill-size 0);;
  esac
}
http_arm() {  # http_arm LABEL OUT: one server of the current model (BASE, LOADARGS, TAG), one load
  local slog
  slog=$LOGS/m10_3_server_${TAG}_${1}_$(date +%H%M%S).log
  el "  $TAG $1"
  arm_flags "$1"
  start_miniserve "$slog" "${BASE[@]}" "${ARM_FLAGS[@]}" || { FAILED+=("$TAG $1"); return 0; }
  serving_run "$1" miniserve "$slog" "$2" "$LOGS/m10_3_preflight_$TAG.json" "${LOADARGS[@]}" \
    || { el "    load generator failed"; FAILED+=("$TAG $1"); }
}

if part http; then
  for model in $MODELS; do
    TAG=$(tag_of "$model")
    md=$(model_dir "$model") || { el "no snapshot for $model"; FAILED+=("$TAG model"); continue; }
    BASE=(--model "$model" --kv-pool-tokens "$(pool_of "$model")" --max-prefill-tokens 8192 --schedule-policy fcfs --max-running 1024)
    [ "$model" = 8B ] && BASE+=(--attn-workspace-mb 512)
    LOADARGS=(--tokenizer "$md" --concurrency "${CONCURRENCY[@]}" --scenario "D(1024,256)"
              --max-time-per-run "$MAX_TIME" --max-requests-per-run "$MAX_REQUESTS" --warmup-s "$WARMUP_S")
    stop_server
    must "conditions before $model (GPU idle)" load python -m bench.sidecar "$LOGS/m10_3_preflight_$TAG.json"
    for pair in $PAIRS; do
      case $pair in
        graph) arms="graph_on graph_off"; out=m10_3_cuda_graph_$TAG;;
        overlap) arms="overlap_on overlap_off"; out=m10_3_overlap_$TAG;;
        chunked) arms="chunk_2048 chunk_off"; out=m10_3_chunked_$TAG;;
      esac
      for r in $(seq 1 "$ROUNDS"); do
        el "$model, $pair, round $r of $ROUNDS"
        for a in $(rotation "$r" $arms); do http_arm "$a" "$out"; done
      done
    done
  done
  stop_server
fi

if part timelines; then
  C=(--workload unique --prefix-len 480 --suffix-len 32 --output-len "$TL_OUT" --rounds 1 --ablate overlap --results-dir "$PROF")
  S=(--model 0.6B --max-running "$TL_CAP" --cuda-graph-max-bs "$TL_CAP" --groups "$TL_GROUPS" --per-group 1 --kv-pool-tokens "$POOL3_06B")
  for arm in overlap_on overlap_off; do
    step "timeline, 0.6B, cap $TL_CAP, $arm" ms nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m10_3_06b_$arm" -f true \
      python -m bench.offline "${C[@]}" "${S[@]}" --arms "$arm" --out "m10_3_06b_${arm}_rows"
  done
fi

finish
