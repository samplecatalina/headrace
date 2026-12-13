#!/usr/bin/env bash
# Decode CUDA Graphs and overlap scheduling at engine level on one H800 instance, swept over the
# running cap from 1 to 1024 on Qwen3-0.6B and Qwen3-8B: under which conditions each still pays.
#
#   sweep      bench.offline, Qwen3-0.6B then Qwen3-8B, running caps n in 1 2 4 ... 1024: 4n unique
#              prompts of PREFIX9_<model>_<n> + 32 tokens arriving at once, 256 tokens out, one
#              pool per model (POOL9_<model>) for every cap, reference operators. Two processes per
#              (model, cap): decode graphs captured to n (--cuda-graph-max-bs n) and graphs off
#              (--disable-cuda-graph), each alternating overlap on / off in the process for ROUNDS
#              rounds (default 5). The two processes swap order with the cap's position in the
#              list (counted from 1): graphs on first at odd positions (caps 1, 4, 16, 64, 256,
#              1024), graphs off first at even ones (caps 2, 8, 32, 128, 512). 44 processes. Both
#              graph states of a model write one file, m10_9_sweep_06b / m10_9_sweep_8b: a row's
#              cuda_graph and overlap columns name its cell, its requests column (4n) its cap, and
#              its run id the process. The 8B model with a 512 MiB attention workspace; every
#              process warms up for at most WARMUP_MAX_S (autodl/m10_lib.sh).
#   timelines  nsys timelines (CUDA, NVTX and OS runtime calls, the measured range only) of
#              Qwen3-0.6B at cap 1024 with overlap on: graphs to 1024, and graphs off; one process
#              each, 4,096 prompts of PREFIX9_06B_1024 + 32 tokens, 256 out, pool POOL9_06B
#              -> PROF: m10_9_06b_c1024_graph_<on|off>. Read for shape, not magnitude: the rows go
#              next to the reports in PROF, not into RESULTS.
#
#   bash autodl/m10_9.sh [sweep] [timelines]      (default: both)
#
# Pools and prompt lengths come only from the calibration, through `plan m10_9` (bench/m10_plan.py):
# a model's pool is 0.99 of its full pool at 1,024 running with graphs to 1,024 (the build with the
# largest graph pool, so every cap fits it); a cap's prompt is 480 tokens, shortened at the largest
# caps so that n requests at full length fit in 95% of the pool and nothing is preempted.
# Before anything is measured, in this boot: the correctness anchors -- the batched engine on the
# reference operators (tests/test_engine.py) and the speculative case of the fused path on the 8B
# target (tests/test_fused.py); either failing stops the script with a non-zero exit.
# REHEARSAL=1: no anchors, caps 1 and 32, one round, 32 tokens out; timelines at cap 32 (128
# prompts, 32 tokens out). DRY=1 expands without running (autodl/m10_lib.sh). Every file written
# to RESULTS and PROF is named m10_9_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-sweep timelines}
part() { [[ " $PARTS " == *" $1 "* ]]; }
MODELS="0.6B 8B"
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CAPS="1 32" OUTPUT_LEN=32 TL_CAP=32
else
  CAPS="1 2 4 8 16 32 64 128 256 512 1024" OUTPUT_LEN=256 TL_CAP=1024
fi
LOG=$LOGS/m10_9_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do case $p in sweep|timelines) ;; *) el "unknown part $p (sweep, timelines)"; exit 2;; esac; done
el "m10_9: $PARTS; models $MODELS; caps $CAPS; rounds $ROUNDS; output $OUTPUT_LEN${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight
must "workload parameters (plan m10_9)" plan m10_9

# anchor NAME ENV... -- PYTEST_ARGS...: a pytest run that must pass with nothing skipped (a case
# skipped for lack of memory would otherwise pass silently).
anchor() {
  local name=$1; shift
  local envs=() alog=$LOGS/m10_9_anchor_$name.log rc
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
else
  el "rehearsal: no anchors"
fi

tag_of() { case $1 in 0.6B) echo 06B;; 8B) echo 8B;; esac; }   # the calibration's variable suffix
extra_of() {  # extra_of MODEL: the model's own flags, into EXTRA
  case $1 in
    8B) EXTRA=(--attn-workspace-mb 512);;
    *) EXTRA=();;
  esac
}
graph_flags() {  # graph_flags ARM CAP: the decode graph flags of one process, into GRAPH
  case $1 in
    graph_on) GRAPH=(--cuda-graph-max-bs "$2");;
    graph_off) GRAPH=(--disable-cuda-graph);;
  esac
}

if part sweep; then
  for model in $MODELS; do
    tag=$(tag_of "$model"); extra_of "$model"
    pool=POOL9_$tag i=0
    for n in $CAPS; do
      i=$((i + 1)); prefix=PREFIX9_${tag}_$n
      W=(--model "$model" --workload unique --prefix-len "${!prefix}" --suffix-len 32 --output-len "$OUTPUT_LEN"
         --groups "$((4 * n))" --per-group 1 --max-running "$n" --kv-pool-tokens "${!pool}"
         --ablate overlap --rounds "$ROUNDS" --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS"
         --out "m10_9_sweep_${tag,,}")
      # Position i in the cap list: graphs on first when i is odd, graphs off first when it is even.
      for g in $(rotation "$i" graph_on graph_off); do
        graph_flags "$g" "$n"
        step "sweep, $model, cap $n, $g" ms python -m bench.offline "${W[@]}" "${GRAPH[@]}" "${EXTRA[@]}"
      done
    done
  done
fi

if part timelines; then
  prefix=PREFIX9_06B_$TL_CAP
  T=(--model 0.6B --workload unique --prefix-len "${!prefix}" --suffix-len 32 --output-len "$OUTPUT_LEN"
     --groups "$((4 * TL_CAP))" --per-group 1 --max-running "$TL_CAP" --kv-pool-tokens "$POOL9_06B"
     --ablate overlap --arms overlap_on --rounds 1 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$PROF")
  for g in graph_on graph_off; do
    graph_flags "$g" "$TL_CAP"
    name=m10_9_06b_c${TL_CAP}_${g}
    step "timeline, 0.6B, cap $TL_CAP, overlap on, $g" ms nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/$name" -f true \
      python -m bench.offline "${T[@]}" "${GRAPH[@]}" --out "${name}_rows"
  done
fi

finish
