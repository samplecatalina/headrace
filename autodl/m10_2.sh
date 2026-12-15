#!/usr/bin/env bash
# The serving caliber against sglang 0.5.10 with pools near the full 80 GB, on one H800 instance,
# as the chain's m10_2 stage (also runs alone). Derived from autodl/m9_2.sh.
#
#   bash autodl/m10_2.sh [serving] [diag] [timelines] [retest] [bridge] [timeline_8b]   (default: the first three)
#
# serving    Qwen3-0.6B, then Qwen3-8B (every session of one model before the other's). Four
#            servers -- this engine on its reference operators (miniserve) and on its fused
#            operators (miniserve-fused), sglang on FlashInfer attention (sglang) and sglang on the
#            attention backend it picks itself (sglang-default) -- rotated forwards in odd rounds
#            and backwards in even ones for ROUNDS rounds (default 5), a fresh server per slot.
#            Both engines: 1,024 running, graphs up to batch 512, prefill chunks of 4,096, a prefill
#            budget of 16,384, FCFS, and one pool per model for every server, POOL_06B / POOL_8B
#            from bench/m10_plan.py (computed from the calibration, never set by hand); this engine
#            adds a 512 MiB attention workspace on the 8B. genai-bench D(1024,256) at concurrency
#            1 / 32 / 256 / 512 / 1,024, 2 minutes per level with the first 30 s discarded, at most
#            16,384 requests per level. Results: m10_2_serving_06b, m10_2_serving_8b.
# diag       Qwen3-0.6B only; its rows never go into the serving results, and a diagnostic that
#            fails is reported as missing without failing the run (the serving sessions of the
#            boot stay valid).
#            (d1) The client-side floor of time to first token: bench/ttft_stub.py, this engine's
#                 HTTP layer over an engine that answers every request with 256 tokens, the first
#                 at once and the rest 5 ms later (no model, no GPU), under the same load, one
#                 invocation of the load generator per level -> m10_2_ttft_stub.
#            (d2) sglang's request-level timing: the sglang server with --enable-metrics at
#                 concurrency 256, its /metrics saved as served before and after the load
#                 (m10_2_sglang_metrics.<run id>.before.txt / .after.txt, run id of the load's
#                 sidecar) -> m10_2_diag_sglang_metrics.
# timelines  A decode step at batch 512 on both operator paths (0.6B, pool POOL_06B), node-level
#            nsys, one process per arm -> profiling: m10_2_decode512_<fused_off|fused_on>.
# retest     Measured again in a later boot (autodl/m10_retest.sh), as groups of their own: the
#            pairs whose two servers ran at SM clocks too far apart to decide. Qwen3-8B, this
#            engine on its fused operators against sglang at concurrency 256 / 512 / 1,024, then
#            Qwen3-0.6B, fused against sglang-default at 1,024; the servers, settings and load of
#            serving, the two servers of a model rotated for ROUNDS rounds, each slot loading every
#            level of its model in turn -> m10_2_retest_serving_8b, m10_2_retest_serving_06b.
# bridge     Measured on a later instance (autodl/m10_retest.sh), as a group of its own: a pair that
#            ran cleanly on the instance of serving (both servers at the same SM clock, no thermal
#            slowdown), measured again so that the ratios of the retest groups on the later instance
#            can be set against the earlier one's. Qwen3-0.6B, this engine on its fused operators
#            against sglang at concurrency 1 / 32, the servers, settings and load of serving, the two
#            servers rotated for ROUNDS rounds -> m10_2_bridge_serving_06b.
# timeline_8b  The timelines part on Qwen3-8B (pool POOL_8B, 512 MiB attention workspace) at batch 256
#            with 128 output tokens, both operator paths, node-level nsys, one process per arm ->
#            profiling: m10_2_decode256_8b_<fused_off|fused_on> (run by autodl/m10_retest.sh).
#
# Before anything is measured: the workload parameters, preflight, this engine's environment
# against uv.lock and sglang's and genai-bench's against their images' package lists, and the
# anchor -- tests/test_fused.py with its speculative case on its default 1.7B target (every other case of
# the file runs the 0.6B on both operator paths) and again on the 8B target. A failing anchor
# ends the run, non-zero, before any server starts. Every result and profile this writes starts
# with m10_2_, which is how the chain finds a failed run's partial files.
#
# M10_ANCHORED=1 (set by autodl/m10_retest.sh once its anchors stage, which runs both of these test
# runs, has passed in this boot): the anchor is not run again here.
# REHEARSAL=1: no anchor, one round, concurrency 1 / 32 / 1,024 (retest: 1,024 only; bridge: 1 / 32), 1 minute and at most 2,048
# requests per level with a 10 s warm-up (bench.serving refuses a warm-up of half the run or
# more), the stub at concurrency 32 / 1,024, sglang's metrics at 32, the timeline at batch 32 with
# 32 output tokens. The highest level of the measurement is rehearsed because it is the one that
# needs the most from the host (a descriptor per connection on both sides, and a server that
# stops with requests still in flight); a rehearsal fails on any failed request. DRY=1: the commands, expanded
# with the computed parameters, without running them (autodl/m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-serving diag timelines}
part() { [[ " $PARTS " == *" $1 "* ]]; }
for p in $PARTS; do
  case $p in serving|diag|timelines|retest|bridge|timeline_8b) ;; *) echo "unknown part $p (serving, diag, timelines, retest, bridge, timeline_8b)"; exit 2;; esac
done

SERVERS="miniserve miniserve-fused sglang sglang-default"
COMMON=(--max-running 1024 --cuda-graph-max-bs 512 --chunked-prefill-size 4096 --max-prefill-tokens 16384 --schedule-policy fcfs)
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CONCURRENCY="1 32 1024" MAX_TIME=1 MAX_REQUESTS=2048 WARMUP_S=10
  D1_CONCURRENCY="32 1024" D2_CONCURRENCY=32 TL_BATCH=32 TL_OUTPUT=32
  RT_8B_LEVELS=1024 RT_06B_LEVELS=1024 TL8_BATCH=32 TL8_OUTPUT=32
else
  CONCURRENCY="1 32 256 512 1024" MAX_TIME=2 MAX_REQUESTS=16384 WARMUP_S=30
  D1_CONCURRENCY=$CONCURRENCY D2_CONCURRENCY=256 TL_BATCH=512 TL_OUTPUT=256
  RT_8B_LEVELS="256 512 1024" RT_06B_LEVELS=1024 TL8_BATCH=256 TL8_OUTPUT=128
fi
RT_8B_SERVERS="miniserve-fused sglang" RT_06B_SERVERS="miniserve-fused sglang-default"
BR_SERVERS="miniserve-fused sglang" BR_LEVELS="1 32"
RUN_ID=$(date +%Y%m%dT%H%M%S)
LOG=$LOGS/m10_2_$RUN_ID.log
exec > >(tee -a "$LOG") 2>&1
PRE=$LOGS/m10_2_preflight.json

el "m10_2: $PARTS; rounds $ROUNDS; concurrency $CONCURRENCY${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
must "workload parameters (bench/m10_plan.py m10_2)" plan m10_2
POOL_06B=${POOL_06B:?} POOL_8B=${POOL_8B:?}
m9_preflight sglang-v0.5.10 genai-bench-0.0.5

# Snapshot and repository id of each model this run serves.
declare -A DIR=() ID=()
resolve() {
  DIR[$1]=$(model_dir "$1") && ID[$1]=$(model_repo "$1") || { echo "  unknown model $1"; return 1; }
  [ -n "$DRY" ] || [ -d "${DIR[$1]}" ] || { echo "  no weights at ${DIR[$1]} (autodl/weights.sh)"; return 1; }
  echo "  $1: ${ID[$1]} at ${DIR[$1]}"
}
NEED=0.6B; { part serving || part retest || part timeline_8b; } && NEED="0.6B 8B"
for m in $NEED; do must "weights: $m" resolve "$m"; done

# anchor NAME TARGET: tests/test_fused.py with its speculative case on TARGET; it must pass with
# nothing skipped (a case skipped for lack of memory would otherwise pass silently).
anchor() {
  local alog=$LOGS/m10_2_anchor_$1.log rc
  if [ -n "$DRY" ]; then ms env MINISERVE_SPEC_ANCHOR_TARGET="$2" python -m pytest -q -s -p no:cacheprovider tests/test_fused.py; return 0; fi
  ms env MINISERVE_SPEC_ANCHOR_TARGET="$2" python -m pytest -q -s -p no:cacheprovider tests/test_fused.py > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -5
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -n "$REHEARSAL" ]; then
  el "rehearsal: no anchor"
elif [ -n "${M10_ANCHORED:-}" ]; then
  el "anchor: run by this boot's anchors stage (M10_ANCHORED), not again"
else
  must "anchor: both operator paths on 0.6B, speculative case on the 1.7B target" anchor 06b 1.7B
  must "anchor: speculative case on the 8B target" anchor 8b 8B
fi

# use_model MODEL: M, its pool, the tag of its results, this engine's extra flags and the load.
use_model() {
  M=$1
  case $M in
    0.6B) POOL=$POOL_06B TAG=06b MS_EXTRA=();;
    8B) POOL=$POOL_8B TAG=8b MS_EXTRA=(--attn-workspace-mb 512);;
  esac
  LOADARGS=(--tokenizer "${DIR[$M]}" --model-name "${ID[$M]}" --scenario "D(1024,256)" --max-time-per-run "$MAX_TIME"
            --max-requests-per-run "$MAX_REQUESTS" --warmup-s "$WARMUP_S")
}
# start ENGINE LOG [FLAGS...]: ENGINE's server for M with the common settings and POOL; sets PORT.
start() {
  local engine=$1 log=$2; shift 2
  case $engine in
    miniserve) start_miniserve "$log" --model "$M" --kv-pool-tokens "$POOL" "${COMMON[@]}" "${MS_EXTRA[@]}" "$@";;
    miniserve-fused) start_miniserve "$log" --model "$M" --kv-pool-tokens "$POOL" "${COMMON[@]}" "${MS_EXTRA[@]}" --fused-ops "$@";;
    sglang) start_sglang "$log" --model-path "${DIR[$M]}" --served-model-name "${ID[$M]}" --max-total-tokens "$POOL" \
              "${COMMON[@]/--max-running/--max-running-requests}" --attention-backend flashinfer "$@";;
    sglang-default) start_sglang "$log" --model-path "${DIR[$M]}" --served-model-name "${ID[$M]}" --max-total-tokens "$POOL" \
              "${COMMON[@]/--max-running/--max-running-requests}" "$@";;
    *) el "unknown server $engine"; return 1;;
  esac
}
kind_of() { case $1 in sglang*) echo sglang;; *) echo miniserve;; esac; }
# server_log NAME: a new, empty log for a server (a dry run reads it as a real one would).
server_log() { local f; f=$LOGS/m10_2_server_${TAG}_${1}_$(date +%H%M%S).log; : > "$f"; echo "$f"; }
conditions() { stop_server; must "conditions (GPU idle)" load python -m bench.sidecar "$PRE"; }

# serve ENGINE OUT [LEVELS]: one rotation slot -- a fresh server, then the load at every level
# (default CONCURRENCY) into OUT.
serve() {
  local engine=$1 out=$2 levels=${3:-$CONCURRENCY} slog; slog=$(server_log "$1")
  el "  $engine"
  start "$engine" "$slog" || { FAILED+=("$M $engine: server"); return 0; }
  # shellcheck disable=SC2086
  serving_run "$engine" "$(kind_of "$engine")" "$slog" "$out" "$PRE" "${LOADARGS[@]}" --concurrency $levels \
    || { el "    load generator failed"; FAILED+=("$M $engine: load"); }
}

if part serving; then
  conditions
  for m in 0.6B 8B; do
    use_model "$m"
    for r in $(seq 1 "$ROUNDS"); do
      el "$m: round $r of $ROUNDS"
      # shellcheck disable=SC2086
      for engine in $(rotation "$r" $SERVERS); do serve "$engine" "m10_2_serving_$TAG"; done
    done
  done
  stop_server
fi

# The retest groups, 8B first (its three pairs are the ones a retest can change most).
if part retest; then
  conditions
  for m in 8B 0.6B; do
    use_model "$m"
    case $m in 8B) servers=$RT_8B_SERVERS levels=$RT_8B_LEVELS;; 0.6B) servers=$RT_06B_SERVERS levels=$RT_06B_LEVELS;; esac
    for r in $(seq 1 "$ROUNDS"); do
      el "retest, $m: round $r of $ROUNDS, concurrency $levels"
      # shellcheck disable=SC2086
      for engine in $(rotation "$r" $servers); do serve "$engine" "m10_2_retest_serving_$TAG" "$levels"; done
    done
  done
  stop_server
fi

# The bridge group: the same pair on another instance, at the two levels where both servers ran at
# the same clock without thermal slowdown on the first one.
if part bridge; then
  conditions
  use_model 0.6B
  for r in $(seq 1 "$ROUNDS"); do
    el "bridge, 0.6B: round $r of $ROUNDS, concurrency $BR_LEVELS"
    # shellcheck disable=SC2086
    for engine in $(rotation "$r" $BR_SERVERS); do serve "$engine" "m10_2_bridge_serving_06b" "$BR_LEVELS"; done
  done
  stop_server
fi

# ---------------------------------------------------------------- diagnostics
# start_stub LOG FLAGS...: bench/ttft_stub.py on a free port, ready when it says it is the stub; sets PORT.
start_stub() {
  local log=$1; shift
  if [ -n "$DRY" ]; then ms python -m bench.ttft_stub --host 127.0.0.1 --port 18000 "$@"; PORT=18000; return 0; fi
  stop_server
  PORT=$(free_port 18000)
  ms python -m bench.ttft_stub --host 127.0.0.1 --port "$PORT" "$@" > "$log" 2>&1 &
  SERVER_PID=$!; wait_up "$PORT" "$log" /server_info '"server": *"miniserve-ttft-stub"'
}
stop_stub() { stop_server; [ -n "$DRY" ] || pkill -f "bench.ttft_stub --host" 2>/dev/null; return 0; }
# d1: one invocation of the load generator per level. genai-bench stops with an error at a level
# where it could compute no statistics, and bench.serving then writes nothing of that invocation;
# the other levels must not go with it.
d1() {
  local slog c rc=0; slog=$(server_log ttft-stub)
  start_stub "$slog" --model "$M" --output-tokens 256 || { stop_stub; return 1; }
  for c in $D1_CONCURRENCY; do
    serving_run ttft-stub miniserve "$slog" m10_2_ttft_stub "$PRE" "${LOADARGS[@]}" --concurrency "$c" \
      || { el "    no floor at concurrency $c"; rc=1; }
  done
  stop_stub
  return $rc
}
# metrics FILE: the server's /metrics on PORT, as served.
metrics() {
  if [ -n "$DRY" ]; then dry curl -sf --max-time 60 "http://127.0.0.1:$PORT/metrics" -o "$1"; echo dry > "$1"; return 0; fi
  curl -sf --max-time 60 "http://127.0.0.1:$PORT/metrics" -o "$1" && [ -s "$1" ]
}
# d2: the sglang server with --enable-metrics, /metrics before and after the load; both files are
# named with the run id of the load's sidecar (this script's start time when the load wrote none).
d2() {
  local slog tmp=$LOGS/m10_2_sglang_metrics rc=0 side rid
  slog=$(server_log sglang-metrics)
  rm -f "$tmp.before" "$tmp.after"
  start sglang "$slog" --enable-metrics || return 1
  metrics "$tmp.before" || { el "    /metrics did not answer before the load"; stop_server; return 1; }
  # shellcheck disable=SC2086
  serving_run sglang-metrics sglang "$slog" m10_2_diag_sglang_metrics "$PRE" "${LOADARGS[@]}" --concurrency $D2_CONCURRENCY || rc=1
  metrics "$tmp.after" || { el "    /metrics did not answer after the load"; rc=1; }
  stop_server
  side=$(find "$RESULTS" -maxdepth 1 -name 'm10_2_diag_sglang_metrics.*.sidecar.json' -newer "$tmp.before" 2>/dev/null | sort | tail -1)
  rid=${side##*/m10_2_diag_sglang_metrics.}; rid=${rid%.sidecar.json}
  [ -n "$side" ] || rid=$RUN_ID
  mv "$tmp.before" "$RESULTS/m10_2_sglang_metrics.$rid.before.txt" || rc=1
  if [ -f "$tmp.after" ]; then mv "$tmp.after" "$RESULTS/m10_2_sglang_metrics.$rid.after.txt" || rc=1; fi
  el "    /metrics: $RESULTS/m10_2_sglang_metrics.$rid.{before,after}.txt"
  return $rc
}

# diag NAME CMD...: a diagnostic, as a step that cannot fail the run. What it would have explained
# stays unexplained, and is listed as missing here and at the end of the log.
MISSING=()
diag() {
  local name=$1; shift
  el "$name"
  if "$@"; then el "  $name: ok"; else el "  $name: FAILED (a diagnostic: listed as missing, the run goes on)"; MISSING+=("$name"); fi
}
if part diag; then
  use_model 0.6B
  conditions
  diag "diag (d1): client-side floor of time to first token, bench/ttft_stub.py, concurrency $D1_CONCURRENCY" d1
  diag "diag (d2): sglang request-level timing (--enable-metrics), concurrency $D2_CONCURRENCY" d2
  stop_server
fi

# ---------------------------------------------------------------- timelines
if part timelines; then
  # A decode step at batch TL_BATCH on both operator paths, node level (one process per arm; the
  # rows go next to the profiles, not into results).
  stop_server
  TL=(--workload unique --groups "$TL_BATCH" --per-group 1 --prefix-len 480 --suffix-len 32 --output-len "$TL_OUTPUT"
      --rounds 1 --max-running "$TL_BATCH" --cuda-graph-max-bs "$TL_BATCH" --kv-pool-tokens "$POOL_06B"
      --results-dir "$PROF" --ablate fused_ops)
  for arm in fused_off fused_on; do
    step "timeline: decode at batch $TL_BATCH, $arm" ms nsys profile -t cuda,nvtx --cuda-graph-trace=node --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m10_2_decode${TL_BATCH}_$arm" -f true \
      python -m bench.offline --model 0.6B "${TL[@]}" --arms "$arm" --out "m10_2_decode${TL_BATCH}_${arm}_rows"
  done
fi

if part timeline_8b; then
  stop_server
  TL8=(--workload unique --groups "$TL8_BATCH" --per-group 1 --prefix-len 480 --suffix-len 32 --output-len "$TL8_OUTPUT"
       --rounds 1 --max-running "$TL8_BATCH" --cuda-graph-max-bs "$TL8_BATCH" --kv-pool-tokens "$POOL_8B" --attn-workspace-mb 512
       --results-dir "$PROF" --ablate fused_ops)
  for arm in fused_off fused_on; do
    step "timeline: 8B decode at batch $TL8_BATCH, $arm" ms nsys profile -t cuda,nvtx --cuda-graph-trace=node --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m10_2_decode${TL8_BATCH}_8b_$arm" -f true \
      python -m bench.offline --model 8B "${TL8[@]}" --arms "$arm" --out "m10_2_decode${TL8_BATCH}_8b_${arm}_rows"
  done
fi

[ ${#MISSING[@]} -eq 0 ] || el "diagnostics missing: ${MISSING[*]}"
finish
