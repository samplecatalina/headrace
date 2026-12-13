#!/usr/bin/env bash
# Evidence about memory traffic on one H800 instance without hardware counters (the container
# cannot read them): controlled timing differences and the engine's own block counts. Every result
# is an inference from timing, not a counter measurement.
#
#   a1      decode attention on shared and unshared KV layouts (bench.decode_sharing): 256 sequences
#           of 1,040 tokens with a 1,024-token prefix, prefix groups 1 / 2 / 4 / 8 / 16 / 32 / 64; per
#           groups value the shared layout and the unshared one with the same distinct bytes
#           (distinct-dedup), each without and with a 512 MiB L2 flush before every timed launch,
#           plus the unshared layout of all 256 sequences without and with the flush: 30 variants,
#           visited in turn 5 times in one process after a 30 s warm-up. NVML's memory activity is
#           sampled alongside (rows and sidecar).
#   a2      per-step KV counts on the engine-level schedule-policy workload of the cluster's large
#           sweep: 64 groups of 8 requests sharing a 1,024-token prefix, pool 353,936 tokens, that
#           sweep's engine settings (running cap 64, graphs to 64, chunks of 2,048, prefill budget
#           8,192); one process per policy (cache, fcfs), one round, under nsys (CUDA and NVTX,
#           every kernel inside replayed graphs, the measured range only). bench.offline
#           --step-kv-log writes, per launched batch with decode rows, the logical KV tokens and the
#           distinct blocks behind them; bench.nsys_window --per-step writes every step's GPU time
#           by kernel class from the timeline; the two join on the step index. Diagnostic runs:
#           their throughput rows and timelines go to PROF; the two per-step tables to RESULTS.
#   b1      the projection GEMMs of one decoder layer of Qwen3-0.6B and Qwen3-8B, each alone, at
#           batches 1 / 8 / 32 / 128: weight bytes over time, against the measured copy bandwidth
#           (bench.gemm_bw).
#   probes  nsys with GPU metrics on the decode-sharing kernel. Allowed to fail (the container may
#           not grant access to the metrics): a failure is logged and not counted against the script.
#
#   bash autodl/m10_11.sh [a1] [a2] [b1] [probes]      (default: all)
#
# Before anything is measured, in this boot: the anchor of the batched engine (tests/test_engine.py);
# failing stops the script with a non-zero exit. REHEARSAL=1: no anchor; a1 at groups 1 and 64 with
# 2 repeats and one visit per variant, 5 s warm-ups; a2 on a 40,960-token pool with 8 groups; b1
# only 0.6B at batch 1; probes as they are. DRY=1 expands without running (autodl/m10_lib.sh).
# Every file written to RESULTS and PROF is named m10_11_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-a1 a2 b1 probes}
part() { [[ " $PARTS " == *" $1 "* ]]; }
if [ -n "$REHEARSAL" ]; then
  A1_GROUPS=1,64 A1_REPEATS=2 A1_ALTERNATE=1 WARMUP_S=5
  A2_POOL=40960 A2_GROUPS=8
  B1=(--models 0.6B --batches 1)
else
  A1_GROUPS=1,2,4,8,16,32,64 A1_REPEATS=7 A1_ALTERNATE=5 WARMUP_S=30
  A2_POOL=353936 A2_GROUPS=64
  B1=(--models "0.6B,8B" --batches "1,8,32,128")
fi
LOG=$LOGS/m10_11_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do
  case $p in a1|a2|b1|probes) ;; *) el "unknown part $p (a1, a2, b1, probes)"; exit 2;; esac
done
el "m10_11: parts $PARTS${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight

# The L2 size the calibration read on this instance, for the log: a1's distinct bytes run from
# about 20 MiB to 1,040 MiB, across it.
l2=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("l2_bytes") or "")' "$CALIB" 2>/dev/null)
if [ -n "$l2" ]; then el "L2 from the calibration ($CALIB): $l2 bytes ($((l2 / 1048576)) MiB)"
else el "L2: not in the calibration ($CALIB); the decode-sharing sidecar records the device's own value"; fi

anchor() {  # the batched engine's anchor; must pass with nothing skipped
  local alog=$LOGS/m10_11_anchor_engine.log rc
  local cmd=(ms python -m pytest -q -s -p no:cacheprovider tests/test_engine.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then
  must "anchor: batched engine, reference operators (tests/test_engine.py)" anchor
fi

if part a1; then
  step "a1: decode attention, shared against unshared layouts, groups $A1_GROUPS, L2 flush 0 and 512 MiB, $A1_ALTERNATE visits" \
    ms python -m bench.decode_sharing --num-seqs 256 --seq-len 1040 --prefix-len 1024 --groups "$A1_GROUPS" \
      --cases shared,distinct-dedup,distinct --flush-l2-mb 0,512 --alternate "$A1_ALTERNATE" --repeats "$A1_REPEATS" \
      --warmup-s "$WARMUP_S" --results-dir "$RESULTS" --out m10_11_decode_sharing
fi

if part a2; then
  A2=(--model 0.6B --workload policy --groups "$A2_GROUPS" --per-group 8 --rounds 1 --kv-pool-tokens "$A2_POOL"
      --max-running 64 --cuda-graph-max-bs 64 --chunked-prefill-size 2048 --max-prefill-tokens 8192
      --warmup-min-s "$WARMUP_S" --warmup-max-s "$WARMUP_MAX_S" --results-dir "$PROF")
  for pol in cache fcfs; do
    rep=$PROF/m10_11_stepkv_$pol
    step "a2: step KV log under nsys, policy $pol, pool $A2_POOL, $A2_GROUPS groups" ms nsys profile -t cuda,nvtx \
      --cuda-graph-trace=node --cuda-memory-usage=false --capture-range=nvtx --nvtx-capture=measure \
      --capture-range-end=stop -o "$rep" -f true \
      python -m bench.offline "${A2[@]}" --schedule-policy "$pol" --step-kv-log "$RESULTS/m10_11_stepkv_$pol.csv" \
      --out "m10_11_stepkv_${pol}_rows"
    if [ -n "$DRY" ] || [ -f "$rep.nsys-rep" ]; then
      step "a2: per-step GPU time by kernel class, policy $pol" ms python -m bench.nsys_window "$rep.nsys-rep" \
        --per-step "$RESULTS/m10_11_stepattn_$pol.csv" --json "$rep.window.json"
    else
      el "  no timeline $rep.nsys-rep: per-step export skipped"
    fi
  done
fi

if part b1; then
  step "b1: projection GEMMs alone, ${B1[*]}" ms python -m bench.gemm_bw "${B1[@]}" --warmup-min-s "$WARMUP_S" \
    --results-dir "$RESULTS" --out m10_11_gemm_bw
fi

if part probes; then
  before=${#FAILED[@]}
  step "probes: nsys GPU metrics on the decode-sharing kernel (allowed to fail)" ms nsys profile --gpu-metrics-devices=0 \
    -o "$PROF/m10_11_gpu_metrics" -f true python -m bench.decode_sharing --case shared --iters 50
  if [ ${#FAILED[@]} -gt "$before" ]; then
    FAILED=("${FAILED[@]:0:$before}")
    el "  the GPU-metrics probe failed (output above): recorded in the log, not counted as a failure"
  fi
fi

finish
