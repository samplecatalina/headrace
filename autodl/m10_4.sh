#!/usr/bin/env bash
# m10_4: the C++ core against the Python reference on one H800 instance, Qwen3-0.6B, at running
# caps up to 1024 and pools near the full pool (the same measurements as autodl/m9_4.sh, scaled):
#
#   blocks    the block bookkeeping backends end to end, for each running cap c in 256 512 1024:
#             2c requests of PREFIX4_c + 32 tokens, 256 out, graphs to min(c, 512), pool POOL4_c,
#             FCFS, 2 rounds per process; one process per arm, python and cpp alternating for
#             ROUNDS rounds, into $RESULTS/m10_4_block_backend_<c>.csv (one file per cap).
#             PREFIX4_c makes c requests at full length fill 97.8% of the pool, as 256 requests of
#             1,280 tokens did in 335,000 tokens: the pool is full and nothing is preempted at every
#             cap, so caps are compared by cpp / python only, not by absolute numbers.
#   host      where a decode step's host time goes, per component, at batch 248 / 512 / 1024
#             (bench.host_breakdown, context 1,141 tokens); the prefix tree's host operations at two
#             pool sizes (bench.radix_host scale at its default 20,964 blocks and at NUM_BLOCKS_BIG,
#             for python, cpp and cpp-walk); and the prefix cache in the engine on many_small and
#             many_small_big (bench.radix_host engine), for both backends.
#   evict     cache-aware admission under eviction pressure: GROUPS4_EVICT groups of 4 requests
#             sharing 512 tokens, 32 of their own, 32 out, all waiting at once, pool POOL4_EVICT
#             (the same unique tokens per pool as 1,024 groups in 335,000 tokens), 256 running,
#             graphs to 256, 2 rounds per process; python and cpp alternating for ROUNDS rounds, into
#             $RESULTS/m10_4_radix.csv; the schedules must agree (same steps, hit rate, prefill
#             tokens). Then the per-operation host timings on evict_big and many_small_big
#             (bench.radix_host engine; that tool's own fixed 335,000-token pools), both backends.
#
#   bash autodl/m10_4.sh [blocks] [host] [evict]      (default: all)
#
# Pools, prompt lengths, group counts and the large scan size come only from the calibration,
# through `plan m10_4` (bench/m10_plan.py); nothing here is sized by hand. Before anything is
# measured: the C++ extension for this host, and the anchor of the batched engine
# (tests/test_engine.py) on both bookkeeping backends; if either fails, nothing is measured and the
# script exits non-zero. Every file written to $RESULTS starts with m10_4_ (the chain's stage
# prefix); bench.host_breakdown and bench.radix_host write a sidecar next to each JSON.
# REHEARSAL=1: no anchor; blocks at cap 256 only with 64 requests, host at batches 32 and 1,024
# with 20 steps and the scan at its default size only, evict with 64 groups; one round; no
# bench.radix_host engine runs. DRY=1 prints the commands instead of running them (autodl/m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-blocks host evict}
part() { [[ " $PARTS " == *" $1 "* ]]; }
for p in $PARTS; do case $p in blocks|host|evict) ;; *) echo "unknown part $p (blocks, host, evict)" >&2; exit 2;; esac; done
LOG=$LOGS/m10_4_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

# FlashInfer's scratch buffer for the host breakdown: planning 1,024 rows of 84 blocks overflows the
# engine's default of 128 MiB (one array alone needs 144 MiB); every batch size uses the same buffer.
HOST_WS_MB=${HOST_WS_MB:-512}
if [ -n "$REHEARSAL" ]; then
  CAPS=(256) ROUNDS=1 BATCHES=(32 1024) STEPS=(--steps 20) BIG_SCAN="" ENGINE_RUNS=""
else
  CAPS=(256 512 1024) BATCHES=(248 512 1024) STEPS=() BIG_SCAN=1 ENGINE_RUNS=1
fi
el "m10_4: $PARTS; caps ${CAPS[*]}, rounds $ROUNDS, calibration $CALIB${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight
must "workload parameters (plan m10_4)" plan m10_4
# The extension for this host, at the image's baseline (-march=x86-64-v2), never native.
must "C++ core" ms sh -c 'make minicore >/dev/null && python -c "import miniserve.cache._minicore as m; print(\"  minicore\", m.BACKEND)"'

# anchor BACKEND: tests/test_engine.py with BACKEND's block bookkeeping, in this boot; it must pass
# with nothing failed or skipped.
anchor() {
  local b=$1 alog=$LOGS/m10_4_anchor_$1.log rc
  local cmd=(ms env "MINISERVE_BLOCK_BACKEND=$b" python -m pytest -q -p no:cacheprovider tests/test_engine.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then
  must "anchor: tests/test_engine.py, python block backend" anchor python
  must "anchor: tests/test_engine.py, cpp block backend" anchor cpp
fi

if part blocks; then
  for c in "${CAPS[@]}"; do
    pool=POOL4_$c prefix=PREFIX4_$c
    requests=$((2 * c)); [ -n "$REHEARSAL" ] && requests=64
    B=(--workload unique --prefix-len "${!prefix}" --suffix-len 32 --output-len 256 --groups "$requests" --per-group 1
       --max-running "$c" --cuda-graph-max-bs "$((c < 512 ? c : 512))" --kv-pool-tokens "${!pool}" --rounds 2 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S"
       --results-dir "$RESULTS" --out "m10_4_block_backend_$c")
    for r in $(seq 1 "$ROUNDS"); do
      for b in $(rotation "$r" python cpp); do
        step "blocks, cap $c, round $r, $b" ms python -m bench.offline "${B[@]}" --block-backend "$b"
      done
    done
  done
fi

if part host; then
  for b in python cpp; do
    step "host path, $b" ms python -m bench.host_breakdown --batches "${BATCHES[@]}" "${STEPS[@]}" --block-backend "$b" \
      --attn-workspace-mb "$HOST_WS_MB" --json "$RESULTS/m10_4_host_breakdown_$b.json"
  done
  for b in python cpp cpp-walk; do
    step "prefix tree scan, default size, $b" ms python -m bench.radix_host scale --block-backend "$b" \
      --out "$RESULTS/m10_4_radix_host_scale_$b.json"
    if [ -n "$BIG_SCAN" ]; then
      step "prefix tree scan, $NUM_BLOCKS_BIG blocks, $b" ms python -m bench.radix_host scale --block-backend "$b" \
        --num-blocks "$NUM_BLOCKS_BIG" --out "$RESULTS/m10_4_radix_host_scale_big_$b.json"
    fi
  done
  if [ -n "$ENGINE_RUNS" ]; then
    for b in python cpp; do
      step "prefix cache in the engine, $b" ms python -m bench.radix_host engine --block-backend "$b" \
        --workloads many_small many_small_big --out "$RESULTS/m10_4_radix_host_engine_$b.json"
    done
  fi
fi

if part evict; then
  groups=$GROUPS4_EVICT; [ -n "$REHEARSAL" ] && groups=64
  W=(--workload shared --groups "$groups" --per-group 4 --prefix-len 512 --suffix-len 32 --output-len 32
     --schedule-policy cache --max-running 256 --cuda-graph-max-bs 256 --kv-pool-tokens "$POOL4_EVICT"
     --rounds 2 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS" --out m10_4_radix)
  for r in $(seq 1 "$ROUNDS"); do
    for b in $(rotation "$r" python cpp); do step "evict, round $r, $b" ms python -m bench.offline "${W[@]}" --block-backend "$b"; done
  done
  if [ -n "$ENGINE_RUNS" ]; then
    for b in python cpp; do
      step "host timings under eviction, $b" ms python -m bench.radix_host engine --block-backend "$b" \
        --workloads evict_big many_small_big --policies cache --out "$RESULTS/m10_4_radix_host_$b.json"
    done
  fi
fi

finish
