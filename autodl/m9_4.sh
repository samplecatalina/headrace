#!/usr/bin/env bash
# The C++ core against the Python reference on one H800 instance, Qwen3-0.6B:
#
#   blocks    the block bookkeeping backends end to end at the default settings: 512 requests of
#             992 + 32 tokens, 256 out, 256 running, graphs to 256, pool 335,000, FCFS, 2 rounds
#             per process; one process per arm, python and cpp alternating for ROUNDS rounds
#             (psc/m5_7_overlap.sbatch, EXTRAS).
#   host      where a decode step's host time goes, per component, batch 32 / 128 / 248
#             (bench.host_breakdown), and the prefix tree's host operations (bench.radix_host
#             scale, and engine on many_small / many_small_big), for both backends.
#   evict     cache-aware admission under eviction pressure: 1,024 groups of 4 requests sharing
#             512 tokens, 32 of their own, 32 out, all waiting at once, pool 335,000, 256 running,
#             graphs to 256, 2 rounds per process; python and cpp alternating for ROUNDS rounds; the
#             schedules must agree (same steps, hit rate, prefill tokens); then the per-operation
#             host timings on evict_big and many_small_big (psc/m6_7_radix.sbatch, arms A and C).
#
#   bash autodl/m9_4.sh [blocks] [host] [evict]      (default: all)
# Before anything is measured: the anchor of the batched engine (tests/test_engine.py) on both
# backends.
# Rehearsal knobs: POOL, GROUPS_BLOCKS, GROUPS_EVICT, BATCHES ("32 128 248"), SKIP_ANCHOR=1.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
PARTS=${*:-blocks host evict}
part() { [[ " $PARTS " == *" $1 "* ]]; }
POOL=${POOL:-335000} GROUPS_BLOCKS=${GROUPS_BLOCKS:-512} GROUPS_EVICT=${GROUPS_EVICT:-1024} BATCHES=${BATCHES:-"32 128 248"}
LOG=$LOGS/m9_4_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "m9_4: $PARTS; pool $POOL"
m9_preflight
# The extension for this host, at the image's baseline (-march=x86-64-v2), never native.
must "C++ core" ms sh -c 'make minicore >/dev/null && python -c "import miniserve.cache._minicore as m; print(\"  minicore\", m.BACKEND)"'
# The anchor of the batched engine on both bookkeeping backends, in this boot; nothing is measured
# if either fails. SKIP_ANCHOR=1 skips it in a rehearsal.
if [ -z "${SKIP_ANCHOR:-}" ]; then
  for b in python cpp; do
    ALOG=$LOGS/m9_4_anchor_$b.log
    el "anchor: tests/test_engine.py, $b block backend"
    ms env MINISERVE_BLOCK_BACKEND=$b python -m pytest -q -p no:cacheprovider tests/test_engine.py > "$ALOG" 2>&1; rc=$?
    grep -E "passed|failed|skipped|^E " "$ALOG" | tail -3
    if [ $rc -ne 0 ] || grep -q " failed" "$ALOG"; then el "anchor FAILED ($b, exit $rc): nothing else runs"; exit 1; fi
  done
fi

if part blocks; then
  B="--workload unique --prefix-len 992 --suffix-len 32 --output-len 256 --groups $GROUPS_BLOCKS --per-group 1 --max-running 256
     --cuda-graph-max-bs 256 --kv-pool-tokens $POOL --rounds 2 --results-dir $RESULTS"
  for r in $(seq 1 "$ROUNDS"); do
    for b in $(rotation "$r" python cpp); do
      step "blocks, round $r, $b" ms python -m bench.offline $B --block-backend "$b" --out m9_4_block_backend
    done
  done
fi

if part host; then
  for b in python cpp; do
    step "host path, $b" ms python -m bench.host_breakdown --batches $BATCHES --block-backend "$b" \
      --json "$RESULTS/m9_4_host_breakdown_$b.json"
  done
  for b in python cpp cpp-walk; do
    step "prefix tree scan, $b" ms python -m bench.radix_host scale --block-backend "$b" --out "$RESULTS/m9_4_radix_host_scale_$b.json"
  done
  for b in python cpp; do
    step "prefix cache in the engine, $b" ms python -m bench.radix_host engine --block-backend "$b" \
      --workloads many_small many_small_big --out "$RESULTS/m9_4_radix_host_engine_$b.json"
  done
fi

if part evict; then
  W="--workload shared --groups $GROUPS_EVICT --per-group 4 --prefix-len 512 --suffix-len 32 --output-len 32
     --schedule-policy cache --max-running 256 --cuda-graph-max-bs 256 --kv-pool-tokens $POOL
     --rounds 2 --warmup-max-s 300 --results-dir $RESULTS --out m9_4_radix"
  for r in $(seq 1 "$ROUNDS"); do
    for b in $(rotation "$r" python cpp); do step "evict, round $r, $b" ms python -m bench.offline $W --block-backend "$b"; done
  done
  for b in python cpp; do
    step "host timings under eviction, $b" ms python -m bench.radix_host engine --block-backend "$b" \
      --workloads evict_big many_small_big --policies cache --out "$RESULTS/m9_4_radix_host_$b.json"
  done
fi

[ -n "$SELFSTOP" ] && selfstop m9_4_
finish
