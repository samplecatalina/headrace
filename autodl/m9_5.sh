#!/usr/bin/env bash
# Speculative decoding on one H800 instance: Qwen3-8B verified with a Qwen3-0.6B draft, on
# MT-Bench, at running caps 1 to 64, this engine only (psc/m7_3_spec.sbatch, the MT-Bench half):
#   plain     no speculation, reference against fused operators in one process
#   ref       two-model speculation, gamma 2 / 4 / 6 in one process, reference operators
#   fused     the same on the fused operators
# Each process alternates its arms for ROUNDS rounds (default 5). Pool 65,536 tokens.
#
#   bash autodl/m9_5.sh
# Before anything runs: preflight, the environment, the MT-Bench prompts in the cache, and the
# anchor of the fused path with its speculative case on the 8B target (tests/test_fused.py).
# Rehearsal knobs: MODEL (8B), DRAFT (0.6B), SIZES ("1 2 4 8 16 32 64"), POOL, OUTPUT_LEN, SKIP_ANCHOR=1.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
MODEL=${MODEL:-8B} DRAFT=${DRAFT:-0.6B} SIZES=${SIZES:-"1 2 4 8 16 32 64"} POOL=${POOL:-65536} OUTPUT_LEN=${OUTPUT_LEN:-256}
ATTN_WS_MB=${ATTN_WS_MB:-512}
LOG=$LOGS/m9_5_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "m9_5: $MODEL / $DRAFT, caps $SIZES, pool $POOL"
m9_preflight
must "mt-bench in the cache" ms python -c "from bench import mtbench; print('  questions', len(mtbench.questions()))"

if [ -z "${SKIP_ANCHOR:-}" ]; then
  el "anchor: fused path (tests/test_fused.py; speculative case on $MODEL / $DRAFT)"
  ALOG=$LOGS/m9_5_anchor.log
  MINISERVE_SPEC_ANCHOR_TARGET=$MODEL ms python -m pytest -q -s -p no:cacheprovider tests/test_fused.py > "$ALOG" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$ALOG"
  if [ $rc -ne 0 ] || grep -q " skipped" "$ALOG"; then el "anchor FAILED or incomplete (exit $rc): nothing else runs"; exit 1; fi
fi

W="--model $MODEL --kv-pool-tokens $POOL --rounds $ROUNDS --attn-workspace-mb $ATTN_WS_MB --warmup-max-s 300
   --results-dir $RESULTS --workload mtbench --output-len $OUTPUT_LEN"
SPEC="--spec-draft $DRAFT --disable-radix --disable-overlap --ablate spec --arms spec_g2 spec_g4 spec_g6"
for n in $SIZES; do
  reqs=$(( n * 4 > 8 ? n * 4 : 8 ))
  S="--max-running $n --cuda-graph-max-bs $n --groups $reqs --per-group 1"
  step "cap $n: plain, operators" ms python -m bench.offline $W $S --ablate fused_ops --out m9_5_spec_mtbench_plain
  step "cap $n: two-model, reference operators" ms python -m bench.offline $W $S $SPEC --out m9_5_spec_mtbench_ref
  step "cap $n: two-model, fused operators" ms python -m bench.offline $W $S $SPEC --fused-ops --out m9_5_spec_mtbench_fused
done

[ -n "$SELFSTOP" ] && selfstop m9_5_
finish
