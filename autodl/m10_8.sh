#!/usr/bin/env bash
# m10_8: the prefix cache (radix) and chunked prefill at engine level on one H800 instance,
# Qwen3-0.6B, in a pool near the full pool. Each row is sized by the dimensionless quantity that
# decides its effect (pools the requests would fill, arrival rate over capacity, prefill time over
# a decode step), not by request counts carried over from a smaller GPU:
#
#   radix_burst    groups of 8 requests sharing a 1,024-token prefix, 64 tokens of their own and
#                  64 out, all arriving at once: G8_R1 groups, so that without the cache the
#                  requests would fill 2.25 pools and with it about half a pool; running cap
#                  1,024, graphs to 512. Radix on / off.
#   radix_fits     the same requests, G8_R1S groups (0.8 of a pool without the cache), the running
#                  cap equal to the request count (CAP8_R1S), graphs to min(CAP8_R1S, 512):
#                  everything fits either way, which leaves only the skipped prefill. Radix on / off.
#   radix_rate     the radix_burst requests arriving at RATE8_R2 req/s (Poisson), 0.172 of the
#                  all-at-once capacity measured with the cache on. Radix on / off.
#   chunked_mixed  512 requests of 256 tokens with 128 out, 64 of them long prompts of L8 tokens
#                  with 16 out, arriving at RATE8_R3 req/s (0.53 of the short requests' capacity).
#                  L8 is the shortest of 2,048 / 4,096 / 8,192 / 16,384 / 32,768 tokens whose
#                  unchunked prefill lasts at least 11 decode steps at batch 8 (STALL8 is that
#                  ratio; STALL8_REACHED=0 when even 32,768 falls short); prefill budget
#                  max(8,192, L8), so the unchunked arm takes a long prompt in one batch; running
#                  cap 1,024, graphs to 512. Chunks of 2,048 / 512 / off.
#   chunked_burst  G8_R1 groups of 8 unique prompts of 1,024 + 64 tokens, 64 out, all at once
#                  (2.25 pools); running cap 1,024, graphs to 512. Chunks of 2,048 / 512 / off.
#
# One bench.offline process per row, alternating its arms for ROUNDS rounds (default 5) in one
# pool of POOL8 tokens (0.99 of the full pool at running cap 1,024, prefill budget 8,192, graphs
# to 512), a warm-up of 30 to 300 s, and today's engine defaults otherwise (decode CUDA Graphs,
# overlap scheduling, chunks of 2,048 tokens, prefill budget 8,192, FCFS, reference operators)
# -> $RESULTS/m10_8_<row>.csv and a sidecar per run.
#
# Pools, group counts, arrival rates and the long prompt's length come only from the calibration,
# through `plan m10_8` (bench/m10_plan.py); nothing here is sized by hand. Before anything is
# measured, in this boot: preflight, this engine's environment against uv.lock, and the anchor of
# the batched engine (tests/test_engine.py); if it fails, nothing is measured and the script exits
# non-zero. REHEARSAL=1: no anchor; every group count and the number of long prompts divided by 16
# (at least 1; radix_fits's running cap follows its reduced count); one round. DRY=1 expands
# without running (autodl/m10_lib.sh). Every file written to RESULTS is named m10_8_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
[ -n "$REHEARSAL" ] && ROUNDS=1
RUN_ID=$(date +%Y%m%dT%H%M%S)
LOG=$LOGS/m10_8_$RUN_ID.log
exec > >(tee -a "$LOG") 2>&1
el "m10_8: radix and chunked prefill at engine level, 0.6B; rounds $ROUNDS, calibration $CALIB${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight
must "workload parameters (plan m10_8)" plan m10_8

# anchor: tests/test_engine.py on the reference operators, in this boot; it must pass with nothing
# failed or skipped.
anchor() {
  local alog=$LOGS/m10_8_anchor_$RUN_ID.log rc
  local cmd=(ms python -m pytest -q -p no:cacheprovider tests/test_engine.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then must "anchor: batched engine, reference operators (tests/test_engine.py)" anchor
else el "rehearsal: no anchor"; fi

# scaled N: N, or N / 16 (at least 1) in a rehearsal.
scaled() { if [ -n "$REHEARSAL" ]; then echo $(($1 / 16 > 0 ? $1 / 16 : 1)); else echo "$1"; fi; }
G1=$(scaled "$G8_R1") G1S=$(scaled "$G8_R1S") G3=$(scaled 64) NUM_LONG=$(scaled 64)
if [ -n "$REHEARSAL" ]; then CAP1S=$((8 * G1S)); else CAP1S=$CAP8_R1S; fi
GRAPH1S=$((CAP1S < 512 ? CAP1S : 512))
PREFILL3=$((L8 > 8192 ? L8 : 8192))

C=(--model 0.6B --rounds "$ROUNDS" --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --kv-pool-tokens "$POOL8" --results-dir "$RESULTS")
SHARED=(--workload shared --per-group 8 --prefix-len 1024 --suffix-len 64 --output-len 64)

step "radix_burst: $G1 groups of 8 sharing a prefix, all at once, cap 1024" ms python -m bench.offline "${C[@]}" "${SHARED[@]}" \
  --groups "$G1" --max-running 1024 --cuda-graph-max-bs 512 --ablate radix --out m10_8_radix_burst
step "radix_fits: $G1S groups of 8 sharing a prefix, all at once, cap $CAP1S" ms python -m bench.offline "${C[@]}" "${SHARED[@]}" \
  --groups "$G1S" --max-running "$CAP1S" --cuda-graph-max-bs "$GRAPH1S" --ablate radix --out m10_8_radix_fits
step "radix_rate: $G1 groups of 8 sharing a prefix at $RATE8_R2 req/s, cap 1024" ms python -m bench.offline "${C[@]}" "${SHARED[@]}" \
  --groups "$G1" --max-running 1024 --cuda-graph-max-bs 512 --arrival-rate "$RATE8_R2" --ablate radix --out m10_8_radix_rate

if [ "$STALL8_REACHED" = 1 ]; then
  el "chunked_mixed: long prompts of $L8 tokens, the shortest whose prefill lasts at least 11 decode steps at batch 8 (STALL8=$STALL8 STALL8_REACHED=$STALL8_REACHED)"
else
  el "chunked_mixed: long prompts of $L8 tokens; no length reaches 11 decode steps at batch 8, the longest prefill lasts $STALL8 decode steps (STALL8=$STALL8 STALL8_REACHED=$STALL8_REACHED)"
fi
# The prefill budget of this row follows L8, and a larger budget leaves a smaller pool: POOL8_R3
# (the plan's pool for that budget) replaces POOL8 here; argparse keeps the last --kv-pool-tokens.
step "chunked_mixed: $((G3 * 8)) requests, $NUM_LONG of $L8 tokens, at $RATE8_R3 req/s, prefill budget $PREFILL3, pool $POOL8_R3" \
  ms python -m bench.offline "${C[@]}" --kv-pool-tokens "$POOL8_R3" \
  --workload mixed --groups "$G3" --per-group 8 --short-len 256 --output-len 128 --num-long "$NUM_LONG" --long-len "$L8" \
  --long-output-len 16 --arrival-rate "$RATE8_R3" --max-running 1024 --cuda-graph-max-bs 512 --max-prefill-tokens "$PREFILL3" \
  --ablate chunked --out m10_8_chunked_mixed
step "chunked_burst: $((G1 * 8)) unique prompts, all at once, cap 1024" ms python -m bench.offline "${C[@]}" \
  --workload unique --groups "$G1" --per-group 8 --prefix-len 1024 --suffix-len 64 --output-len 64 \
  --max-running 1024 --cuda-graph-max-bs 512 --ablate chunked --out m10_8_chunked_burst

finish
