#!/usr/bin/env bash
# Speculative decoding at 80 GB on one H800 instance: Qwen3-8B verified with a Qwen3-0.6B draft,
# this engine only, on pools computed from the calibration (python -m bench.m10_plan plan m10_5).
# Parts, always run in this order (default: all):
#   main   two workloads -- MT-Bench (output 256) and random prompts (480 + 32 tokens, output 256)
#          -- at running caps 1 to 256 (requests max(4n, 8), graphs to n); four processes per cap,
#          all on the pool POOL5:
#            plain     no speculation, reference against fused operators in one process, prefix
#                      cache and overlap on (as in autodl/m9_5.sh)
#            plain_nf  the same with the prefix cache and overlap off: the features the speculative
#                      path gives up, so that what remains against it is the cost of speculation
#            ref       two-model speculation, gamma 2 / 4 / 6 in one process, reference operators
#            fused     the same on the fused operators
#          POOL5 is just under the smaller full pool of the two speculative builds at cap 256 and
#          gamma 6, the smallest of every build here; sharing it keeps pool size out of the speedup.
#   l40s   the cluster caliber (psc/m7_3_spec.sbatch, the random-prompt half): random prompts,
#          output 128, pool 65,536 tokens, caps 1 to 64, processes plain / ref / fused
#   self   self-drafting (the target proposes for itself, so every proposal is right: the
#          acceptance ceiling next to the draft's), fused operators, MT-Bench, caps 1 and 32,
#          gamma 2 / 4 / 6, pool POOL5_SELF
#   draft  timelines of the fused speculative process at gamma 4 on MT-Bench, caps 1 and 64, one
#          run each (nsys: CUDA and NVTX, the measured range only). Every engine step is an NVTX
#          range "step"; inside a round, in order: draft_prefill, propose (draft_extend, then
#          draft_decode: the draft's passes), verify (the target's pass), readback (the round's
#          one synchronization), settle. The rows go next to the timelines in PROF, not RESULTS.
# Each measuring process alternates its arms for ROUNDS rounds (default 5).
#
#   bash autodl/m10_5.sh [main] [l40s] [self] [draft]
#
# Before anything runs: preflight, this engine's environment, the pools, the MT-Bench prompts in
# the cache, and the anchor of the fused path with its speculative case on the 8B target
# (tests/test_fused.py); nothing is measured if it fails. REHEARSAL=1: no anchor, one round per
# process; main only on MT-Bench at caps 1 and 4 with output 32; l40s and self at cap 1; draft at
# cap 1 with output 32. DRY=1 prints the commands (autodl/m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-main l40s self draft}
part() { [[ " $PARTS " == *" $1 "* ]]; }
LOG=$LOGS/m10_5_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do
  case $p in main|l40s|self|draft) ;; *) el "unknown part $p (main, l40s, self, draft)"; exit 2;; esac
done

CAPS="1 2 4 8 16 32 64 128 256" WORKLOADS="mtbench random" OUTPUT_LEN=256
L40S_CAPS="1 2 4 8 16 32 64" SELF_CAPS="1 32" DRAFT_CAPS="1 64" DRAFT_OUTPUT_LEN=256
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CAPS="1 4" WORKLOADS=mtbench OUTPUT_LEN=32 L40S_CAPS=1 SELF_CAPS=1 DRAFT_CAPS=1 DRAFT_OUTPUT_LEN=32
fi
POOL5="" POOL5_SELF=""

BASE=(--model 8B --attn-workspace-mb 512 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S")
MEASURE=("${BASE[@]}" --rounds "$ROUNDS" --results-dir "$RESULTS")
# The main part runs to 256 requests at gamma 6, whose verify graphs need a 1024 MiB workspace
# (bench/m10_plan.py WS_8B_SPEC); its pool POOL5 is calibrated with it. The other parts keep 512.
MAIN=(--model 8B --attn-workspace-mb 1024 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --rounds "$ROUNDS" --results-dir "$RESULTS")
# Built at gamma 6, the configuration the calibrated pool was probed with (the arms switch gamma
# afterwards); the measured arms are the same either way.
TWO_MODEL=(--spec-draft 0.6B --spec-gamma 6 --disable-radix --disable-overlap --ablate spec)
GAMMAS=(--arms spec_g2 spec_g4 spec_g6)
# wl NAME OUTPUT_LEN: WL = the workload's arguments.
wl() {
  case $1 in
    mtbench) WL=(--workload mtbench --output-len "$2");;
    random) WL=(--workload unique --prefix-len 480 --suffix-len 32 --output-len "$2");;
  esac
}
# cap N: CAP = running cap N with graphs to N and max(4N, 8) requests arriving at once.
cap() { CAP=(--max-running "$1" --cuda-graph-max-bs "$1" --groups "$(( $1 * 4 > 8 ? $1 * 4 : 8 ))" --per-group 1); }
pools() { plan m10_5 && [ -n "$POOL5" ] && [ -n "$POOL5_SELF" ]; }
anchor() {
  local alog=$LOGS/m10_5_anchor.log rc
  local cmd=(ms env MINISERVE_SPEC_ANCHOR_TARGET=8B python -m pytest -q -s -p no:cacheprovider tests/test_fused.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog"
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}

el "m10_5: parts $PARTS; rounds $ROUNDS; calibration $CALIB${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
m9_preflight
# The calibration stage may lack this piece's items (on the first H800 boot of M10 the two cap-256
# pools failed: their verify graphs did not fit the workspace then registered). Measure them now,
# while this piece has the GPU, into a calibration of its own -- the stage's parts plus these,
# results/h800/m10_5_calibration.json -- and plan from that; the stage's file is left as it is.
if [ -z "$REHEARSAL" ] && { part main || part self || part draft; } && ! (plan m10_5 > /dev/null 2>&1); then
  must "this piece's calibration items" bash "$HERE/m10_0.sh" calibrate-piece m10_5 "$RESULTS/m10_5_calibration.json"
  if [ -n "$DRY" ]; then el "dry run: no calibration of its own is written; planning from the example"; CALIB=$HERE/m10_calibration.example.json
  else CALIB=$RESULTS/m10_5_calibration.json; fi
  export CALIB
fi
if part main || part self || part draft; then must "pools from the calibration" pools; fi
must "mt-bench in the cache" ms python -c "from bench import mtbench; print('  questions', len(mtbench.questions()))"
if [ -z "$REHEARSAL" ]; then
  must "anchor: fused path, speculative case on the 8B target with the 0.6B draft (tests/test_fused.py)" anchor
fi

if part main; then
  for w in $WORKLOADS; do
    wl "$w" "$OUTPUT_LEN"
    for n in $CAPS; do
      cap "$n"
      A=("${MAIN[@]}" --kv-pool-tokens "$POOL5" "${WL[@]}" "${CAP[@]}")
      step "main, $w, cap $n: plain, operators" ms python -m bench.offline "${A[@]}" --ablate fused_ops \
        --out "m10_5_${w}_plain"
      step "main, $w, cap $n: plain without prefix cache and overlap, operators" ms python -m bench.offline "${A[@]}" \
        --ablate fused_ops --disable-radix --disable-overlap --out "m10_5_${w}_plain_nf"
      step "main, $w, cap $n: two-model, reference operators" ms python -m bench.offline "${A[@]}" "${TWO_MODEL[@]}" \
        "${GAMMAS[@]}" --out "m10_5_${w}_ref"
      step "main, $w, cap $n: two-model, fused operators" ms python -m bench.offline "${A[@]}" "${TWO_MODEL[@]}" \
        "${GAMMAS[@]}" --fused-ops --out "m10_5_${w}_fused"
    done
  done
fi

if part l40s; then
  wl random 128
  for n in $L40S_CAPS; do
    cap "$n"
    A=("${MEASURE[@]}" --kv-pool-tokens 65536 "${WL[@]}" "${CAP[@]}")
    step "l40s caliber, cap $n: plain, operators" ms python -m bench.offline "${A[@]}" --ablate fused_ops \
      --out m10_5_l40s_random_plain
    step "l40s caliber, cap $n: two-model, reference operators" ms python -m bench.offline "${A[@]}" "${TWO_MODEL[@]}" \
      "${GAMMAS[@]}" --out m10_5_l40s_random_ref
    step "l40s caliber, cap $n: two-model, fused operators" ms python -m bench.offline "${A[@]}" "${TWO_MODEL[@]}" \
      "${GAMMAS[@]}" --fused-ops --out m10_5_l40s_random_fused
  done
fi

if part self; then
  wl mtbench 256
  for n in $SELF_CAPS; do
    cap "$n"
    step "self-drafting, cap $n: fused operators" ms python -m bench.offline "${MEASURE[@]}" --kv-pool-tokens "$POOL5_SELF" \
      "${WL[@]}" "${CAP[@]}" --spec-draft same --spec-gamma 6 --fused-ops --disable-radix --disable-overlap --ablate spec "${GAMMAS[@]}" \
      --out m10_5_self
  done
fi

if part draft; then
  wl mtbench "$DRAFT_OUTPUT_LEN"
  for n in $DRAFT_CAPS; do
    cap "$n"
    step "draft timeline, cap $n: two-model, fused operators, gamma 4" ms nsys profile -t cuda,nvtx --cuda-memory-usage=false \
      --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m10_5_draft_c$n" -f true \
      python -m bench.offline "${BASE[@]}" --rounds 1 --results-dir "$PROF" --kv-pool-tokens "$POOL5" "${WL[@]}" "${CAP[@]}" \
      "${TWO_MODEL[@]}" --arms spec_g4 --fused-ops --out "m10_5_draft_c${n}_rows"
  done
fi

finish
