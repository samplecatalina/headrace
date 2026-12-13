#!/usr/bin/env bash
# The fused operators at engine level on one H800 instance, in the cluster's caliber copied as it
# is (psc/m7_3_serving.sbatch, parts overlap and timelines: small pinned pools, not pools computed
# from the calibration), and node-level timelines of a decode step at batch 8 next to sglang's.
#
#   engine     bench.offline, Qwen3-0.6B then Qwen3-8B, running caps 8 / 32 / 128: 4n unique
#              prompts of 480 + 32 tokens arriving at once, 256 tokens out, graphs to the cap, a
#              pool of max(768n, 32,768) tokens. Three processes per cap, each alternating its
#              arms for ROUNDS rounds (default 5):
#                m10_10_overlap_ref     overlap on / off, reference operators
#                m10_10_overlap_fused   overlap on / off, fused operators
#                m10_10_fused           reference / fused operators
#              The 8B model with a 512 MiB attention workspace and a warm-up of up to 300 s.
#   timelines  node-level nsys (CUDA and NVTX, graph nodes traced one by one, the measured range
#              only) of decoding at batch 8: 8 unique prompts of 480 + 32 tokens, 256 out, cap 8,
#              graphs to 8, pool 65,536 tokens; one process per operator arm, both models
#              -> PROF: m10_10_<model>_decode8_<fused_off|fused_on>_nodes.
#   sglang     the same decode in sglang 0.5.10 (bench.sglang_spec, arm plain, cap 8, pool 65,536):
#              the requests are written as token ids in this engine's environment, then replayed
#              in sglang's own reference environment. sglang has no NVTX ranges to cut on, so its
#              whole run is recorded -> PROF: m10_10_sglang_<model>_decode8_nodes.
#   Timeline rows go next to the reports in PROF, not into RESULTS; timelines are read for shape,
#   not magnitude.
#
#   bash autodl/m10_10.sh [engine] [timelines] [sglang]      (default: all three, in this order)
#
# Every timeline is recorded by one nsys binary: the one on this engine's PATH, resolved once and
# given by absolute path inside sglang's environment as well, whose PATH puts its own CUDA toolkit
# first (a toolkit that may carry another nsys).
#
# Before anything is measured, in this boot: preflight, this engine's environment against uv.lock
# (and sglang's against its image's package list when the sglang part runs), and the anchors --
# tests/test_fused.py (both operator paths on Qwen3-0.6B, its speculative case on the default 1.7B
# target) and its speculative case on the 8B target; either failing stops the script with a
# non-zero exit. REHEARSAL=1: no anchors, cap 8 only, one round, 32 tokens out (engine, timelines
# and the requests for sglang). DRY=1 expands without running (autodl/m10_lib.sh). Every file
# written to RESULTS and PROF is named m10_10_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-engine timelines sglang}
part() { [[ " $PARTS " == *" $1 "* ]]; }
MODELS="0.6B 8B" SG_ENV=sglang-v0.5.10
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CAPS="8" OUTPUT_LEN=32
else
  CAPS="8 32 128" OUTPUT_LEN=256
fi
LOG=$LOGS/m10_10_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do
  case $p in engine|timelines|sglang) ;; *) el "unknown part $p (engine, timelines, sglang)"; exit 2;; esac
done
el "m10_10: $PARTS; models $MODELS; caps $CAPS; rounds $ROUNDS; output $OUTPUT_LEN${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
CHECK_ENVS=(); part sglang && CHECK_ENVS+=("$SG_ENV")
m9_preflight "${CHECK_ENVS[@]}"

# One nsys for every timeline (see above).
NSYS=""
nsys_found() { NSYS=$(command -v nsys) && echo "  $NSYS" && "$NSYS" --version; }
if part timelines || part sglang; then
  if [ -n "$DRY" ]; then NSYS=$(command -v nsys || echo nsys)
  else must "nsys for the timelines" nsys_found; fi
fi

# anchor NAME ENV... -- PYTEST_ARGS...: a pytest run that must pass with nothing skipped (a case
# skipped for lack of memory would otherwise pass silently).
anchor() {
  local name=$1; shift
  local envs=() alog=$LOGS/m10_10_anchor_$name.log rc
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  if [ -n "$DRY" ]; then ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@"; return 0; fi
  ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -5
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then
  must "anchor: both operator paths on 0.6B, speculative case on the 1.7B target" anchor fused -- tests/test_fused.py
  must "anchor: fused speculative case, 8B target" anchor fused_8b MINISERVE_SPEC_ANCHOR_TARGET=8B -- \
    tests/test_fused.py::test_speculation_matches_the_reference
else
  el "rehearsal: no anchors"
fi

# extra_of MODEL: the model's own flags, into EXTRA.
extra_of() {
  case $1 in
    8B) EXTRA=(--attn-workspace-mb 512);;
    *) EXTRA=();;
  esac
}
NS=("$NSYS" profile -t "cuda,nvtx" --cuda-graph-trace=node --cuda-memory-usage=false)

if part engine; then
  C=(--workload unique --prefix-len 480 --suffix-len 32 --output-len "$OUTPUT_LEN" --rounds "$ROUNDS" --warmup-min-s 30
     --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS")
  for model in $MODELS; do
    extra_of "$model"
    for n in $CAPS; do
      S=(--model "$model" --max-running "$n" --cuda-graph-max-bs "$n" --groups "$((n * 4))" --per-group 1
         --kv-pool-tokens "$((n * 768 > 32768 ? n * 768 : 32768))")
      step "engine, $model, cap $n: overlap, reference operators" ms python -m bench.offline "${C[@]}" "${S[@]}" "${EXTRA[@]}" \
        --ablate overlap --out m10_10_overlap_ref
      step "engine, $model, cap $n: overlap, fused operators" ms python -m bench.offline "${C[@]}" "${S[@]}" "${EXTRA[@]}" \
        --ablate overlap --fused-ops --out m10_10_overlap_fused
      step "engine, $model, cap $n: operators" ms python -m bench.offline "${C[@]}" "${S[@]}" "${EXTRA[@]}" \
        --ablate fused_ops --out m10_10_fused
    done
  done
fi

if part timelines; then
  NR=(--capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop)
  D8=(--workload unique --groups 8 --per-group 1 --prefix-len 480 --suffix-len 32 --output-len "$OUTPUT_LEN" --rounds 1
      --max-running 8 --cuda-graph-max-bs 8 --kv-pool-tokens 65536 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$PROF"
      --ablate fused_ops)
  for model in $MODELS; do
    extra_of "$model"
    for arm in fused_off fused_on; do
      step "timeline: $model decode at batch 8, $arm" ms "${NS[@]}" "${NR[@]}" -o "$PROF/m10_10_${model}_decode8_${arm}_nodes" -f true \
        python -m bench.offline --model "$model" "${D8[@]}" "${EXTRA[@]}" --arms "$arm" --out "m10_10_${model}_decode8_${arm}_nodes_rows"
    done
  done
fi

if part sglang; then
  mkdir -p "$DATA/cache"
  for model in $MODELS; do
    wl=$DATA/cache/m10_10_sglang_decode8_$model.json
    rm -f "$wl"
    step "timeline: requests for sglang, $model" ms python -m bench.sglang_spec dump --out "$wl" --model "$model" \
      --draft 0.6B --max-running 8 --requests 8 --output-len "$OUTPUT_LEN"
    [ -s "$wl" ] || { el "  no requests for sglang, $model: its timeline is not recorded"; continue; }
    step "timeline: sglang, $model decode at batch 8" in_env "$SG_ENV" env PYTHONPATH="$REPO" "${NS[@]}" \
      -o "$PROF/m10_10_sglang_${model}_decode8_nodes" -f true \
      python -m bench.sglang_spec run --workload "$wl" --arm plain --max-running 8 --kv-pool-tokens 65536 \
      --rounds 1 --warmup-max-s "$WARMUP_MAX_S" --out "m10_10_sglang_${model}_decode8_nodes_rows" --results-dir "$PROF"
    gpu_idle
  done
fi

finish
