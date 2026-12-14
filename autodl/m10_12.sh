#!/usr/bin/env bash
# Speculative decoding inside sglang 0.5.10 next to this engine's, on one H800 instance, at the
# cluster's caliber (psc/m5_6_eagle3.sbatch, psc/m6_b1_mtbench.sbatch, psc/m6_b2_eagle3_tree.sbatch
# and the speculative half of psc/m7_3_spec.sbatch) with ROUNDS timed runs per arm (default 5):
# Qwen3-8B verified, a pool of 65,536 tokens in both engines, running caps 1 to 64 with graphs to the
# cap and max(4n, 8) requests arriving at once. The requests of each workload and cap are written
# once as token ids (bench.sglang_spec dump, in this engine's environment) and replayed by every
# sglang arm (bench.sglang_spec run, in sglang's reference environment, one engine per arm and cap);
# this engine builds the same requests itself (bench.offline: the same workload code and seed).
# Parts, always run in this order (default: all):
#   random   random prompts of 480 + 32 tokens, 128 out
#              sglang       plain | standalone (two-model: Qwen3-0.6B proposes a chain of 4) |
#                           eagle3 (the Tengyunw EAGLE-3 head, chain of 4) |
#                           eagle3_auto (the same head in the draft shape sglang picks itself)
#              this engine  plain: no speculation, reference against fused operators in one process
#                           fused: two-model speculation with the 0.6B draft on the fused operators,
#                           gamma 2 / 4 / 6 in one process, prefix cache and overlap off
#            At cap 8 every sglang arm also decodes the natural prompts once and records the tokens
#            per round (--text-acceptance).
#   mtbench  MT-Bench questions in the chat format, each stopping at the end of its answer, capped at
#            256 tokens out: sglang plain | standalone | eagle3; this engine plain | fused
#   tree     the MT-Bench requests of caps 1, 8 and 32 (the files the mtbench part wrote, when it ran):
#            sglang eagle3 with each of the two heads (Tengyunw, AngelSlim) in three shapes -- the
#            chain (4,1,5) and the trees (3,4,8) and (5,8,32) (steps, top-k per step, draft tokens
#            verified). Speedups are against the mtbench part's plain arm at the same cap.
# A sglang run that fails is retried once (its two-model path fails now and then when it merges a
# running batch with a newly prefilled one; a run writes its rows only when it completes); one that
# fails again is a failed step, and the rest go on.
#
# Two more parts, run by autodl/m10_retest.sh in a later boot and never with the three above:
#   retest           the pairs whose two arms ran at clocks too far apart to decide, each arm as the
#                    sweeps and the tree part ran it. MT-Bench requests at cap 32: sglang plain, sglang
#                    eagle3 with the Tengyunw head in the tree (5,8,32), sglang eagle3 in its chain
#                    (4,1,5), this engine's two-model path on the fused operators (gamma 2 / 4 / 6) ->
#                    m10_12_retest_mtbench_sglang, m10_12_retest_tree, m10_12_retest_mtbench_ours_fused;
#                    then the random requests at cap 64: sglang standalone and eagle3_auto ->
#                    m10_12_retest_random_sglang
#   round_timelines  the random requests at cap 64: one timed run of this engine's two-model path at
#                    gamma 4 on the fused operators and one of sglang standalone (the same proposal
#                    length), each under nsys (CUDA and NVTX, graphs as single launches). This engine's
#                    is captured from its measure range; sglang's whole run is recorded (its scheduler
#                    is a child process) with bench.sglang_spec's measure range marking the timed run.
#                    Rows and timelines go to profiling: m10_12_round_ours_g4_c64,
#                    m10_12_round_sglang_standalone_c64.
#
#   bash autodl/m10_12.sh [random] [mtbench] [tree]  |  bash autodl/m10_12.sh [retest] [round_timelines]
#
# Before anything runs: both EAGLE-3 heads (EAGLE3_HEADS in bench/sglang_spec.py) checked file by
# file against autodl/weights.sha256 -- if either is missing or differs, nothing else runs and the
# exit is non-zero --, the preflight (this engine's environment against uv.lock, sglang's against its
# image's package list), the MT-Bench prompts in the cache, and the anchor of the fused path with its
# speculative case on the 8B target (tests/test_fused.py), which must pass with nothing skipped.
# M10_ANCHORED=1 (set by autodl/m10_retest.sh once its anchors stage, which runs this test, has passed
# in this boot): the anchor is not run again here.
# REHEARSAL=1: no anchor, one timed run per arm, cap 1 only; the tree part only the Tengyunw head in
# (4,1,5); retest and round_timelines at cap 1. DRY=1 prints the commands (autodl/m10_lib.sh). Every file written to RESULTS is named
# m10_12_*; the request files go to $DATA/cache.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-random mtbench tree}
part() { [[ " $PARTS " == *" $1 "* ]]; }
for p in $PARTS; do
  case $p in random|mtbench|tree|retest|round_timelines) ;; *) echo "unknown part $p (random, mtbench, tree, retest, round_timelines)"; exit 2;; esac
done
if { part retest || part round_timelines; } && { part random || part mtbench || part tree; }; then
  echo "retest and round_timelines run apart from random, mtbench and tree (their files are kept apart)"; exit 2
fi

POOL=65536 SG=sglang-v0.5.10
CAPS="1 2 4 8 16 32 64" TREE_CAPS="1 8 32" TREE_HEADS="tengyunw angelslim" TREE_SHAPES="4,1,5 3,4,8 5,8,32"
RT_CAP=32 RT_RANDOM_CAP=64 TL_CAP=64
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 CAPS=1 TREE_CAPS=1 TREE_HEADS=tengyunw TREE_SHAPES=4,1,5 RT_CAP=1 RT_RANDOM_CAP=1 TL_CAP=1
fi
RUN_ID=$(date +%Y%m%dT%H%M%S)
LOG=$LOGS/m10_12_$RUN_ID.log
exec > >(tee -a "$LOG") 2>&1
el "m10_12: parts $PARTS; caps $CAPS (tree $TREE_CAPS); pool $POOL; rounds $ROUNDS${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"

# step, and whether it passed.
ok() { local n=${#FAILED[@]}; step "$@"; [ ${#FAILED[@]} -eq "$n" ]; }

# ---------------------------------------------------------------- the heads
# head_repos: "NAME REPOSITORY" per EAGLE-3 head, read from bench/sglang_spec.py without importing it.
head_repos() {
  python3 -c 'import ast, sys
for node in ast.parse(open(sys.argv[1]).read()).body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "EAGLE3_HEADS" for t in node.targets):
        for name, (repo, _rev) in ast.literal_eval(node.value).items():
            print(name, repo)' "$REPO/bench/sglang_spec.py"
}
verify_head() {  # verify_head REPOSITORY: every file weights.sha256 lists for it, present and matching
  if [ -n "$DRY" ]; then dry bash "$HERE/weights.sh" --verify "$1"; return 0; fi
  bash "$HERE/weights.sh" --verify "$1"
}
HEADS=$(head_repos) || HEADS=""
[ -n "$HEADS" ] || { el "no EAGLE-3 heads read from bench/sglang_spec.py: nothing measured"; FAILED+=("heads"); finish; }
while read -r name repo; do
  step "EAGLE-3 head $name ($repo) against autodl/weights.sha256" verify_head "$repo"
done <<< "$HEADS"
if [ ${#FAILED[@]} -gt 0 ]; then el "an EAGLE-3 head is missing or differs from its pinned files (above): nothing measured"; finish; fi

# ---------------------------------------------------------------- before measuring
m9_preflight "$SG"
if part mtbench || part tree || part retest; then
  must "mt-bench in the cache" ms python -c "from bench import mtbench; print('  questions', len(mtbench.questions()))"
fi
anchor() {
  local alog=$LOGS/m10_12_anchor_$RUN_ID.log rc
  local cmd=(ms env MINISERVE_SPEC_ANCHOR_TARGET=8B python -m pytest -q -s -p no:cacheprovider tests/test_fused.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -5
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -n "$REHEARSAL" ]; then
  el "rehearsal: no anchor"
elif [ -n "${M10_ANCHORED:-}" ]; then
  el "anchor: run by this boot's anchors stage (M10_ANCHORED), not again"
else
  must "anchor: fused path, speculative case on the 8B target with the 0.6B draft (tests/test_fused.py)" anchor
fi

# ---------------------------------------------------------------- shared pieces
OURS=(--model 8B --kv-pool-tokens "$POOL" --rounds "$ROUNDS" --attn-workspace-mb 512 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS")
TWO_MODEL=(--spec-draft 0.6B --disable-radix --disable-overlap --ablate spec --arms spec_g2 spec_g4 spec_g6 --fused-ops)
# wl NAME: OURS_WL = this engine's workload arguments, DUMP_WL = the same workload for the dump
# (random: the dump's defaults, 480 + 32 tokens, 128 out).
wl() {
  case $1 in
    random) OURS_WL=(--workload unique --prefix-len 480 --suffix-len 32 --output-len 128); DUMP_WL=();;
    mtbench) OURS_WL=(--workload mtbench --output-len 256); DUMP_WL=(--workload mtbench --output-len 256);;
  esac
}
# cap N: CAP = running cap N with graphs to N and max(4N, 8) requests arriving at once; REQS = that count.
cap() { REQS=$(( $1 * 4 > 8 ? $1 * 4 : 8 )); CAP=(--max-running "$1" --cuda-graph-max-bs "$1" --groups "$REQS" --per-group 1); }

# requests W N: WL = the file of workload W's requests at cap N, written once per run (DUMP_WL from
# wl W); a later part asking for the same file reuses it. Fails if it could not be written.
mkdir -p "$DATA/cache"
declare -A DUMPED=()
requests() {
  local w=$1 n=$2
  WL=$DATA/cache/m10_12_${w}_c$n${REHEARSAL:+.rehearsal}.json
  case ${DUMPED[$w.$n]:-} in ok) return 0;; failed) return 1;; esac
  cap "$n"; rm -f "$WL"
  if ok "$w, cap $n: requests as token ids" ms python -m bench.sglang_spec dump --out "$WL" --max-running "$n" \
      --requests "$REQS" "${DUMP_WL[@]}"; then DUMPED[$w.$n]=ok; else DUMPED[$w.$n]=failed; return 1; fi
}

sg_run() {  # sg_run WORKLOAD_FILE ARM CAP OUT [more args]
  local wl=$1 arm=$2 n=$3 out=$4; shift 4
  in_env "$SG" env PYTHONPATH="$REPO" python -m bench.sglang_spec run --workload "$wl" --arm "$arm" --max-running "$n" \
    --kv-pool-tokens "$POOL" --rounds "$ROUNDS" --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --out "$out" \
    --results-dir "$RESULTS" "$@"
}
# sg_free: sglang runs its scheduler and detokenizer in child processes; none may outlive a run, and
# the memory must be back before the next one (stop_server: SIGTERM, then SIGKILL).
sg_free() {
  [ -n "$DRY" ] && return 0
  SERVER_PATTERNS='sglang::|bench\.sglang_spec' stop_server
}
sg_try() { sg_run "$@" || { sg_free; el "  retrying once"; sg_run "$@"; }; }
# sg_cell DESC CMD...: one sglang cell as a step; a cell that still fails after its retry is listed
# as missing instead of failing the piece (every other cell of this boot stays valid), as cells of
# the cluster run were missing (standalone at caps 2 and 4).
SG_MISSING=()
sg_cell() {
  local n=${#FAILED[@]}
  step "$@"
  if [ ${#FAILED[@]} -gt "$n" ]; then SG_MISSING+=("${FAILED[-1]}"); unset 'FAILED[-1]'; fi
}

# sweep W SGLANG_ARM...: workload W at every cap -- its requests, this engine's two processes, then
# each sglang arm on the same requests.
sweep() {
  local w=$1 n arm have extra=(); shift
  wl "$w"
  for n in $CAPS; do
    if requests "$w" "$n"; then have=1; else have=0; fi
    cap "$n"
    step "$w, cap $n: this engine, plain (reference and fused operators)" ms python -m bench.offline "${OURS[@]}" \
      "${OURS_WL[@]}" "${CAP[@]}" --ablate fused_ops --out "m10_12_${w}_ours_plain"
    step "$w, cap $n: this engine, two-model on the fused operators (gamma 2 / 4 / 6)" ms python -m bench.offline \
      "${OURS[@]}" "${OURS_WL[@]}" "${CAP[@]}" "${TWO_MODEL[@]}" --out "m10_12_${w}_ours_fused"
    [ "$have" = 1 ] || { el "$w, cap $n: no requests file, sglang arms not run"; continue; }
    for arm in "$@"; do
      extra=(); [ "$w" = random ] && [ "$n" = 8 ] && extra=(--text-acceptance)
      sg_cell "$w, cap $n: sglang $arm" sg_try "$WL" "$arm" "$n" "m10_12_${w}_sglang" "${extra[@]}"
      sg_free
    done
  done
}

# ---------------------------------------------------------------- parts
if part random; then sweep random plain standalone eagle3 eagle3_auto; fi
if part mtbench; then sweep mtbench plain standalone eagle3; fi
if part tree; then
  wl mtbench
  for n in $TREE_CAPS; do
    requests mtbench "$n" || { el "tree, cap $n: no requests file, not run"; continue; }
    for h in $TREE_HEADS; do
      for shape in $TREE_SHAPES; do
        sg_cell "tree, cap $n: sglang eagle3, $h head, shape $shape" sg_try "$WL" eagle3 "$n" m10_12_tree \
          --eagle-head "$h" --tree "$shape"
        sg_free
      done
    done
  done
fi

if part retest; then
  wl mtbench
  if requests mtbench "$RT_CAP"; then
    sg_cell "retest, mtbench, cap $RT_CAP: sglang plain" sg_try "$WL" plain "$RT_CAP" m10_12_retest_mtbench_sglang
    sg_free
    sg_cell "retest, mtbench, cap $RT_CAP: sglang eagle3, tengyunw head, shape 5,8,32" sg_try "$WL" eagle3 "$RT_CAP" \
      m10_12_retest_tree --eagle-head tengyunw --tree 5,8,32
    sg_free
    sg_cell "retest, mtbench, cap $RT_CAP: sglang eagle3" sg_try "$WL" eagle3 "$RT_CAP" m10_12_retest_mtbench_sglang
    sg_free
  else
    el "retest, mtbench, cap $RT_CAP: no requests file, sglang not run"; FAILED+=("retest mtbench requests")
  fi
  cap "$RT_CAP"
  step "retest, mtbench, cap $RT_CAP: this engine, two-model on the fused operators (gamma 2 / 4 / 6)" ms python -m bench.offline \
    "${OURS[@]}" "${OURS_WL[@]}" "${CAP[@]}" "${TWO_MODEL[@]}" --out m10_12_retest_mtbench_ours_fused
  wl random
  if requests random "$RT_RANDOM_CAP"; then
    for arm in standalone eagle3_auto; do
      sg_cell "retest, random, cap $RT_RANDOM_CAP: sglang $arm" sg_try "$WL" "$arm" "$RT_RANDOM_CAP" m10_12_retest_random_sglang
      sg_free
    done
  else
    el "retest, random, cap $RT_RANDOM_CAP: no requests file, sglang not run"; FAILED+=("retest random requests")
  fi
fi

if part round_timelines; then
  # One timed run each, graphs recorded as single launches (a round is a handful of them); the
  # rows go next to the timelines, not into results.
  NSYS=$(command -v nsys || echo nsys)
  NS=(profile -t "cuda,nvtx" --cuda-graph-trace=graph --cuda-memory-usage=false -f true)
  wl random
  cap "$TL_CAP"
  step "round timeline, cap $TL_CAP: this engine, two-model gamma 4 on the fused operators" ms "$NSYS" "${NS[@]}" \
    --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m10_12_round_ours_g4_c$TL_CAP" \
    python -m bench.offline --model 8B --kv-pool-tokens "$POOL" --rounds 1 --attn-workspace-mb 512 --warmup-min-s 30 \
      --warmup-max-s "$WARMUP_MAX_S" --results-dir "$PROF" "${OURS_WL[@]}" "${CAP[@]}" --spec-draft 0.6B --disable-radix \
      --disable-overlap --ablate spec --arms spec_g4 --fused-ops --out "m10_12_round_ours_g4_c${TL_CAP}_rows"
  if requests random "$TL_CAP"; then
    step "round timeline, cap $TL_CAP: sglang standalone (whole run recorded)" in_env "$SG" env PYTHONPATH="$REPO" \
      "$NSYS" "${NS[@]}" -o "$PROF/m10_12_round_sglang_standalone_c$TL_CAP" \
      python -m bench.sglang_spec run --workload "$WL" --arm standalone --max-running "$TL_CAP" --kv-pool-tokens "$POOL" \
        --rounds 1 --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --out "m10_12_round_sglang_standalone_c${TL_CAP}_rows" \
        --results-dir "$PROF"
    sg_free
  else
    el "round timeline, cap $TL_CAP: no requests file, sglang not run"; FAILED+=("round timeline requests")
  fi
fi

MISSING_OUT=m10_12_missing_cells.txt; part retest && MISSING_OUT=m10_12_retest_missing_cells.txt
if [ ${#SG_MISSING[@]} -gt 0 ]; then
  printf '%s\n' "${SG_MISSING[@]}" > "$RESULTS/$MISSING_OUT"
  el "sglang cells missing after one retry (${#SG_MISSING[@]}, listed in $RESULTS/$MISSING_OUT): ${SG_MISSING[*]}"
fi
finish
