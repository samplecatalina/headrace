#!/usr/bin/env bash
# Admission and preemption against mini-sglang (commit 9a91cfa) at the scale of an 80 GB card, on
# one H800 instance, Qwen3-0.6B: the same requests, as token ids, replayed through this engine
# (reference and fused operators, one process alternating them) and through mini-sglang's own
# offline entry point, in its own reference environment (autodl/ref/minisgl-9a91cfa.*).
#
# One pool for both engines and both running caps, POOL6, computed from the calibration by
# bench/m10_plan.py (piece m10_6): 0.99 of the smallest of the full pools at cap 1024 with graphs
# to 512 -- this engine on either operator path, and the pool mini-sglang sizes for itself. Equal
# pools leave the admission policies as the difference. Five workloads, first sized for a
# 32,768-token pool, have their group counts (and mixed's long-request count) multiplied by
# SCALE6 = POOL6 / 32768, so that each keeps its demand per pool:
#   unique   prompts of 128 random tokens, nothing shared; 96 out
#   chat     natural short-answer questions in the chat format, each stopping at the end of its
#            answer; 512 tokens declared out (the cap)
#   chat128  the same with a cap of 128
#   mixed    short prompts (128 tokens, 32 out) with long ones among them (512 tokens, 256 out)
#   cold     groups sharing a 96-token prefix (+32 of their own), a quarter of the requests asking
#            for 256 tokens and the rest for 32 (the policy workload)
# Two running caps on that pool, both engines set alike: 256 (graphs to 256, the earlier setting)
# and 1024 (graphs to 512): 256 running requests may leave a pool this size unfilled, and at 1024
# the pool constrains admission again. mini-sglang's prefix cache is cleared before every timed run
# on chat, chat128 and cold.
#
# Per workload the requests are written once (they do not depend on the cap). Per cap: ours,
# blueprint, blueprint, ours, ... for ROUNDS processes each (default 5), 3 timed runs inside every
# process, 30 s of warm-up; then one comparison table per operator arm, written under
# m10_6_bp_<workload>_c<cap>.
#
#   bash autodl/m10_6.sh [WORKLOAD ...]        (default: unique chat chat128 mixed cold)
#
# Before anything is measured: the workload parameters, the preflight (this engine's environment
# against uv.lock, mini-sglang's against its image's package list), and the anchor of both
# operator paths on 0.6B (tests/test_fused.py); nothing runs if one of them fails.
# REHEARSAL=1: no anchor; one pair of processes per workload and cap, one timed run each; group
# counts and mixed's long-request count divided by 16 (at least 1). DRY=1: commands are printed,
# not run (autodl/m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
RUN_ID=$(date +%Y%m%dT%H%M%S)
LOG=$LOGS/m10_6_$RUN_ID.log
exec > >(tee -a "$LOG") 2>&1
WORKLOADS=${*:-unique chat chat128 mixed cold}
CAPS="256 1024"
BP=minisgl-9a91cfa
INNER_ROUNDS=3 WARMUP_MIN_S=30 SHRINK=1
if [ -n "$REHEARSAL" ]; then ROUNDS=1 INNER_ROUNDS=1 SHRINK=16; fi

el "m10_6: $WORKLOADS; caps $CAPS; $ROUNDS process(es) per side${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
must "workload parameters" plan m10_6
m9_preflight "$BP"

# anchor: both operator paths on 0.6B, in this boot; must pass with nothing skipped.
anchor() {
  local alog=$LOGS/m10_6_anchor_$RUN_ID.log rc
  local cmd=(python -m pytest -q -s -p no:cacheprovider tests/test_fused.py)
  [ -n "$DRY" ] && { ms "${cmd[@]}"; return 0; }
  ms "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -z "$REHEARSAL" ]; then must "anchor: both operator paths, 0.6B (tests/test_fused.py)" anchor
else el "rehearsal: no anchor"; fi

# The scaled counts; a rehearsal divides them by 16.
shrunk() { local n=$(( $1 / SHRINK )); echo $(( n > 0 ? n : 1 )); }
G_UNIQUE=$(shrunk "$G6_UNIQUE") G_CHAT=$(shrunk "$G6_CHAT") G_MIXED=$(shrunk "$G6_MIXED")
LONG_MIXED=$(shrunk "$LONG6_MIXED") G_COLD=$(shrunk "$G6_COLD")
el "pool $POOL6 tokens (scale $SCALE6); groups: unique $G_UNIQUE, chat $G_CHAT, mixed $G_MIXED (+$LONG_MIXED long), cold $G_COLD"

# set_workload NAME: W = the workload flags, the same for bench/offline.py and bench.blueprint dump.
set_workload() {
  case $1 in
    unique) W=(--workload unique --groups "$G_UNIQUE" --per-group 16 --prefix-len 96 --suffix-len 32 --output-len 96);;
    chat) W=(--workload chat --groups "$G_CHAT" --per-group 16 --prefix-len 1024 --suffix-len 64 --output-len 512);;
    chat128) W=(--workload chat --groups "$G_CHAT" --per-group 16 --prefix-len 1024 --suffix-len 64 --output-len 128);;
    mixed) W=(--workload mixed --groups "$G_MIXED" --per-group 16 --short-len 128 --output-len 32
              --num-long "$LONG_MIXED" --long-len 512 --long-output-len 256);;
    cold) W=(--workload policy --groups "$G_COLD" --per-group 16 --prefix-len 96 --suffix-len 32
             --short-output-len 32 --long-output-len 256 --long-fraction 0.25);;
    *) return 1;;
  esac
}
bp() { in_env "$BP" env PYTHONPATH="$REPO" python -m bench.blueprint "$@"; }
ok() { local n=${#FAILED[@]}; step "$@"; [ ${#FAILED[@]} -eq "$n" ]; }   # step, and whether it passed

W=()
mkdir -p "$DATA/cache"
for w in $WORKLOADS; do
  set_workload "$w" || { el "unknown workload $w"; FAILED+=("$w"); continue; }
  wl=$DATA/cache/m10_6_w_$w${REHEARSAL:+.rehearsal}.json clear=()
  case $w in chat|chat128|cold) clear=(--clear-cache-each-run);; esac
  rm -f "$wl"
  ok "$w: requests as token ids" bp dump --out "$wl" "${W[@]}" || continue
  for cap in $CAPS; do
    gbs=$(( cap < 512 ? cap : 512 )) out=m10_6_bp_${w}_c$cap
    for r in $(seq 1 "$ROUNDS"); do
      for side in $(rotation "$r" ours blueprint); do
        if [ "$side" = ours ]; then
          step "$w, cap $cap, round $r: this engine" ms python -m bench.offline --model 0.6B --max-running "$cap" \
            --kv-pool-tokens "$POOL6" --chunked-prefill-size 8192 --cuda-graph-max-bs "$gbs" \
            --warmup-min-s "$WARMUP_MIN_S" --warmup-max-s "$WARMUP_MAX_S" --rounds "$INNER_ROUNDS" --ablate fused_ops \
            --results-dir "$RESULTS" \
            "${W[@]}" --out "$out"
        else
          step "$w, cap $cap, round $r: mini-sglang" bp run --workload "$wl" --out "$out" --rounds "$INNER_ROUNDS" \
            --kv-pool-tokens "$POOL6" --max-running "$cap" --cuda-graph-max-bs "$gbs" \
            --warmup-min-s "$WARMUP_MIN_S" --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS" "${clear[@]}"
        fi
      done
    done
    for arm in fused_off fused_on; do
      step "$w, cap $cap: table, $arm" bp table --out "$out" --arm "$arm" --results-dir "$RESULTS"
    done
  done
done
finish
