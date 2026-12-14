#!/usr/bin/env bash
# Scheduling policies (fcfs, sjf, cache-aware) on one H800 instance, Qwen3-0.6B on the reference
# operators: the cluster's two policy measurements copied as they were, then the policy workload
# at seven loads on one pool near the full pool.
#
#   l40s_engine  the engine-level sweep of psc/m4_2_policy.sbatch: bench.offline --workload policy
#                --ablate policy, the three arms alternating for ROUNDS rounds (default 5) in one
#                process per pool, at the engine's defaults (64 running, graphs to 64, chunks of
#                2,048, prefill budget 8,192) as the cluster ran it:
#                  m10_7_policy_large  64 groups of 8, pools 40,960 / 102,400 / 353,936 tokens
#                                      (353,936 is the whole pool the cluster's card had, pinned so
#                                      that the rows are the same workload);
#                  m10_7_policy_small  bench/offline.py's default workload (8 groups of 8 sharing
#                                      1,024 tokens, 64 of their own; its long outputs, 16 tokens,
#                                      are shorter than its short ones, 32, as on the cluster),
#                                      pools 6,144 / 8,192 / 16,384 / 40,960.
#   l40s_http    the serving measurement of psc/m4_2.sbatch (schedule policy against pool size):
#                one server per arm, 256 running, graphs to 256, pools 40,960 and 102,400;
#                genai-bench D(1024,256) at concurrency 256, 2 minutes (the first 30 s discarded),
#                at most 4,096 requests. For each pool the three policies alternate for ROUNDS
#                rounds (fcfs sjf cache, cache sjf fcfs, ...); arms are labelled <policy>_<pool>
#                -> m10_7_policy_http.
#   scaled       the policy workload of the laptop-GPU runs (groups of 8 sharing 512 tokens, 32 of
#                their own; a quarter of the requests 512 tokens out, the rest 32; all arriving at
#                once) at 1,024 running, graphs to 512, one pool POOL7 for every load. The load
#                rho_on = (groups x prefix + requests x suffix + all output) / pool takes the
#                values 5.24 3.93 2.75 1.97 1.50 1.10 0.32 (tags R524 ... R032), one process per
#                load, three arms alternating for ROUNDS rounds -> m10_7_policy_scaled. POOL7 and
#                the group counts G7_<tag> come only from the calibration, through `plan m10_7`
#                (bench/m10_plan.py).
#
# Two more parts, run by autodl/m10_retest.sh in a later boot (each alone):
#   extra        the scaled workload at the loads added later (RHOS7_EXTRA: 0.60 and 0.80, tags R060
#                R080), one process per load, the same settings and three arms -> m10_7_policy_extra
#   stepkv       the scaled workload at load 1.10 (R110), one process per policy (cache, fcfs), one
#                round, under nsys (CUDA and NVTX, graphs as single launches, the measured range only),
#                with bench.offline --step-kv-log; bench.nsys_window --per-step then writes every
#                step's GPU time, joined to the KV log on the step index (as m10_11.sh a2 does) ->
#                m10_7_stepkv_scaled_<policy>.csv, m10_7_stepattn_scaled_<policy>.csv; the timelines
#                and throughput rows go to profiling (m10_7_stepkv_scaled_<policy>*)
#
#   bash autodl/m10_7.sh [l40s_engine] [l40s_http] [scaled]      (default: all three, in this order)
#   bash autodl/m10_7.sh extra | stepkv
#
# Every measured bench.offline process warms up for at least 30 s. Before anything is measured, in
# this boot: preflight, the load generator's environment (when l40s_http runs), the parameters
# (when scaled runs) and the anchor of the batched engine on the reference operators
# (tests/test_engine.py); if any fails, nothing is measured and the script exits non-zero.
# M10_ANCHORED=1 (set by autodl/m10_retest.sh once its anchors stage, which runs this test, has passed
# in this boot): the anchor is not run again here.
# REHEARSAL=1: no anchor, one round; extra and stepkv with a sixteenth of their groups (at least one); l40s_engine only the large workload at 40,960; l40s_http only
# the 40,960 pool, each policy once, 1 minute (5 s discarded) and at most 64 requests; scaled only
# the R197 load with a sixteenth of its groups (at least one). DRY=1 expands without running
# (autodl/m10_lib.sh). Every file written to RESULTS and PROF is named m10_7_*.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PARTS=${*:-l40s_engine l40s_http scaled}
part() { [[ " $PARTS " == *" $1 "* ]]; }
POLICIES="fcfs sjf cache"
if [ -n "$REHEARSAL" ]; then
  ROUNDS=1 LARGE_POOLS="40960" SMALL_POOLS="" HTTP_POOLS="40960" MAX_TIME=1 MAX_REQUESTS=64 WARMUP_S=5 CONC=32
else
  LARGE_POOLS="40960 102400 353936" SMALL_POOLS="6144 8192 16384 40960" HTTP_POOLS="40960 102400"
  MAX_TIME=2 MAX_REQUESTS=4096 WARMUP_S=30 CONC=256
fi
LOG=$LOGS/m10_7_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
for p in $PARTS; do
  case $p in l40s_engine|l40s_http|scaled|extra|stepkv) ;; *) el "unknown part $p (l40s_engine, l40s_http, scaled, extra, stepkv)"; exit 2;; esac
done
el "m10_7: $PARTS; rounds $ROUNDS${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
CHECK_ENVS=(); part l40s_http && CHECK_ENVS+=(genai-bench-0.0.5)
m9_preflight "${CHECK_ENVS[@]}"
if part scaled || part extra || part stepkv; then must "workload parameters (plan m10_7)" plan m10_7; fi

# anchor: tests/test_engine.py on the reference operators, in this boot; it must pass with nothing
# failed or skipped.
anchor() {
  local alog=$LOGS/m10_7_anchor_engine.log rc
  local cmd=(ms python -m pytest -q -p no:cacheprovider tests/test_engine.py)
  [ -n "$DRY" ] && { "${cmd[@]}"; return 0; }
  "${cmd[@]}" > "$alog" 2>&1; rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
if [ -n "$REHEARSAL" ]; then
  el "rehearsal: no anchor"
elif [ -n "${M10_ANCHORED:-}" ]; then
  el "anchor: run by this boot's anchors stage (M10_ANCHORED), not again"
else
  must "anchor: tests/test_engine.py, reference operators" anchor
fi

if part l40s_engine; then
  C=(--workload policy --ablate policy --rounds "$ROUNDS" --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S" --results-dir "$RESULTS")
  for pool in $LARGE_POOLS; do
    step "l40s_engine, large, pool $pool" ms python -m bench.offline "${C[@]}" --groups 64 --per-group 8 \
      --kv-pool-tokens "$pool" --out m10_7_policy_large
  done
  for pool in $SMALL_POOLS; do
    step "l40s_engine, small, pool $pool" ms python -m bench.offline "${C[@]}" --kv-pool-tokens "$pool" --out m10_7_policy_small
  done
fi

# http_arm POLICY POOL: one server, one load (LOADARGS) -> m10_7_policy_http, label POLICY_POOL.
http_arm() {
  local label=$1_$2 slog
  slog=$LOGS/m10_7_server_${label}_$(date +%H%M%S).log
  el "  $label"
  start_miniserve "$slog" --model 0.6B --max-running 256 --cuda-graph-max-bs 256 --schedule-policy "$1" \
    --kv-pool-tokens "$2" || { FAILED+=("http $label"); return 0; }
  serving_run "$label" miniserve "$slog" m10_7_policy_http "$LOGS/m10_7_preflight.json" "${LOADARGS[@]}" \
    || { el "    load generator failed"; FAILED+=("http $label"); }
}
http_part() {
  local md pool r p
  md=$(model_dir 0.6B) || { el "no snapshot for 0.6B"; FAILED+=("http model"); return 0; }
  LOADARGS=(--tokenizer "$md" --concurrency "$CONC" --scenario "D(1024,256)" --max-time-per-run "$MAX_TIME"
            --max-requests-per-run "$MAX_REQUESTS" --warmup-s "$WARMUP_S")
  stop_server
  must "conditions before serving (GPU idle)" load python -m bench.sidecar "$LOGS/m10_7_preflight.json"
  for pool in $HTTP_POOLS; do
    for r in $(seq 1 "$ROUNDS"); do
      el "l40s_http, pool $pool, round $r of $ROUNDS"
      for p in $(rotation "$r" $POLICIES); do http_arm "$p" "$pool"; done
    done
  done
  stop_server
}
if part l40s_http; then http_part; fi

# The scaled workload's shape and settings (every part that runs it).
SCALED=(--workload policy --per-group 8 --prefix-len 512 --suffix-len 32 --short-output-len 32 --long-output-len 512
        --long-fraction 0.25 --max-running 1024 --cuda-graph-max-bs 512 --kv-pool-tokens "${POOL7:-}"
        --warmup-min-s 30 --warmup-max-s "$WARMUP_MAX_S")
groups_of() { local g=G7_$1 n; n=${!g}; [ -n "$REHEARSAL" ] && n=$((n / 16 > 0 ? n / 16 : 1)); echo "$n"; }
if part scaled; then
  tags=$RHOS7; [ -n "$REHEARSAL" ] && tags=R197
  for tag in $tags; do
    groups=$(groups_of "$tag")
    step "scaled, load $tag, $groups groups, pool $POOL7" ms python -m bench.offline "${SCALED[@]}" --ablate policy \
      --rounds "$ROUNDS" --results-dir "$RESULTS" --out m10_7_policy_scaled --groups "$groups"
  done
fi

if part extra; then
  for tag in $RHOS7_EXTRA; do
    groups=$(groups_of "$tag")
    step "extra, load $tag, $groups groups, pool $POOL7" ms python -m bench.offline "${SCALED[@]}" --ablate policy \
      --rounds "$ROUNDS" --results-dir "$RESULTS" --out m10_7_policy_extra --groups "$groups"
  done
fi

if part stepkv; then
  groups=$(groups_of R110)
  NSYS=$(command -v nsys || echo nsys)
  for pol in cache fcfs; do
    rep=$PROF/m10_7_stepkv_scaled_$pol
    step "stepkv: load R110, $groups groups, policy $pol, under nsys" ms "$NSYS" profile -t cuda,nvtx \
      --cuda-graph-trace=graph --cuda-memory-usage=false --capture-range=nvtx --nvtx-capture=measure \
      --capture-range-end=stop -o "$rep" -f true \
      python -m bench.offline "${SCALED[@]}" --groups "$groups" --rounds 1 --schedule-policy "$pol" \
      --step-kv-log "$RESULTS/m10_7_stepkv_scaled_$pol.csv" --results-dir "$PROF" --out "m10_7_stepkv_scaled_${pol}_rows"
    if [ -n "$DRY" ] || [ -f "$rep.nsys-rep" ]; then
      step "stepkv: per-step GPU time, policy $pol" ms python -m bench.nsys_window "$rep.nsys-rep" \
        --per-step "$RESULTS/m10_7_stepattn_scaled_$pol.csv" --json "$rep.window.json"
    else
      el "  no timeline $rep.nsys-rep: per-step export skipped"; FAILED+=("stepkv $pol: no timeline")
    fi
  done
fi

finish
