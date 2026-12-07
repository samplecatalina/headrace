#!/usr/bin/env bash
# The feature ablations on one H800 instance.
#
#   http      genai-bench, D(1024,256), concurrency 32 / 256, one server per arm: decode CUDA Graph
#             on / off, overlap scheduling on / off, chunked prefill 2048 / off. Each pair runs
#             ROUNDS rounds (default 5), on and off alternating (on off, off on, ...). The server
#             settings are those the cluster ablations ran with, as their sidecars record them
#             (results/l40s/m4_2_{cuda_graph,overlap,chunked}.*.sidecar.json: pool 345,264
#             tokens, prefill budget 8,192, chunks of 2,048, 256 running, graphs to 256, FCFS),
#             given explicitly so the larger GPU does not change them.
#   overlap   engine level: overlap on / off alternating in one process (bench.offline --ablate
#             overlap), Qwen3-0.6B and Qwen3-8B at running caps 8 / 32 / 128, the pool pinned
#             (psc/m5_7_overlap.sbatch's caliber), ROUNDS rounds.
#   timelines nsys timelines of the engine-level overlap pair at cap 32 for each model, as
#             psc/m5_7_overlap.sbatch took them on the other platforms.
#
#   bash autodl/m9_3.sh [http] [overlap] [timelines]      (default: all three)
# Rehearsal knobs: MODEL (0.6B), MODELS ("0.6B 8B"), CAPS, POOL, CONCURRENCY, MAX_TIME, MAX_REQUESTS,
# WARMUP_S, PAIRS ("graph overlap chunked").
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
PARTS=${*:-http overlap timelines}
part() { [[ " $PARTS " == *" $1 "* ]]; }
MODEL=${MODEL:-0.6B} MODELS=${MODELS:-"0.6B 8B"} CAPS=${CAPS:-"8 32 128"} PAIRS=${PAIRS:-"graph overlap chunked"}
POOL=${POOL:-345264} CONCURRENCY=${CONCURRENCY:-"32 256"} MAX_TIME=${MAX_TIME:-2} MAX_REQUESTS=${MAX_REQUESTS:-4096} WARMUP_S=${WARMUP_S:-30}
LOG=$LOGS/m9_3_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "m9_3: $PARTS; pairs $PAIRS; models $MODELS; caps $CAPS"
m9_preflight genai-bench-0.0.5
MODEL_DIR=$(model_dir "$MODEL") || exit 1

BASE=(--model "$MODEL" --kv-pool-tokens "$POOL" --max-prefill-tokens 8192 --schedule-policy fcfs --max-running 256)
LOADARGS=(--tokenizer "$MODEL_DIR" --concurrency $CONCURRENCY --scenario "D(1024,256)"
          --max-time-per-run "$MAX_TIME" --max-requests-per-run "$MAX_REQUESTS" --warmup-s "$WARMUP_S")
arm_flags() {  # the server flags of one arm
  case $1 in
    graph_on|overlap_on) echo "--cuda-graph-max-bs 256 --chunked-prefill-size 2048";;
    graph_off) echo "--disable-cuda-graph --chunked-prefill-size 2048";;
    overlap_off) echo "--cuda-graph-max-bs 256 --chunked-prefill-size 2048 --disable-overlap";;
    chunk_2048) echo "--cuda-graph-max-bs 256 --chunked-prefill-size 2048";;
    chunk_off) echo "--cuda-graph-max-bs 256 --chunked-prefill-size 0";;
  esac
}
http_arm() {  # http_arm LABEL OUT
  local slog=$LOGS/m9_3_server_${1}_$(date +%H%M%S).log
  el "  $1"
  start_miniserve "$slog" "${BASE[@]}" $(arm_flags "$1") || { FAILED+=("$1"); return 0; }
  serving_run "$1" miniserve "$slog" "$2" "$LOGS/m9_3_preflight.json" "${LOADARGS[@]}" \
    || { el "    load generator failed"; FAILED+=("$1"); }
}

if part http; then
  stop_server
  must "conditions (GPU idle)" load python -m bench.sidecar "$LOGS/m9_3_preflight.json"
  for pair in $PAIRS; do
    case $pair in
      graph) arms="graph_on graph_off"; out=m9_3_cuda_graph;;
      overlap) arms="overlap_on overlap_off"; out=m9_3_overlap;;
      chunked) arms="chunk_2048 chunk_off"; out=m9_3_chunked;;
      *) el "unknown pair $pair"; FAILED+=("$pair"); continue;;
    esac
    for r in $(seq 1 "$ROUNDS"); do
      el "$pair, round $r of $ROUNDS"
      for a in $(rotation "$r" $arms); do http_arm "$a" "$out"; done
    done
  done
  stop_server
fi

if part overlap; then
  C="--workload unique --prefix-len 480 --suffix-len 32 --output-len 256 --rounds $ROUNDS --ablate overlap --results-dir $RESULTS"
  for model in $MODELS; do
    extra=""; [ "$model" = 8B ] && extra="--attn-workspace-mb 512 --warmup-max-s 300"
    for n in $CAPS; do
      pool=$(( n * 768 > 32768 ? n * 768 : 32768 ))
      S="--model $model --max-running $n --cuda-graph-max-bs $n --groups $(( n * 4 )) --per-group 1 --kv-pool-tokens $pool"
      step "overlap, $model, cap $n" ms python -m bench.offline $C $S $extra --out m9_3_overlap_engine
    done
  done
fi

if part timelines; then
  # The overlap timelines of psc/m5_7_overlap.sbatch on this GPU: engine level, cap 32, overlap
  # on / off, one process per arm, with OS runtime calls so the host side of a step shows. They
  # are read for shape (host gaps between decode steps), not magnitude; the rows go next to the
  # reports in PROF, not into RESULTS.
  C="--workload unique --prefix-len 480 --suffix-len 32 --output-len 256 --rounds 1 --ablate overlap --results-dir $PROF"
  for model in $MODELS; do
    extra=""; [ "$model" = 8B ] && extra="--attn-workspace-mb 512 --warmup-max-s 300"
    S="--model $model --max-running 32 --cuda-graph-max-bs 32 --groups 128 --per-group 1 --kv-pool-tokens 32768"
    for arm in overlap_on overlap_off; do
      step "timeline, $model, cap 32, $arm" ms nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=false \
        --capture-range=nvtx --nvtx-capture=measure --capture-range-end=stop -o "$PROF/m9_3_${model}_${arm}" -f true \
        python -m bench.offline $C $S $extra --arms $arm --out "m9_3_${model}_${arm}_rows"
    done
  done
fi

[ -n "$SELFSTOP" ] && selfstop m9_3_
finish
