#!/usr/bin/env bash
# Timelines of the G2 cells: Nsight Systems windows, and Nsight Compute counters where the host
# allows them (g3_cells.tsv). One process per cell, each a step: a failed cell is reported and
# the rest still run.
#
#   bash autodl/g3.sh install     no GPU needed: Nsight Compute (NCU_PKGS) from NVIDIA's repository,
#                                 unless ncu is already on PATH
#   bash autodl/g3.sh [CELL ...]  preflight; the ncu probe (not fatal: a failure skips the ncu cells
#                                 and its output is kept in the log); the cells, in table order
#                                 (default: all but the optional ones at the end of the table)
#
# Environment: as g2.sh (MODEL, DRAFT, GPU, TRACE, CHAT_TRACE, CHAT_AGENTS, CHAT_TRAJ, P_FULL,
# ATTN_WS_MB, WARMUP_MIN_S, WARMUP_MAX_S, and for a rehearsal POOL_SCALE, POOL_CAP, TRAJ,
# MAX_CONTEXT), NCU_TIMEOUT_S (1800: a longer ncu cell is killed), PROF (profiling/h800: reports, the rows of the profiled runs, the window readings),
# WINDOW_SCALE (1: multiplies every --profile-window, for a rehearsal on a faster or slower setup),
# SELFSTOP (unset; 1: when the cells are done, copy PROF's m8_8 files and the logs to STORE, check
# the copies, wait GRACE_S and shut the instance down; not if the copy check fails).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
cd "$REPO"
export MODEL=${MODEL:-DR-Tulu-8B} DRAFT=${DRAFT:-0.6B} GPU=${GPU:-H800} P_FULL=${P_FULL:-160000} ATTN_WS_MB=${ATTN_WS_MB:-512}
export TRACE=${TRACE:-$DATA/traces/recorded.trace.jsonl} CHAT_TRACE=${CHAT_TRACE:-$DATA/traces/chat.trace.jsonl}
export CHAT_AGENTS=${CHAT_AGENTS:-119} CHAT_TRAJ=${CHAT_TRAJ:-422}
PROF=${PROF:-profiling/h800} LOGS=${LOGS:-$DATA/logs} CELLS=${CELLS:-$HERE/g3_cells.tsv}
POOL_SCALE=${POOL_SCALE:-1} POOL_CAP=${POOL_CAP:-} TRAJ=${TRAJ:-} MAX_CONTEXT=${MAX_CONTEXT:-} WARMUP_MIN_S=${WARMUP_MIN_S:-}
WARMUP_MAX_S=${WARMUP_MAX_S:-300} WINDOW_SCALE=${WINDOW_SCALE:-1}
NCU_PKGS=${NCU_PKGS:-cuda-nsight-compute-12-8}  # the toolkit's own: it supports every driver the toolkit does
NCU_TIMEOUT_S=${NCU_TIMEOUT_S:-1800}  # per ncu cell: the 4060 rehearsal's slowest took 24 min with its memory full
STORE=${STORE:-/root/autodl-fs/g3_results} GRACE_S=${GRACE_S:-360} SELFSTOP=${SELFSTOP:-}
# Without this, nsys only sees NVTX strings registered in advance, and "window" is not.
export NSYS_NVTX_PROFILER_REGISTER_ONLY=0
mkdir -p "$LOGS" "$PROF"
cmd=${1:-}
LOG=$LOGS/g3_${cmd:-cells}_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

ncu_install() {
  if command -v ncu >/dev/null; then ncu --version | tail -1; return 0; fi
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
  # setup.sh left NVIDIA's repository in the image's apt sources.
  $SUDO apt-get update -qq || return 1
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends $NCU_PKGS || return 1
  local bin
  bin=$(find /usr/local/cuda-12.8 /opt/nvidia -name ncu -type f -perm -u+x 2>/dev/null | head -1)
  [ -n "$bin" ] || { echo "  no ncu binary after installing $NCU_PKGS"; return 1; }
  $SUDO ln -sf "$bin" /usr/local/bin/ncu
  ncu --version | tail -1
}

if [ "$cmd" = install ]; then
  el "g3 install: $NCU_PKGS"
  step "nsight compute" ncu_install
  finish
fi

el "g3: commit $(git rev-parse --short HEAD), model $MODEL, draft $DRAFT, trace $TRACE, chat $CHAT_TRACE x$CHAT_AGENTS/$CHAT_TRAJ, profiling $PROF, image ${MINISERVE_IMAGE_ID:-unset}"
for f in "$TRACE" "$CHAT_TRACE"; do [ -f "$f" ] && el "  $(sha256sum "$f" | cut -c1-16) $f"; done

# Whether this host lets Nsight Compute read the counters. The output stays in the log: if it
# refuses, the error is what the decision on where else to count is made from.
NCU_OK=
ncu_probe() {
  command -v ncu >/dev/null || { echo "  no ncu on PATH (bash autodl/g3.sh install)"; return 1; }
  ncu --version | tail -1
  ncu --metrics gpu__time_duration.sum,dram__bytes_read.sum --launch-count 1 \
      python -c "import torch; x = torch.randn(4096, 4096, device='cuda'); x @ x; torch.cuda.synchronize()" \
      > "$LOGS/ncu_probe.txt" 2>&1
  local rc=$?
  sed 's/^/  | /' "$LOGS/ncu_probe.txt" | tail -25
  [ $rc = 0 ] && ! grep -q "ERR_NVGPUCTRPERM" "$LOGS/ncu_probe.txt" && grep "dram__bytes_read.sum" "$LOGS/ncu_probe.txt" | grep -q "[0-9]"
}

# Expand one table line: the ${VAR}s, the rehearsal scaling (as g2.sh) and the window scale.
cell_args() {
  local raw=$1 a=() out=() i v
  eval "a=($raw)"   # the table is ours
  for ((i = 0; i < ${#a[@]}; i++)); do
    v=${a[i]}
    case $v in
      --kv-pool-tokens) v=$(awk -v x="${a[i+1]}" -v s="$POOL_SCALE" -v c="$POOL_CAP" 'BEGIN { v = int(x * s / 16) * 16; if (c != "" && v > c + 0) v = c + 0; print v }')
                        out+=(--kv-pool-tokens "$v"); i=$((i + 1));;
      --trajectories) v=${a[i+1]}; [ -n "$TRAJ" ] && [ "$TRAJ" -lt "$v" ] && v=$TRAJ; out+=(--trajectories "$v"); i=$((i + 1));;
      --profile-window) v=$(awk -v w="${a[i+1]}" -v s="$WINDOW_SCALE" 'BEGIN { split(w, p, ":"); printf "%g:%g", p[1] * s, p[2] * s }')
                        out+=(--profile-window "$v"); i=$((i + 1));;
      *) out+=("$v");;
    esac
  done
  if [ -n "$TRAJ" ] && [[ " ${out[*]} " == *" --workload trace "* ]] && [[ " ${out[*]} " != *" --trajectories "* ]]; then out+=(--trajectories "$TRAJ"); fi
  if [ -n "$MAX_CONTEXT" ] && [[ " ${out[*]} " == *" --workload trace "* ]]; then out+=(--max-context "$MAX_CONTEXT"); fi
  [ -n "$WARMUP_MIN_S" ] && out+=(--warmup-min-s "$WARMUP_MIN_S")
  out+=(--warmup-max-s "$WARMUP_MAX_S")
  printf '%q ' "${out[@]}"
}

offline_cmd() {  # the bench/offline.py invocation of a cell, its rows next to the report
  echo "python -m bench.offline --model \"$MODEL\" --results-dir \"$PROF\" --attn-workspace-mb \"$ATTN_WS_MB\" --out \"m8_8_$1_rows\" $2"
}

run_cell() {
  local cell=$1 kind=$2 opts=$3 args=$4 rep=$PROF/m8_8_$1
  case $kind in
    graph|node)
      local extra=""; [ "$kind" = node ] && extra="--cuda-graph-trace=node"
      eval "nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=false $extra --capture-range=nvtx --nvtx-capture=window \
            --capture-range-end=stop -o \"$rep\" -f true $(offline_cmd "$cell" "$args")" || return 1
      [ -f "$rep.nsys-rep" ] || { echo "  no report written"; return 1; }
      # The reading, as a check that the window holds steps and GPU work; the export is rebuilt on demand.
      python -m bench.nsys_window "$rep.nsys-rep" --json "$rep.window.json" || return 1
      rm -f "$rep.sqlite";;
    ncu)
      [ -n "$NCU_OK" ] || { echo "  skipped: the ncu probe failed"; return 1; }
      eval "timeout $NCU_TIMEOUT_S ncu --nvtx $opts --kernel-name \"regex:gemm|gemv|nvjet|cutlass|xmma|Kernel2|Decode|Prefill\" \
            --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed \
            -o \"$rep\" -f $(offline_cmd "$cell" "$args")" || return 1
      [ -f "$rep.ncu-rep" ] || { echo "  no report written"; return 1; };;
    *) echo "  unknown kind $kind"; return 1;;
  esac
}

selfstop() {
  local files
  mkdir -p "$STORE" || return 1
  files=$(cd "$PROF" && ls | grep "^m8_8_")
  (cd "$PROF" && cp $files "$STORE/" && sha256sum $files > "$STORE/sha256.txt") || return 1
  cp -r "$LOGS" "$STORE/" || return 1
  (cd "$STORE" && sha256sum -c --quiet sha256.txt) || { el "copy check FAILED: not shutting down"; return 1; }
  touch "$STORE/COPIED"
  local grace=$GRACE_S; [ ${#FAILED[@]} -gt 0 ] && grace=$((GRACE_S * 5))
  el "copied $(echo $files | wc -w) files to $STORE, checksums match; shutdown in ${grace}s"
  sleep "$grace"
  /usr/bin/shutdown
}

must "preflight" bash autodl/preflight.sh --gpu "$GPU"
command -v nsys >/dev/null || { el "no nsys on PATH"; FAILED+=("nsys"); finish; }
el "ncu probe"
if ncu_probe; then NCU_OK=1; el "  ncu probe: ok"; else el "  ncu probe: FAILED (ncu cells skipped; output above and in $LOGS/ncu_probe.txt)"; fi
want=" $* "
n=0 optional=
while IFS=$'\t' read -r cell kind opts raw; do
  [[ "$cell" == "# Optional"* ]] && optional=1
  [ -z "$cell" ] || [ "${cell:0:1}" = "#" ] && continue
  if [ $# -gt 0 ]; then [[ "$want" != *" $cell "* ]] && continue; else [ -n "$optional" ] && continue; fi
  [ "$opts" = "-" ] && opts=
  if [ "$kind" = ncu ] && [ -z "$NCU_OK" ]; then el "cell $cell: skipped (no ncu counters)"; continue; fi
  args=$(cell_args "$raw") || { FAILED+=("$cell (arguments)"); continue; }
  el "cell $cell ($kind) -> $PROF/m8_8_$cell: ${opts:+$opts | }$args"
  step "cell $cell" run_cell "$cell" "$kind" "$opts" "$args"
  n=$((n + 1))
done < "$CELLS"
el "$n cell(s) run"
[ -n "$SELFSTOP" ] && selfstop
finish
