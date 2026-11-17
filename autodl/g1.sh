#!/usr/bin/env bash
# The first GPU session: acceptance of the machine, then the recording server.
#
#   bash autodl/g1.sh check     in order, stopping at the first failure:
#                               preflight; the C++ core; make env-check; the roofline (copy
#                               and GEMM rates, the denominators); the anchor for MODEL with
#                               DRAFT on the speculative path; decode and prefill baselines
#                               with the pool at its automatic size (the sidecar records the
#                               pool limit); whether nsys can trace kernels here (not fatal)
#   bash autodl/g1.sh serve     the server the agent records against, on 127.0.0.1:PORT (an SSH
#                               tunnel reaches it), pool P_FULL, a request log per start
#
# Environment: MODEL (DR-Tulu-8B), DRAFT (0.6B), GPU (H800), RESULTS (results/h800),
# ATTN_WS_MB (512: FlashInfer's scratch buffer in MiB; an 8B model overflows the 128 MiB default
# when the speculative engine captures its verify graphs), ANCHOR_EPS (1.5: the anchor's tolerance for
# divergences and teacher-forced margins; DR-Tulu-8B on the H800 reaches margins of 0.75 on correct
# code over 12,224 tokens where Qwen3-0.6B stays at 0.25, so the 0.6B value of 0.5 is doubled from the
# 8B's own maximum as it was from the 0.6B's), P_FULL (160000), PORT (30001), BIND (127.0.0.1: reachable through an SSH tunnel only), SAMPLING_DEFAULTS (model: fill what a request leaves out from
# the model's generation_config.json, as vLLM does by default; openai: leave the API defaults).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
cd "$REPO"
MODEL=${MODEL:-DR-Tulu-8B} DRAFT=${DRAFT:-0.6B} GPU=${GPU:-H800}
RESULTS=${RESULTS:-results/h800} P_FULL=${P_FULL:-160000} PORT=${PORT:-30001} BIND=${BIND:-127.0.0.1}
SAMPLING_DEFAULTS=${SAMPLING_DEFAULTS:-model} ATTN_WS_MB=${ATTN_WS_MB:-512} ANCHOR_EPS=${ANCHOR_EPS:-1.5}
LOGS=${LOGS:-$DATA/logs} RECORD=${RECORD:-$DATA/m8}
WARMUP_MIN_S=${WARMUP_MIN_S:-30}
mkdir -p "$LOGS" "$RECORD" "$RESULTS"
cmd=${1:-}
LOG=$LOGS/g1_${cmd:-none}_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "g1 $cmd: commit $(git rev-parse --short HEAD), model $MODEL, draft $DRAFT, results $RESULTS, image ${MINISERVE_IMAGE_ID:-unset}"

minicore() { python -c "import miniserve.cache._minicore" 2>/dev/null || make minicore >/dev/null; python -c "import miniserve.cache._minicore"; }
offline() { python -m bench.offline --model "$MODEL" --results-dir "$RESULTS" --warmup-min-s "$WARMUP_MIN_S" --attn-workspace-mb "$ATTN_WS_MB" "$@"; }
nsys_probe() {
  command -v nsys >/dev/null || { echo "  no nsys on PATH"; return 1; }
  # (nsys profile has no quiet flag in 2024.6 or 2026.1; nsys stats does)
  nsys profile -o "$LOGS/nsys_probe" --force-overwrite true --trace=cuda \
      python -c "import torch; x = torch.randn(4096, 4096, device='cuda'); [x @ x for _ in range(10)]; torch.cuda.synchronize()" || return 1
  # Into a file, then grep: under pipefail, grep -q closing the pipe early fails nsys stats
  # with SIGPIPE. --force-export: a stale .sqlite next to the report makes nsys stats refuse.
  nsys stats -q --force-export=true -r cuda_gpu_kern_sum "$LOGS/nsys_probe.nsys-rep" > "$LOGS/nsys_probe.txt" || return 1
  grep -i gemm "$LOGS/nsys_probe.txt"
}

case $cmd in
  check)
    must "preflight" bash autodl/preflight.sh --gpu "$GPU"
    nvidia-smi
    must "C++ core" minicore
    must "env-check" make env-check
    must "roofline" python -m bench.roofline --results-dir "$RESULTS" --warmup-min-s "$WARMUP_MIN_S"
    must "anchor ($MODEL, draft $DRAFT)" python -m miniserve.tools.anchor_check --model "$MODEL" --spec-draft "$DRAFT" --attn-workspace-mb "$ATTN_WS_MB" --eps "$ANCHOR_EPS" --out "$RESULTS/m8_4_anchor.json"
    must "decode baseline" offline --workload unique --groups 4 --per-group 8 --prefix-len 2048 --suffix-len 64 --output-len 256 --max-running 32 --rounds 3 --out m8_4_decode
    must "prefill baseline" offline --workload unique --groups 8 --per-group 8 --prefix-len 4096 --suffix-len 64 --output-len 1 --rounds 3 --out m8_4_prefill
    step "nsys traces kernels" nsys_probe
    finish;;
  serve)
    must "preflight" bash autodl/preflight.sh --gpu "$GPU"
    log=$RECORD/requests_$(date +%Y%m%dT%H%M%S).jsonl
    el "serving $MODEL on $BIND:$PORT, pool $P_FULL, sampling defaults $SAMPLING_DEFAULTS, request log $log"
    ( for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 2; done
      curl -s "http://127.0.0.1:$PORT/server_info" > "${log%.jsonl}.server_info.json" && el "server ready; /server_info saved" ) &
    exec python -m miniserve.server --model "$MODEL" --host "$BIND" --port "$PORT" --kv-pool-tokens "$P_FULL" --attn-workspace-mb "$ATTN_WS_MB" \
      --request-log "$log" --sampling-defaults "$SAMPLING_DEFAULTS";;
  *) echo "usage: bash autodl/g1.sh check|serve" >&2; exit 2;;
esac
