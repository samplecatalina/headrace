#!/usr/bin/env bash
# Acceptance of an H800 instance for the re-measurement, in order, stopping at the first failure:
#
#   preflight; this engine's environment against uv.lock and the compared engines' against their
#   images (autodl/ref/); the C++ core; make env-check; the test suite on both block backends;
#   the roofline (copy and GEMM rates, the denominators of every percentage of peak); the
#   teacher-forced margins of every engine path on correct code (miniserve/tools/margin_probe.py:
#   both models on reference and fused operators, and the 8B target with the 0.6B draft), from
#   which each model's anchor tolerance is set; the anchor
#   for Qwen3-0.6B and for Qwen3-8B with the 0.6B draft on the speculative path; the golden
#   outputs; a decode run per model with a long warm-up allowance, whose sidecar records how long
#   the clocks took to settle under this card's power limit; sglang and mini-sglang started once,
#   reading back their versions and settings.
#
#   bash autodl/m9_1.sh [STEP ...]      (default: all; steps: env tests roofline margins anchor golden warmup engines)
#
# EPS_06B (0.5) and EPS_8B (0.5) are the anchors' tolerances; an 8B failure at 0.5 is not retried
# at a larger value here (the value is a decision, made from the margins step's reports: run
# "env tests roofline margins" first, then "anchor golden warmup engines" with the values set).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/m9_lib.sh"
STEPS=${*:-env tests roofline margins anchor golden warmup engines}
want() { [[ " $STEPS " == *" $1 "* ]]; }
EPS_06B=${EPS_06B:-0.5} EPS_8B=${EPS_8B:-0.5} ATTN_WS_MB=${ATTN_WS_MB:-512} TESTS=${TESTS:-full}
LOG=$LOGS/m9_1_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
el "m9_1: $STEPS"
m9_preflight sglang-v0.5.10 minisgl-9a91cfa genai-bench-0.0.5
must "C++ core" ms sh -c 'python -c "import miniserve.cache._minicore" 2>/dev/null || make minicore >/dev/null; python -c "import miniserve.cache._minicore as m; print(\"  minicore\", m.BACKEND)"'
want env && must "env-check" ms make env-check

if want tests; then
  sel=(); [ "$TESTS" = full ] || sel=(-m "not slow")
  must "tests, python block backend" ms python -m pytest -q -p no:cacheprovider "${sel[@]}"
  must "tests, cpp block backend" ms env MINISERVE_BLOCK_BACKEND=cpp python -m pytest -q -p no:cacheprovider "${sel[@]}"
fi
want roofline && must "roofline" ms python -m bench.roofline --results-dir "$RESULTS" --out m9_1_roofline
if want margins; then
  probe() { local out=$1; shift; ms python -m miniserve.tools.margin_probe "$@" --out "$RESULTS/m9_1_margins_$out.json"; }
  step "margins, Qwen3-0.6B" probe 0.6B --model 0.6B
  step "margins, Qwen3-0.6B, fused operators" probe 0.6B_fused --model 0.6B --fused-ops
  step "margins, Qwen3-8B" probe 8B --model 8B --attn-workspace-mb "$ATTN_WS_MB"
  step "margins, Qwen3-8B, fused operators" probe 8B_fused --model 8B --fused-ops --attn-workspace-mb "$ATTN_WS_MB"
  step "margins, Qwen3-8B with the 0.6B draft" probe 8B_spec --model 8B --spec-draft 0.6B --attn-workspace-mb "$ATTN_WS_MB"
  step "margins, Qwen3-8B with the 0.6B draft, fused operators" probe 8B_spec_fused --model 8B --spec-draft 0.6B \
    --fused-ops --attn-workspace-mb "$ATTN_WS_MB"
fi
if want anchor; then
  must "anchor, Qwen3-0.6B" ms python -m miniserve.tools.anchor_check --model 0.6B --eps "$EPS_06B" --out "$RESULTS/m9_1_anchor_0.6B.json"
  must "anchor, Qwen3-8B with the 0.6B draft" ms python -m miniserve.tools.anchor_check --model 8B --spec-draft 0.6B \
    --attn-workspace-mb "$ATTN_WS_MB" --eps "$EPS_8B" --out "$RESULTS/m9_1_anchor_8B.json"
fi
want golden && must "golden outputs" ms python -m miniserve.tools.golden --out "$RESULTS/m9_1_golden.json"
if want warmup; then
  W="--workload unique --groups 4 --per-group 8 --prefix-len 1024 --suffix-len 64 --output-len 256 --max-running 32
     --kv-pool-tokens 65536 --rounds 3 --warmup-min-s 30 --warmup-max-s 600 --results-dir $RESULTS --out m9_1_warmup"
  step "warm-up, Qwen3-0.6B" ms python -m bench.offline --model 0.6B $W
  step "warm-up, Qwen3-8B" ms python -m bench.offline --model 8B --attn-workspace-mb "$ATTN_WS_MB" $W
fi
if want engines; then
  sg_up() {
    local slog=$LOGS/m9_1_sglang.log
    start_sglang "$slog" --model-path "$(model_dir 0.6B)" --served-model-name Qwen/Qwen3-0.6B --attention-backend flashinfer \
      --max-total-tokens 65536 || return 1
    curl -sf "http://127.0.0.1:$PORT/get_server_info" > "$RESULTS/m9_1_sglang_server_info.json" || return 1
    python3 -c "import json, sys; d = json.load(open(sys.argv[1])); print('  sglang', d.get('version'), d.get('attention_backend'), d.get('cuda_graph_max_bs'))" \
      "$RESULTS/m9_1_sglang_server_info.json"
    stop_server
  }
  step "sglang starts" sg_up
  mg_version() {  # the installed distribution and the commit of its editable source
    in_env minisgl-9a91cfa python -c "import importlib.metadata as m, minisgl, torch, flashinfer, subprocess
src = list(minisgl.__path__)[0]
commit = subprocess.run(['git', '-C', src, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('  minisgl', m.version('minisgl'), 'source', src, 'commit', commit or 'unknown', 'torch', torch.__version__, 'flashinfer', flashinfer.__version__)
assert commit.startswith('9a91cfa'), commit"
  }
  step "mini-sglang version" mg_version
  step "genai-bench imports" in_env genai-bench-0.0.5 python -c "import genai_bench, importlib.metadata as m; print('  genai-bench', m.version('genai-bench'))"
fi

[ -n "$SELFSTOP" ] && selfstop m9_1_
finish
