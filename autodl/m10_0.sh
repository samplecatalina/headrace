#!/usr/bin/env bash
# M10's opening steps on one H800 instance, as stages of autodl/m10_chain.sh (each also runs alone).
#
#   bash autodl/m10_0.sh check        preflight, every environment against its reference, and the
#                                     boot itself: HEAD is autodl/m10_manifest's commit, the work
#                                     tree is clean, the image name is the manifest's
#   bash autodl/m10_0.sh anchors      the correctness anchors before anything is measured: the
#                                     batched engine on both bookkeeping backends, both operator
#                                     paths (0.6B; speculative case on the 8B target), and the
#                                     unit tests of the M10 tools
#   bash autodl/m10_0.sh rehearse     every piece's script with its reduced parameters
#                                     (REHEARSAL=1, example calibration); a piece that fails is
#                                     marked so that the chain skips its real run at this commit
#   bash autodl/m10_0.sh calibrate    the constants the workloads are sized from, as registered in
#                                     autodl/m10_calib.tsv, into results/h800/m10_0_calibration.json
#   bash autodl/m10_0.sh pybench      the same pure-Python micro-benchmark under each interpreter
#                                     present (this engine's, and a distribution-built python3.12
#                                     if installed), into results/h800/m10_0_pybench.json
#   bash autodl/m10_0.sh probe        the GPU under full load (a BF16 GEMM loop) for PROBE_S seconds
#                                     (default 300) with nvidia-smi sampling SM clock, temperature,
#                                     power, utilization and throttle reasons every second into
#                                     results/h800/m10_retest_probe.<time>.csv; fails if any sample
#                                     shows a thermal slowdown (0x20 software, 0x40 hardware), or if
#                                     the load never reached the GPU
#   bash autodl/m10_0.sh fingerprint  the platform numbers a group measured again on another instance is
#                                     set against: the copy, read and GEMM rates (bench.roofline) into
#                                     results/h800/m10_retest_roofline.csv, and the pure-Python
#                                     micro-benchmark under the interpreter every measurement runs on
#                                     into results/h800/m10_retest_pybench.json (the earlier instance's
#                                     are m9_1_roofline.csv and m10_0_pybench.json)
#   bash autodl/m10_0.sh calibrate-piece PIECE OUT
#                                     the p_full items PIECE registered that the calibration stage's
#                                     parts lack, measured now and assembled with those parts into
#                                     OUT (a piece whose items failed in the stage, at its own start)
#
# Every algorithm here is fixed in advance: the workload parameters follow from the calibration
# through bench/m10_plan.py and are never adjusted by hand. DRY=1 expands without running.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
CMD=${1:-}
PIECE_DIR=${PIECE_DIR:-$HERE}
PIECES=${PIECES:-"m10_1 m10_2 m10_3 m10_4 m10_5 m10_6 m10_7 m10_8 m10_9 m10_10 m10_11 m10_12"}
REGISTRY=${REGISTRY:-$HERE/m10_calib.tsv}
LOG=$LOGS/m10_0_${CMD:-none}_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

# ---------------------------------------------------------------- check
manifest_check() {
  local want img
  want=$(manifest head); img=$(manifest image)
  if [ -z "$want" ]; then
    [ -n "$DRY" ] && { echo "  manifest has no head commit yet (allowed in a dry run)"; return 0; }
    echo "  $MANIFEST names no head commit"; return 1
  fi
  local head_c; head_c=$(git -C "$REPO" rev-parse "$want^{commit}" 2>/dev/null)
  if [ -n "$DRY" ]; then   # a dry run on a workstation: the boot's tag may not exist yet, or point elsewhere
    echo "  manifest head $want -> ${head_c:-unresolved here}, HEAD $(head_commit) (not enforced in a dry run)"; return 0
  fi
  [ -n "$head_c" ] || { echo "  the manifest's head $want is not in the repository (bundle)"; return 1; }
  [ "$(head_commit)" = "$head_c" ] || { echo "  HEAD $(head_commit) is not the manifest's $want ($head_c)"; return 1; }
  [ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ] || { echo "  the work tree has uncommitted changes"; return 1; }
  [ -z "$img" ] || [ "${MINISERVE_IMAGE_ID:-}" = "$img" ] || { echo "  image ${MINISERVE_IMAGE_ID:-unset}, manifest says $img (echo $img > \$DATA/IMAGE_ID)"; return 1; }
  want=$(manifest gate_ref)
  if [ -n "$want" ]; then
    git -C "$REPO" cat-file -e "$want^{commit}" 2>/dev/null || { echo "  gate_ref $want is not in the repository (bundle)"; return 1; }
  fi
  echo "  HEAD $(git -C "$REPO" rev-parse --short HEAD) as in the manifest, clean, image ${MINISERVE_IMAGE_ID:-unset}"
}
do_check() {
  m9_preflight sglang-v0.5.10 minisgl-9a91cfa genai-bench-0.0.5
  must "manifest" manifest_check
}

# ---------------------------------------------------------------- anchors
# anchor NAME ENV... -- PYTEST_ARGS...: a pytest run that must pass with nothing skipped.
anchor() {
  local name=$1; shift
  local envs=() alog=$LOGS/m10_0_anchor_$name.log
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  [ -n "$DRY" ] && { ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@"; return 0; }
  ms env "${envs[@]}" python -m pytest -q -s -p no:cacheprovider "$@" > "$alog" 2>&1; local rc=$?
  grep -E "passed|failed|skipped|^E " "$alog" | tail -3
  [ $rc -eq 0 ] && ! grep -qE " failed| skipped" "$alog"
}
do_anchors() {
  must "anchor: engine, python bookkeeping" anchor engine_python MINISERVE_BLOCK_BACKEND=python -- tests/test_engine.py
  must "anchor: engine, C++ bookkeeping" anchor engine_cpp MINISERVE_BLOCK_BACKEND=cpp -- tests/test_engine.py
  must "anchor: both operator paths, 0.6B (speculative case on its default 1.7B target)" anchor fused_06b -- tests/test_fused.py
  must "anchor: fused speculative case, 8B target" anchor fused_8b MINISERVE_SPEC_ANCHOR_TARGET=8B -- tests/test_fused.py
  must "M10 tools" anchor tools PYTHONHASHSEED=0 -- tests/test_m10_plan.py tests/test_pybench.py tests/test_kv_probe.py tests/test_m10_sidecar.py tests/test_gate.py tests/test_step_kv_log.py
}

# ---------------------------------------------------------------- rehearse
do_rehearse() {
  local p s rc failed=()
  for p in $PIECES; do
    s=$PIECE_DIR/$p.sh
    [ -f "$s" ] || { el "rehearsal $p: no script $s"; continue; }
    el "rehearsal $p"
    REHEARSAL=1 SELFSTOP="" bash "$s" > "$LOGS/m10_0_rehearsal_$p.out" 2>&1; rc=$?
    tail -1 "$LOGS/m10_0_rehearsal_$p.out"
    if [ $rc -ne 0 ]; then failed+=("$p"); skip_stage "$p" "rehearsal failed (exit $rc, $LOGS/m10_0_rehearsal_$p.out)"; fi
  done
  el "rehearsal: ${#failed[@]} piece(s) failed${failed[*]:+: ${failed[*]}}"
  # Without a gate no later number can be trusted (the gate decides whether the code regressed).
  [[ " ${failed[*]} " != *" m10_1 "* ]]
}

# ---------------------------------------------------------------- calibrate
PARTS_DIR=$DATA/m10_calib_parts
kv() { echo "$2" | tr ',' '\n' | sed -n "s/^$1=//p"; }   # kv KEY "k=v,k=v": one value
# given KEY "k=v,...": the value of an optional key, empty when it is absent or "-" (engine default).
given() { local v; v=$(kv "$1" "$2"); [ "$v" = - ] && v=""; echo "$v"; }
cal_p_full() {   # cal_p_full KEYS N
  local fused="" opt=() v
  [ "$(kv fused_ops "$1")" = 1 ] && fused=--fused-ops
  v=$(given spec_draft "$1"); [ -n "$v" ] && opt+=(--spec-draft "$v")
  v=$(given spec_gamma "$1"); [ -n "$v" ] && opt+=(--spec-gamma "$v")
  v=$(given attn_workspace_mb "$1"); [ -n "$v" ] && opt+=(--attn-workspace-mb "$v")
  # shellcheck disable=SC2086
  ms python -m bench.kv_probe --model "$(kv model "$1")" --max-running "$(kv max_running "$1")" \
    --max-prefill-tokens "$(kv max_prefill_tokens "$1")" --cuda-graph-max-bs "$(kv graph_max_bs "$1")" $fused "${opt[@]}" \
    --out "$PARTS_DIR/p_full.$2.json"
}
# One offline run per item, each into its own CSV, then the median of the field over its rows.
cal_offline() {   # cal_offline KIND N FIELD SETS ARGS...
  local kind=$1 n=$2 field=$3 sets=$4; shift 4
  local out=m10_0_cal_${kind}_$n set=() k
  ms python -m bench.offline "$@" --warmup-min-s 30 --results-dir "$RESULTS" --out "$out" || return 1
  for k in ${sets//,/ }; do set+=(--set "$k"); done
  if [ -n "$DRY" ]; then echo "DRY: python3 -m bench.m10_plan part --kind $kind --csv $RESULTS/$out.csv --field $field ${set[*]}"; return 0; fi
  (cd "$REPO" && python3 -m bench.m10_plan part --kind "$kind" --csv "$RESULTS/$out.csv" --field "$field" "${set[@]}" --out "$PARTS_DIR/$kind.$n.json")
}
cal_decode() {   # model, fused_ops, batch: unique prompts of 128 tokens, 256 out, all at once, full pool
  local b fused=""; b=$(kv batch "$1"); [ "$(kv fused_ops "$1")" = 1 ] && fused=--fused-ops
  # shellcheck disable=SC2086
  cal_offline decode_step_ms "$2" decode_step_ms "$1" --model "$(kv model "$1")" $fused --workload unique \
    --groups "$b" --per-group 1 --prefix-len 96 --suffix-len 32 --output-len 256 --max-running "$b" --cuda-graph-max-bs "$b" --rounds 3
}
cal_prefill() {  # model, fused_ops, prompt_len: one request, one token out, five times, unchunked (one whole prefill)
  local l fused=""; l=$(kv prompt_len "$1"); [ "$(kv fused_ops "$1")" = 1 ] && fused=--fused-ops
  # shellcheck disable=SC2086
  cal_offline prefill_ms "$2" ttft_p50_ms "$1" --model "$(kv model "$1")" $fused --workload unique --groups 1 --per-group 1 \
    --prefix-len "$((l - 32))" --suffix-len 32 --output-len 1 --max-running 1 --max-prefill-tokens "$((l > 8192 ? l : 8192))" \
    --chunked-prefill-size 0 --rounds 5
}
cal_capacity() { # name + the registering piece's workload arguments: everything at once, requests / span
  # shellcheck disable=SC2086
  cal_offline capacity "$2" requests/span_s "$1" $3 --arrival-rate 0 --rounds 3
}
cal_engine() {
  local name; name=$(kv name "$1")
  case $name in
    sglang)
      # shellcheck disable=SC2086
      start_sglang "$LOGS/m10_0_cal_sglang.log" --model-path "$(model_dir "$(kv model "$1")")" $3 || return 1
      if [ -n "$DRY" ]; then echo "DRY: curl /get_server_info -> max_total_num_tokens"; stop_server; return 0; fi
      curl -sf "http://127.0.0.1:$PORT/get_server_info" | python3 -c '
import json, sys
info = json.load(sys.stdin)
print(json.dumps({"kind": "engine", "name": "sglang", "model": sys.argv[1],
                  "max_total_num_tokens": info["max_total_num_tokens"], "from": "sglang /get_server_info"}))' \
        "$(kv model "$1")" > "$PARTS_DIR/engine.$2.json"; local rc=$?
      stop_server; return $rc;;
    minisgl)
      # shellcheck disable=SC2086
      in_env minisgl-9a91cfa env PYTHONPATH="$REPO" python -m bench.blueprint probe --model "$(kv model "$1")" $3 --out "$PARTS_DIR/engine.$2.json" || return 1
      [ -n "$DRY" ] && return 0
      # The probe reports one model's pool; the registry names which model, so it is added here.
      python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); p.setdefault("model", sys.argv[2]); json.dump(p, open(sys.argv[1], "w"))' \
        "$PARTS_DIR/engine.$2.json" "$(kv model "$1")";;
    *) el "unknown engine $name"; return 1;;
  esac
}
cal_l2() {
  [ -n "$DRY" ] && { dry ms python -c "torch.cuda.get_device_properties(0).L2_cache_size -> $PARTS_DIR/l2_bytes.$1.json"; return 0; }
  ms python -c 'import json, torch; print(json.dumps({"kind": "l2_bytes", "value": torch.cuda.get_device_properties(0).L2_cache_size}))' \
    > "$PARTS_DIR/l2_bytes.$1.json"
}
do_calibrate() {
  [ -f "$REGISTRY" ] || { el "no registry $REGISTRY"; exit 1; }
  rm -rf "$PARTS_DIR"; mkdir -p "$PARTS_DIR"
  local n=0 kind keys by args
  while IFS=$'\t' read -r kind keys by args; do
    case $kind in ''|'#'*) continue;; esac
    n=$((n + 1))
    case $kind in
      p_full) step "p_full $keys ($by)" cal_p_full "$keys" "$n";;
      decode_step_ms) step "decode step $keys ($by)" cal_decode "$keys" "$n";;
      prefill_ms) step "prefill $keys ($by)" cal_prefill "$keys" "$n";;
      capacity) step "capacity $keys ($by)" cal_capacity "$keys" "$n" "$args";;
      engine) step "engine $keys ($by)" cal_engine "$keys" "$n" "$args";;
      l2_bytes) step "L2 size ($by)" cal_l2 "$n";;
      pybench) step "interpreters ($by)" do_pybench;;
      *) el "unknown kind $kind in $REGISTRY"; FAILED+=("registry: $kind");;
    esac
  done < "$REGISTRY"
  # An item that failed only fails the pieces that need it (they stop at plan); the calibration
  # file is still written, and `check` lists what is missing. Only a failed assembly fails the stage.
  [ ${#FAILED[@]} -gt 0 ] && el "calibration items that failed: ${FAILED[*]}"
  FAILED=()
  local meta=(--meta "instance=$MINISERVE_INSTANCE" --meta "commit=$(head_commit)" --meta "boot_id=$(boot_id)" --meta "created=$(date -Is)")
  if [ -n "$DRY" ]; then echo "DRY: python3 -m bench.m10_plan assemble --parts $PARTS_DIR --out $RESULTS/m10_0_calibration.json ${meta[*]}"; return; fi
  must "assemble" bash -c "cd '$REPO' && python3 -m bench.m10_plan assemble --parts '$PARTS_DIR' --out '$RESULTS/m10_0_calibration.json' ${meta[*]}"
  # A report, not a step: a missing item must not fail the stage (that would quarantine the file
  # every other piece plans from, as on the first H800 boot of M10).
  (cd "$REPO" && python3 -m bench.m10_plan check --calib "$RESULTS/m10_0_calibration.json" --registry "$REGISTRY") \
    || el "registered items missing (above): the pieces that need them fail at plan, or measure their own (calibrate-piece)"
}

# calibrate-piece PIECE OUT: the p_full items PIECE registered that the stage's parts lack, measured
# into a copy of those parts (numbered by their registry line, as the stage numbers them), then all
# of them assembled into OUT. The stage's parts and calibration file are left as they are.
do_calibrate_piece() {
  local piece=$1 out=$2 stage_parts=$PARTS_DIR n=0 kind keys by args
  [ -f "$REGISTRY" ] || { el "no registry $REGISTRY"; return 1; }
  PARTS_DIR=$stage_parts.$piece
  rm -rf "$PARTS_DIR"; mkdir -p "$PARTS_DIR"
  if compgen -G "$stage_parts/*.json" > /dev/null; then cp -p "$stage_parts"/*.json "$PARTS_DIR"/; fi
  el "calibrate-piece $piece: $(find "$PARTS_DIR" -name '*.json' | wc -l) part(s) of the stage in $PARTS_DIR"
  while IFS=$'\t' read -r kind keys by args; do
    case $kind in ''|'#'*) continue;; esac
    n=$((n + 1))
    [ "$by" = "$piece" ] || continue
    if [ -f "$PARTS_DIR/$kind.$n.json" ]; then el "  $kind $keys: present"; continue; fi
    case $kind in
      p_full) step "p_full $keys ($by)" cal_p_full "$keys" "$n";;
      *) el "  $kind $keys: calibrate-piece measures p_full items only"; FAILED+=("$kind $keys");;
    esac
  done < "$REGISTRY"
  # The same metadata keys as the stage's file (bench/m10_plan.py accepts no others).
  local meta=(--meta "instance=$MINISERVE_INSTANCE" --meta "commit=$(head_commit)" --meta "boot_id=$(boot_id)" --meta "created=$(date -Is)")
  if [ -n "$DRY" ]; then echo "DRY: python3 -m bench.m10_plan assemble --parts $PARTS_DIR --out $out ${meta[*]}"; return; fi
  must "assemble" bash -c "cd '$REPO' && python3 -m bench.m10_plan assemble --parts '$PARTS_DIR' --out '$out' ${meta[*]}"
  must "$piece plans from it" bash -c "cd '$REPO' && python3 -m bench.m10_plan plan --calib '$out' --formal '$piece' > /dev/null"
}

# ---------------------------------------------------------------- probe
PROBE_S=${PROBE_S:-300}
BURN_PY='
import sys, time, torch
secs = float(sys.argv[1])
a = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
b = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
t0, n = time.time(), 0
while time.time() - t0 < secs:
    for _ in range(50):
        c = a @ b
    torch.cuda.synchronize()
    n += 50
print(f"  load: {n} BF16 GEMMs of 8192 x 8192 x 8192 in {time.time() - t0:.0f} s")
'
# The samples, read with the standard library only: under load = utilization >= 90%.
PROBE_READ_PY='
import csv, sys
rows = [r for r in csv.reader(open(sys.argv[1]))][1:]
rows = [[c.strip() for c in r] for r in rows if len(r) >= 6]
def num(x):
    try:
        return float(x)
    except ValueError:
        return None
def code(x):
    try:
        return int(x, 16)
    except ValueError:
        return 0
loaded = [r for r in rows if (num(r[4]) or 0) >= 90]
hot = [r for r in rows if code(r[5]) & 0x60]
reasons = sorted({hex(code(r[5])) for r in loaded})
def mean(i, rs):
    v = [num(r[i]) for r in rs if num(r[i]) is not None]
    return sum(v) / len(v) if v else float("nan")
temps = [num(r[2]) for r in rows if num(r[2]) is not None]
tmax = max(temps) if temps else float("nan")
print(f"  {len(rows)} samples, {len(loaded)} under load: SM {mean(1, loaded):.0f} MHz, power {mean(3, loaded):.0f} W, "
      f"temperature up to {tmax:.0f} C; reasons under load: {reasons}; "
      f"thermal slowdown (0x20 / 0x40) in {len(hot)} sample(s)")
if not loaded:
    print("  the load never reached the GPU: no verdict")
    sys.exit(2)
sys.exit(1 if hot else 0)
'
do_probe() {
  local out; out=$RESULTS/m10_retest_probe.$(date +%Y%m%dT%H%M%S).csv
  local q=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,clocks_event_reasons.active
  if [ -n "$DRY" ]; then
    dry nvidia-smi --query-gpu=$q --format=csv,noheader,nounits -lms 1000 ">> $out"
    dry ms python -c BURN_PY "$PROBE_S"; echo dry > "$out"; return 0
  fi
  gpu_idle || { el "  the GPU is not idle"; return 1; }
  echo "timestamp,sm_mhz,temp_c,power_w,util_pct,reasons" > "$out"
  nvidia-smi --query-gpu=$q --format=csv,noheader,nounits -lms 1000 >> "$out" &
  local smi=$! rc
  ms python -c "$BURN_PY" "$PROBE_S"; rc=$?
  sleep 2; kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
  [ $rc = 0 ] || { el "  the load failed (exit $rc)"; return 1; }
  el "  samples: $out"
  python3 -c "$PROBE_READ_PY" "$out"
}

# ---------------------------------------------------------------- fingerprint
# do_fingerprint: bench.roofline as M9's platform stage ran it, under its own name, then the
# micro-benchmark under this engine's interpreter only (the one every measurement runs on). With
# REHEARSAL=1 both run briefly.
do_fingerprint() {
  local py rf=() pb=(--rounds 5)
  py=$(readlink -f /opt/venv/bin/python 2>/dev/null || echo /opt/venv/bin/python)
  [ -n "$REHEARSAL" ] && rf=(--iters 5 --warmup-min-s 5 --warmup-max-s 20 --settle-iters 2) && pb=(--rounds 1 --scale 0.05)
  ms python -m bench.roofline --results-dir "$RESULTS" --out m10_retest_roofline "${rf[@]}" || return 1
  ms python3 -I "$REPO/bench/pybench.py" compare --interp "venv=$py" "${pb[@]}" --out "$RESULTS/m10_retest_pybench.json" || return 1
  [ -n "$DRY" ] && return 0
  el "  roofline: $RESULTS/m10_retest_roofline.csv; pybench: $RESULTS/m10_retest_pybench.json"
}

# ---------------------------------------------------------------- pybench
do_pybench() {
  # Three interpreters on this instance's CPU: the one every measurement runs on (/opt/venv, uv's
  # python-build-standalone 3.12.12), the same build family at 3.12.3 (the version of the earlier
  # platforms' interpreter: venv / uv3123 is the version's share), and a distribution-built
  # python3.12 (deadsnakes, Debian packaging, the nearest to the Ubuntu package the earlier
  # platforms ran, which needs a newer glibc than this instance has: venv / distro is the
  # interpreter's share). Both extra ones are installed in the no-GPU session; absent ones are left out.
  local interps=() judge="" py p3
  py=$(readlink -f /opt/venv/bin/python 2>/dev/null || echo /opt/venv/bin/python)
  if [ -x /usr/bin/python3.12 ] && [ "$(readlink -f /usr/bin/python3.12)" != "$py" ]; then
    interps+=(--interp "distro=/usr/bin/python3.12"); judge="--judge venv/distro"
  fi
  interps+=(--interp "venv=$py")
  p3=$(UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-/opt/uv-python} uv python find 3.12.3 --managed-python 2>/dev/null || true)
  [ -n "$p3" ] && [ "$(readlink -f "$p3")" != "$py" ] && interps+=(--interp "uv3123=$p3")
  # shellcheck disable=SC2086
  ms python3 -I "$REPO/bench/pybench.py" compare "${interps[@]}" --rounds 5 $judge --out "$RESULTS/m10_0_pybench.json" || return 1
  [ -n "$DRY" ] && return 0
  python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps({"kind": "pybench", "file": sys.argv[1], "ratios": d.get("ratios"), "verdict": (d.get("judge") or {}).get("verdict")}))' \
    "$RESULTS/m10_0_pybench.json" > "$PARTS_DIR/pybench.json"
}

mkdir -p "$PARTS_DIR"
case $CMD in
  check) do_check;;
  anchors) do_anchors;;
  rehearse) step "rehearsal of every piece" do_rehearse;;
  calibrate) do_calibrate;;
  pybench) step "interpreters" do_pybench;;
  probe) must "thermal probe, ${PROBE_S} s under full load" do_probe;;
  fingerprint) must "platform fingerprint (roofline, interpreter)" do_fingerprint;;
  calibrate-piece) do_calibrate_piece "${2:?piece}" "${3:?output file}";;
  *) el "usage: bash autodl/m10_0.sh check|anchors|rehearse|calibrate|pybench|probe|fingerprint|calibrate-piece PIECE OUT"; exit 2;;
esac
finish
