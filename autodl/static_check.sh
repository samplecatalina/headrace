#!/usr/bin/env bash
# Static checks of the M10 job scripts and tools, on a workstation: no container, no GPU, no torch.
#
#   bash autodl/static_check.sh          REQUIRE_ALL=1 also requires every piece script m10_1 ... m10_12
#
#   1. bash -n on every M10 shell script
#   2. shellcheck (warnings and errors): zero findings on the M10 scripts; on the older scripts M10
#      changed, no more findings than at BASE
#   3. ruff: zero findings on the M10 Python files; on the older files M10 changed, no more than at BASE
#   4. py_compile of the same Python files with the system python3.12
#   5. the standard-library unit tests (tests/test_m10_plan.py, tests/test_pybench.py,
#      tests/test_gate.py) under the system python, without the repository's conftest (which
#      imports torch)
#   6. dry expansion (DRY=1, example calibration) of the chain, of m10_0.sh's steps and of every
#      piece script that exists
#   7. resumption: a dry chain over stand-in pieces in which one piece fails, run twice; the second
#      run must redo only that piece, and the first run's partial file must be in quarantine
#   8. the merge gate's injection patch (autodl/m10_1_inject.patch) applies to the work tree and to HEAD
#   9. a rehearsal started by a formal chain (which exports CALIB naming the formal calibration, not
#      yet written at that point) still uses the example calibration
#  10. m10_5 without its cap-256 pools in the calibration (dry, the example less those two items)
#      probes them itself, assembles a calibration of its own, and runs its main part with 1024 MiB
#  11. stopping a server: a stand-in that ignores SIGTERM, with a child, is gone after stop_server
#      (through SIGKILL); with memory still in use, stop_server fails, no server is started, and a
#      chain ends before its next stage instead of running it
#  12. the retest chain (autodl/m10_retest.sh), dry: every stage done, its own state directory, the
#      commands each stage expands to (levels, servers, rounds, arms, timelines), no anchor run
#      outside its anchors stage; then a run in which one stage fails and a second run that redoes
#      only that stage, its partial file in the retest quarantine
# The linters come through uvx at pinned versions; they are workstation tools, not dependencies.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
cd "$REPO" || exit 1
# shellcheck source=autodl/lib.sh
source "$HERE/lib.sh"
BASE=${BASE:-v1.4-m9}
SHELLCHECK=(uvx -q --from shellcheck-py==0.10.0.1 shellcheck -x -S warning)
RUFF=(uvx -q ruff@0.9.10 check --no-cache)
PYTEST=(uvx -q --python 3.12 --from pytest==8.3.4 pytest)
PY=${PY:-python3.12}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/m10-static.XXXXXX")
export TMPDIR=$TMP

M10_SH=(autodl/m10_lib.sh autodl/m10_0.sh autodl/m10_chain.sh autodl/m10_retest.sh autodl/bundle_ff.sh autodl/static_check.sh)
for f in autodl/m10_[1-9]*.sh; do [ -f "$f" ] && M10_SH+=("$f"); done
OLD_SH=(autodl/weights.sh autodl/fetch_modelscope.sh autodl/fetch_github.sh)
M10_PY=(bench/m10_plan.py bench/pybench.py bench/kv_probe.py bench/ttft_stub.py bench/gemm_bw.py bench/kv_count.py tests/test_step_kv_log.py tests/test_m10_plan.py tests/test_pybench.py tests/test_kv_probe.py tests/test_m10_sidecar.py)
OLD_PY=(bench/blueprint.py bench/sidecar.py bench/gate.py tests/test_gate.py bench/host_breakdown.py bench/radix_host.py bench/decode_sharing.py bench/offline.py bench/nsys_window.py bench/sglang_spec.py)

syntax() { local f bad=0; for f in "${M10_SH[@]}" "${OLD_SH[@]}"; do bash -n "$f" || { echo "  $f"; bad=1; }; done; return $bad; }
# not_worse TOOL FILE: no more findings than the same file at BASE (for files that predate M10).
count() { "$@" 2>/dev/null | grep -cE '^(In |[^ ]+:[0-9]+:[0-9]+: )'; }
not_worse() {
  local tool=$1 f=$2 old now ext=${2##*.}
  git show "$BASE:$f" > "$TMP/base.$ext" 2>/dev/null || { echo "  $f is new since $BASE"; return 1; }
  case $tool in
    shellcheck) old=$(count "${SHELLCHECK[@]}" "$TMP/base.$ext"); now=$(count "${SHELLCHECK[@]}" "$f");;
    ruff) old=$(count "${RUFF[@]}" "$TMP/base.$ext"); now=$(count "${RUFF[@]}" "$f");;
  esac
  [ "$now" -le "$old" ] || { echo "  $f: $now finding(s), $old at $BASE"; return 1; }
}
lint_sh() { local f bad=0; "${SHELLCHECK[@]}" "${M10_SH[@]}" || bad=1; for f in "${OLD_SH[@]}"; do not_worse shellcheck "$f" || bad=1; done; return $bad; }
lint_py() { local f bad=0; "${RUFF[@]}" "${M10_PY[@]}" || bad=1; for f in "${OLD_PY[@]}"; do not_worse ruff "$f" || bad=1; done; return $bad; }
compile() { "$PY" -m py_compile "${M10_PY[@]}" "${OLD_PY[@]}"; }
unit() { PYTHONPATH=$REPO "${PYTEST[@]}" -q -p no:cacheprovider --noconftest tests/test_m10_plan.py tests/test_pybench.py tests/test_gate.py tests/test_step_kv_log.py tests/test_nsys_window.py; }
# The patch is applied on the instance to a worktree of HEAD: checked against HEAD through a
# scratch index as well as against the work tree.
patch_applies() {
  local p=autodl/m10_1_inject.patch
  git apply --check "$p" || { echo "  $p does not apply to the work tree"; return 1; }
  GIT_INDEX_FILE=$TMP/index git read-tree HEAD && GIT_INDEX_FILE=$TMP/index git apply --check --cached "$p" \
    || { echo "  $p does not apply to HEAD"; return 1; }
  echo "  $p applies to the work tree and to HEAD"
}

# A real rehearsal (not dry) only sources the library here, so nothing starts (its exit trap, which
# stops servers and waits for the GPU, is cleared); the parent exports
# CALIB the way a formal chain does. LIB_DIR (default autodl/) lets the check run against another tree.
rehearsal_calib() {
  local dir=${LIB_DIR:-$HERE} want got
  want=$dir/m10_calibration.example.json
  got=$(CALIB=$TMP/formal/results/h800/m10_0_calibration.json REHEARSAL=1 DRY="" DATA=$TMP/rehearsal-calib \
        bash -c 'source "$1/m10_lib.sh" > /dev/null 2>&1; trap - EXIT; echo "$CALIB"' _ "$dir")
  [ "$got" = "$want" ] || { echo "  a rehearsal under a formal chain uses $got, not the example calibration"; return 1; }
  echo "  a rehearsal under a formal chain uses the example calibration"
}

piece_calib() {
  local cal=$TMP/m10_5_pruned.json out=$TMP/m10_5_selfcal.out n bad
  python3 - "$HERE/m10_calibration.example.json" "$cal" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["p_full"] = [e for e in d["p_full"]
               if not (e["model"] == "8B" and e["max_running"] == 256 and e.get("spec_draft") == "0.6B")]
json.dump(d, open(sys.argv[2], "w"))
PY
  DRY=1 DATA=$TMP/dry-m10_5-selfcal CALIB=$cal GRACE_S=0 bash autodl/m10_5.sh > "$out" 2>&1 || { tail -20 "$out"; return 1; }
  n=$(grep -cE '^DRY: .*bench\.kv_probe --model 8B --max-running 256 .*--attn-workspace-mb 1024' "$out")
  [ "$n" = 2 ] || { echo "  expected 2 probes of the cap-256 pools with 1024 MiB, got $n"; return 1; }
  grep -qE '^DRY: python3 -m bench\.m10_plan assemble .*--out [^ ]*m10_5_calibration\.json' "$out" \
    || { echo "  no assembly of m10_5's own calibration"; return 1; }
  # A dry run only prints the assembly: check its metadata keys against those m10_plan accepts.
  local keys known
  keys=$(grep -E '^DRY: python3 -m bench\.m10_plan assemble .*m10_5_calibration' "$out" | grep -oE -- '--meta [a-z_]+=' | sed 's/--meta //; s/=//' | sort -u)
  known=$(python3 -c 'import sys; sys.path.insert(0, "."); from bench import m10_plan; print("\n".join(sorted(m10_plan.META)))' 2>/dev/null) \
    || { echo "  bench/m10_plan.py has no META"; return 1; }
  [ -z "$(comm -23 <(echo "$keys") <(echo "$known"))" ] || { echo "  assemble metadata keys not accepted: $(comm -23 <(echo "$keys") <(echo "$known") | tr '\n' ' ')"; return 1; }
  n=$(grep -cE '^DRY: .*bench\.offline .*--max-running 256 ' "$out")
  bad=$(grep -E '^DRY: .*bench\.offline .*--max-running 256 ' "$out" | grep -cv -- '--attn-workspace-mb 1024')
  [ "$n" -gt 0 ] && [ "$bad" = 0 ] || { echo "  cap-256 main processes: $n, without the 1024 MiB workspace: $bad"; return 1; }
  echo "  m10_5 probes its 2 cap-256 pools, assembles its own calibration, runs $n cap-256 processes with 1024 MiB"
}

# dry STEP CMD...: a dry run that must exit 0, with its output kept in $TMP/STEP.out.
dry() { local name=$1; shift; DRY=1 DATA=$TMP/dry-$name GRACE_S=0 "$@" > "$TMP/$name.out" 2>&1 || { tail -20 "$TMP/$name.out"; return 1; }; echo "  $(grep -c '^DRY: ' "$TMP/$name.out") command(s) expanded"; }
pieces_dry() {
  local f bad=0 n=0
  for f in autodl/m10_[1-9]*.sh; do [ -f "$f" ] || continue; n=$((n + 1)); dry "$(basename "$f" .sh)" bash "$f" || bad=1; done
  echo "  $n piece script(s)"
  if [ -n "${REQUIRE_ALL:-}" ]; then
    local p; for p in 1 2 3 4 5 6 7 8 9 10 11 12; do [ -f "autodl/m10_$p.sh" ] || { echo "  no autodl/m10_$p.sh"; bad=1; }; done
  fi
  return $bad
}

# Stand-in pieces: a gate that passes, two pieces that each write one result.
fake_pieces() {
  local d=$TMP/pieces; mkdir -p "$d"
  cat > "$d/m10_1.sh" <<EOF
#!/usr/bin/env bash
source "$HERE/m10_lib.sh"
echo pass > "\$STATE/gate_verdict"; finish
EOF
  local p; for p in m10_2 m10_3; do
    cat > "$d/$p.sh" <<EOF
#!/usr/bin/env bash
source "$HERE/m10_lib.sh"
step "$p" ms python -m bench.offline --out ${p}_standin; finish
EOF
  done
  echo "$d"
}
resumption() {
  local d data=$TMP/resumption out1=$TMP/resumption1.out out2=$TMP/resumption2.out bad=0
  d=$(fake_pieces)
  DRY=1 DATA=$data PIECE_DIR=$d DRY_FAIL=m10_3 GRACE_S=0 bash autodl/m10_chain.sh > "$out1" 2>&1
  [ -f "$data/m10_state/m10_2.DONE" ] || { echo "  run 1: m10_2 not done"; bad=1; }
  ls "$data/m10_state"/m10_3.FAILED.* >/dev/null 2>&1 || { echo "  run 1: m10_3 did not fail"; bad=1; }
  ls "$data"/m10_quarantine/m10_3.*/results/h800/m10_3_standin.dry >/dev/null 2>&1 || { echo "  run 1: m10_3's partial file not in quarantine"; bad=1; }
  [ ! -e "$data/results/h800/m10_3_standin.dry" ] || { echo "  run 1: m10_3's partial file still among the results"; bad=1; }
  DRY=1 DATA=$data PIECE_DIR=$d GRACE_S=0 bash autodl/m10_chain.sh > "$out2" 2>&1
  local s; for s in check anchors rehearsal calibrate m10_1 m10_2; do
    grep -q "stage $s: done already" "$out2" || { echo "  run 2: $s ran again"; bad=1; }
  done
  [ -f "$data/m10_state/m10_3.DONE" ] && grep -q "stage m10_3: start" "$out2" || { echo "  run 2: m10_3 not redone"; bad=1; }
  [ -f "$data/results/h800/m10_3_standin.dry" ] || { echo "  run 2: m10_3's result missing"; bad=1; }
  [ -f "$data/store/$(hostname)/results/h800/m10_2_standin.dry" ] || { echo "  m10_2's result not copied to the store"; bad=1; }
  [ $bad = 0 ] && echo "  run 1 failed m10_3 and quarantined its file; run 2 redid only m10_3"
  return $bad
}

# The library is sourced for real (not dry) with its exit trap cleared, as in step 9; nvidia-smi is
# a function that reports whatever $in_use says. The stand-in's name reaches the inner shell through
# the environment, so that no command line but the stand-in's own carries it.
forced_stop() {
  local out=$TMP/forced_stop.out
  DRY="" REHEARSAL="" DATA=$TMP/forced-stop DECOY="m10-static-standin-$$" bash -c '
    source "$1/m10_lib.sh" > /dev/null 2>&1; trap - EXIT
    SERVER_PATTERNS=$DECOY STOP_WAIT_S=2 GPU_IDLE_S=2
    in_use=0; nvidia-smi() { echo "$in_use"; }
    bash -c "trap \"\" TERM; sleep 300 & wait" "$DECOY" &
    sleep 1
    pids=$(server_pids | tr "\n" " ")
    [ "$(echo $pids | wc -w)" = 2 ] || { echo "  expected the stand-in and its child, found: $pids"; exit 1; }
    stop_server > "$2" 2>&1 || { echo "  stop_server failed on an idle GPU"; cat "$2"; exit 1; }
    running $pids && { echo "  the stand-in survived stop_server: $pids"; exit 1; }
    grep -q SIGKILL "$2" || { echo "  stop_server did not report the SIGKILL"; exit 1; }
    in_use=70628
    stop_server >> "$2" 2>&1 && { echo "  stop_server succeeded with memory in use"; exit 1; }
    start_miniserve "$2.server" --model none >> "$2" 2>&1 && { echo "  a server was started with memory in use"; exit 1; }
    grep -q "no server started" "$2" || { echo "  no refusal to start a server"; exit 1; }
    echo "  SIGKILL after an ignored SIGTERM (stand-in and child gone); memory in use: stop fails, no server started"
  ' _ "${LIB_DIR:-$HERE}" "$out" || return 1
  # The chain: its guard ends it before the first stage when the GPU is not idle. Sourced, not run,
  # with the stages cut off, so only the guard and the end of the chain execute.
  local chain=$TMP/guard_chain.sh gout=$TMP/guard.out
  sed -n '1,/^guard() {/p' autodl/m10_chain.sh | sed '$d' > "$chain"
  sed -n '/^guard() {/,/^}/p' autodl/m10_chain.sh >> "$chain"
  echo 'stop_server() { return 1; }; nvidia-smi() { echo "4242, standin, 70628 MiB"; }; guard m10_2; echo "stage m10_2: start"' >> "$chain"
  cp "$chain" autodl/.static_guard_chain.sh
  DRY=1 DATA=$TMP/guard GRACE_S=0 bash autodl/.static_guard_chain.sh > "$gout" 2>&1; local rc=$?
  rm -f autodl/.static_guard_chain.sh
  grep -q "GPU not idle before stage m10_2" "$gout" && grep -q "chain: the GPU is not idle before m10_2" "$gout" \
    && ! grep -q "stage m10_2: start" "$gout" && [ $rc != 0 ] || { echo "  the guard did not end the chain (exit $rc)"; tail -5 "$gout"; return 1; }
  echo "  a chain whose GPU is not idle ends before the stage (exit $rc)"
}

# expect N PATTERN...: the dry retest's expansion has exactly N "DRY:" lines matching every PATTERN
# (extended regular expressions, all of them on the same line).
expect() {
  local n=$1 got p lines; shift
  lines=$(grep '^DRY: ' "$RETEST_OUT")
  for p in "$@"; do lines=$(grep -E -- "$p" <<< "$lines"); done
  got=$(grep -c . <<< "$lines")
  [ "$got" = "$n" ] || { echo "  expected $n line(s) with: $*; got $got"; return 1; }
}
retest() {
  local data=$TMP/dry-retest bad=0 s
  RETEST_OUT=$TMP/retest.out
  DRY=1 DATA=$data GRACE_S=0 bash autodl/m10_retest.sh > "$RETEST_OUT" 2>&1 || { tail -20 "$RETEST_OUT"; return 1; }
  for s in check probe anchors rehearsal m10_1 fingerprint bridge_2 retest_2 retest_12 retest_6 round_12 timeline_6 cache_6 extra_7 stepkv_7 timeline_2; do
    [ -f "$data/m10_retest_state/$s.DONE" ] || { echo "  stage $s not done"; bad=1; }
  done
  [ ! -e "$data/m10_state" ] || { echo "  the retest wrote into M10's own state directory"; bad=1; }
  expect 1 'BURN_PY 300' || bad=1
  expect 5 'pytest' || bad=1   # the anchors stage's five test runs, and no other
  # weights.sh under the retest chain's exported MANIFEST still reads the weight list (no weights here:
  # every EAGLE-3 head is reported missing by name, not as an empty line of another manifest).
  local wv; wv=$(MANIFEST=autodl/m10_retest_manifest HF_HOME=$TMP/no-hf bash autodl/weights.sh --verify Tengyunw/qwen3_8b_eagle3 2>&1)
  grep -q 'missing Tengyunw/qwen3_8b_eagle3 pytorch_model.bin' <<< "$wv" && ! grep -qE 'missing +$' <<< "$wv" \
    || { echo "  weights.sh read another manifest under the chain's MANIFEST:"; echo "$wv" | tail -5; bad=1; }
  expect 1 'bench\.roofline --results-dir [^ ]+ --out m10_retest_roofline$' || bad=1
  expect 1 'pybench\.py compare --interp venv=[^ ]+ --rounds 5 --out [^ ]+/m10_retest_pybench\.json$' || bad=1
  expect 5 'bench\.serving .*--label miniserve-fused .*--out m10_2_bridge_serving_06b .*--concurrency 1 32$' || bad=1
  expect 5 'bench\.serving .*--label sglang .*--out m10_2_bridge_serving_06b .*--concurrency 1 32$' || bad=1
  expect 10 'bench\.serving .*m10_2_bridge_serving' || bad=1
  expect 5 'bench\.serving .*--label miniserve-fused .*--out m10_2_retest_serving_8b .*--concurrency 256 512 1024$' || bad=1
  expect 5 'bench\.serving .*--label sglang .*--out m10_2_retest_serving_8b .*--concurrency 256 512 1024$' || bad=1
  expect 5 'bench\.serving .*--label miniserve-fused .*--out m10_2_retest_serving_06b .*--concurrency 1024$' || bad=1
  expect 5 'bench\.serving .*--label sglang-default .*--out m10_2_retest_serving_06b .*--concurrency 1024$' || bad=1
  expect 20 'bench\.serving .*m10_2_retest_serving' || bad=1
  expect 1 'sglang_spec run .*--arm plain --max-running 32 .*--rounds 5 .*--out m10_12_retest_mtbench_sglang' || bad=1
  expect 1 'sglang_spec run .*--arm eagle3 --max-running 32 .*--rounds 5 .*--out m10_12_retest_tree .*--eagle-head tengyunw --tree 5,8,32' || bad=1
  expect 1 'sglang_spec run .*--arm eagle3 --max-running 32 .*--rounds 5 .*--out m10_12_retest_mtbench_sglang .*--results-dir [^ ]+$' || bad=1
  expect 1 'bench\.offline --model 8B .*--rounds 5 .*--workload mtbench .*--max-running 32 .*--arms spec_g2 spec_g4 spec_g6 --fused-ops --out m10_12_retest_mtbench_ours_fused$' || bad=1
  expect 2 'sglang_spec run .*--arm (standalone|eagle3_auto) --max-running 64 .*--rounds 5 .*--out m10_12_retest_random_sglang' || bad=1
  expect 5 'bench\.offline --model 0\.6B --max-running 1024 .*--ablate fused_ops .*--out m10_6_retest_bp_unique_c1024$' || bad=1
  expect 5 'bench\.blueprint run .*--out m10_6_retest_bp_unique_c1024 .*--max-running 1024 ' || bad=1
  expect 2 'bench\.blueprint table --out m10_6_retest_bp_unique_c1024 --arm fused_(on|off)' || bad=1
  expect 2 'nsys profile .*--cuda-graph-trace=node .*m10_2_decode256_8b_fused_(off|on) .*bench\.offline --model 8B .*--groups 256 .*--attn-workspace-mb 512 .*--arms fused_(off|on)' || bad=1
  expect 1 'nsys profile .*--capture-range=nvtx .*m10_12_round_ours_g4_c64 .*bench\.offline --model 8B .*--max-running 64 .*--arms spec_g4 --fused-ops' || bad=1
  expect 1 'nsys profile .*m10_12_round_sglang_standalone_c64 .*sglang_spec run .*--arm standalone --max-running 64 .*--rounds 1' || bad=1
  expect 2 'nsys profile .*--capture-range=nvtx .*m10_6_bp_timeline_unique_c(256|1024) .*bench\.blueprint run .*--rounds 1' || bad=1
  expect 2 'nsys profile .*--capture-range=nvtx .*m10_6_ours_timeline_unique_c(256|1024) .*bench\.offline --model 0\.6B .*--arms fused_on' || bad=1
  expect 10 'bench\.blueprint run .*--out m10_6_bp_cache_unique_c(256|1024)_clear .*--rounds 3 .*--clear-cache-each-run$' || bad=1
  expect 10 'bench\.blueprint run .*--out m10_6_bp_cache_unique_c(256|1024)_keep .*--rounds 3 .*--results-dir [^ ]+$' || bad=1
  expect 2 'bench\.offline .*--ablate policy --rounds 5 .*--out m10_7_policy_extra --groups [0-9]+$' || bad=1
  expect 2 'nsys profile .*--capture-range=nvtx .*m10_7_stepkv_scaled_(cache|fcfs) .*--rounds 1 --schedule-policy (cache|fcfs) --step-kv-log' || bad=1
  expect 2 'cuda-graph-trace=node' || bad=1   # only the 8B decode timelines
  [ $bad = 0 ] && echo "  every stage done in its own state directory; $(grep -c '^DRY: ' "$RETEST_OUT") command(s), as designed"
  return $bad
}
retest_resumption() {
  local data=$TMP/retest-resumption out1=$TMP/retest_resumption1.out out2=$TMP/retest_resumption2.out bad=0 s
  DRY=1 DATA=$data DRY_FAIL=retest_12 GRACE_S=0 bash autodl/m10_retest.sh > "$out1" 2>&1
  ls "$data/m10_retest_state"/retest_12.FAILED.* >/dev/null 2>&1 || { echo "  run 1: retest_12 did not fail"; bad=1; }
  ls "$data"/m10_retest_quarantine/retest_12.*/results/h800/m10_12_retest_* >/dev/null 2>&1 || { echo "  run 1: retest_12's partial files not in quarantine"; bad=1; }
  [ -f "$data/m10_retest_state/round_12.DONE" ] || { echo "  run 1: the chain did not go on after retest_12"; bad=1; }
  DRY=1 DATA=$data GRACE_S=0 bash autodl/m10_retest.sh > "$out2" 2>&1
  for s in check probe anchors rehearsal m10_1 retest_2 round_12 stepkv_7; do
    grep -q "stage $s: done already" "$out2" || { echo "  run 2: $s ran again"; bad=1; }
  done
  [ -f "$data/m10_retest_state/retest_12.DONE" ] && grep -q "stage retest_12: start" "$out2" || { echo "  run 2: retest_12 not redone"; bad=1; }
  [ -f "$data/store/$(hostname)/results/h800/m10_12_retest_tree.dry" ] || { echo "  retest_12's result not copied to the store"; bad=1; }
  [ $bad = 0 ] && echo "  run 1 failed retest_12 and quarantined its files; run 2 redid only retest_12"
  return $bad
}

step "1 bash -n" syntax
step "2 shellcheck" lint_sh
step "3 ruff" lint_py
step "4 py_compile" compile
step "5 standard-library unit tests" unit
step "6 dry: chain" dry chain bash autodl/m10_chain.sh
for s in check anchors rehearse calibrate pybench probe; do step "6 dry: m10_0.sh $s" dry "m10_0_$s" bash autodl/m10_0.sh "$s"; done
step "6 dry: pieces" pieces_dry
step "7 resumption" resumption
step "8 injection patch" patch_applies
step "9 rehearsal calibration" rehearsal_calib
step "10 m10_5 calibrates its own items" piece_calib
step "11 stopping a server" forced_stop
step "12 retest chain" retest
step "12 retest resumption" retest_resumption
el "outputs in $TMP"
finish
