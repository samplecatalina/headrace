# shellcheck shell=bash
# Shared by autodl/m10_*.sh and autodl/m10_chain.sh: the H800 job library (m9_lib.sh) plus what a
# chain of many groups in one boot needs -- stage markers, quarantine of a failed group's partial
# files, dry runs, rehearsals, and workload parameters computed from the calibration.
#
#   DRY=1        expand without running: every function that would start a process on the GPU,
#                a server or an environment check prints "DRY: <command>" and succeeds instead.
#                Loops, rotations and plan still run, so the output is the exact command list a
#                real run would execute, with the computed parameters. No torch, no container,
#                no GPU. DATA defaults to a scratch directory; results go there, not into the
#                repository. DRY_FAIL=STAGE makes that stage fail after it ran (tests resumption).
#   REHEARSAL=1  each script's reduced parameters; outputs under $DATA/rehearsal/m10; the example
#                calibration. A rehearsal shows that a script runs, not what it will measure.
#   CALIB        calibration file; default results/h800/m10_0_calibration.json, or the example one
#                (autodl/m10_calibration.example.json) in a dry run. A rehearsal always uses the
#                example one, whatever CALIB it inherits (REHEARSAL_CALIB overrides).
#   M10_SET      empty for M10's own chain; "retest" for autodl/m10_retest.sh, whose boot keeps its
#                stage markers, quarantine, manifest and file-storage copies apart from the first
#                ones: $DATA/m10_retest_state, $DATA/m10_retest_quarantine, autodl/m10_retest_manifest,
#                /root/autodl-fs/m10_retest_results. Exported, so every script a chain starts agrees.
#
# Stages (autodl/m10_chain.sh): $STATE/<stage>.DONE holds key=value lines (stage, instance, boot,
# commit, calibration hash, start, end) and then "file <sha256> <path>" lines for the files the
# stage wrote. A failed stage leaves <stage>.FAILED.<time>, and its files are moved to
# $QUARANTINE/<stage>.<time>/, so a group's results either come whole from one successful run or
# not at all.
HERE=${HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
DRY=${DRY:-} REHEARSAL=${REHEARSAL:-}
if [ -n "$DRY" ]; then
  DATA=${DATA:-$(mktemp -d "${TMPDIR:-/tmp}/m10-dry.XXXXXX")}
  RESULTS=${RESULTS:-$DATA/results/h800} PROF=${PROF:-$DATA/profiling/h800} LOGS=${LOGS:-$DATA/logs}
  STORE=${STORE:-$DATA/store}
  export DATA RESULTS PROF LOGS STORE
fi
if [ -n "$REHEARSAL" ] && [ -z "$DRY" ]; then
  DATA=${DATA:-/root/autodl-tmp}
  RESULTS=$DATA/rehearsal/m10/results PROF=$DATA/rehearsal/m10/profiling LOGS=$DATA/rehearsal/m10/logs
  export RESULTS PROF LOGS
fi
M10_SET=${M10_SET:-}; export M10_SET
SET_TAG=${M10_SET:+_$M10_SET}   # "" or "_retest"
STORE=${STORE:-/root/autodl-fs/m10${SET_TAG}_results}   # before m9_lib.sh, which defaults it to M9's directory
# shellcheck source=autodl/m9_lib.sh
source "$HERE/m9_lib.sh"
STATE=${STATE:-$DATA/m10${SET_TAG}_state} QUARANTINE=${QUARANTINE:-$DATA/m10${SET_TAG}_quarantine}
# WARMUP_MAX_S: the longest warm-up of every measuring process (bench.offline, bench.blueprint,
# bench.sglang_spec) in a piece. Warm-up ends as soon as the SM clock settles (bench/sidecar.py
# warm_up), at the earliest by comparing a pass with the previous pass of the same arm, so a
# process that alternates k arms needs at least k + 1 passes; at the largest caps one pass takes
# minutes (8B, cap 256, two-model: 85 s, three arms), and a fixed 90 or 300 s ended warm-ups that
# had not had the chance to settle. A longer limit costs nothing where the clock settles early.
WARMUP_MAX_S=${WARMUP_MAX_S:-1800}
mkdir -p "$STATE" "$QUARANTINE"
if [ -n "$REHEARSAL" ] && [ -z "$DRY" ]; then
  # A rehearsal always runs on the example calibration: it comes before the calibration stage, and
  # the chain that starts it has exported CALIB naming the formal file, which does not exist yet.
  # REHEARSAL_CALIB overrides (to rehearse against another calibration on purpose).
  CALIB=${REHEARSAL_CALIB:-$HERE/m10_calibration.example.json}; CALIB_FORMAL=""
elif [ -n "$DRY" ]; then
  CALIB=${CALIB:-$HERE/m10_calibration.example.json}; CALIB_FORMAL=""
else
  CALIB=${CALIB:-$RESULTS/m10_0_calibration.json}; CALIB_FORMAL="--formal"
fi
export CALIB

# plan PIECE: set the piece's workload parameters (exported variables) from the calibration,
# through bench/m10_plan.py, the only place the formulas live. Fails if an item it needs is
# missing, or if a real run is handed the example calibration.
plan() {
  local out
  out=$(cd "$REPO" && python3 -m bench.m10_plan plan --calib "$CALIB" $CALIB_FORMAL "$1") || { el "plan $1: no parameters (calibration $CALIB)"; return 1; }
  eval "$out"
  el "plan $1: $(echo "$out" | sed 's/^export //' | tr '\n' ' ')"
  # A rehearsal runs before the calibration, on the example file, whose pools are earlier
  # measurements or placeholders that this instance may not have room for: every pool is cut
  # to 0.75 of the planned value (multiple of 16), so a rehearsal fails only for a broken script.
  # Other parameters stay as planned; rehearsals run small enough to fit either way.
  if [ -n "$REHEARSAL" ]; then
    local v
    for v in $(echo "$out" | sed -n 's/^export \(POOL[A-Z0-9_]*\)=.*/\1/p'); do
      printf -v "$v" '%s' "$(( ${!v} * 3 / 4 / 16 * 16 ))"; export "${v?}"
      el "  rehearsal: $v cut to ${!v}"
    done
  fi
}

boot_id() { cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown; }
head_commit() { git -C "$REPO" rev-parse HEAD; }
# MANIFEST: what a boot measures with (autodl/m10_manifest, or autodl/m10_retest_manifest).
MANIFEST=${MANIFEST:-$HERE/m10${SET_TAG}_manifest}
manifest() { sed -n "s/^$1=//p" "$MANIFEST" | awk '{print $1}'; }   # manifest KEY

# ---------------------------------------------------------------- dry runs
if [ -n "$DRY" ]; then
  dry() { echo "DRY: $*"; }
  # A command that names an output (--out NAME) leaves a placeholder result, so that the chain's
  # bookkeeping (file lists, quarantine) can be exercised without running anything.
  dry_out() {
    local prev="" a
    for a in "$@"; do
      if [ "$prev" = "--out" ]; then
        case $a in */*) mkdir -p "$(dirname "$a")" && echo dry > "$a";; *) echo dry > "$RESULTS/$a.dry";; esac
      fi
      prev=$a
    done
  }
  ms() { dry ms "$@"; dry_out "$@"; }
  in_env() { dry in_env "$@"; dry_out "$@"; }
  load() { dry load "$@"; dry_out "$@"; }
  start_miniserve() { local log=$1; shift; dry start_miniserve "$@"; PORT=18000; }
  start_sglang() { local log=$1; shift; dry start_sglang "$@"; PORT=19000; }
  stop_server() { :; }
  gpu_idle() { :; }
  env_check() { dry env_check "$@"; }
  ms_check() { dry ms_check; }
  m9_preflight() { dry m9_preflight "$@"; }
  selfstop() { dry selfstop "$@"; }
  model_dir() { echo "/cache/huggingface/hub/models--DRY--$1/snapshots/DRY"; }
  model_repo() { echo "DRY/$1"; }
fi

# ---------------------------------------------------------------- stages
# stage_valid NAME SCOPE: NAME has a DONE marker that still holds for SCOPE (once: any; boot: this
# boot; instance: this instance; commit: this commit).
stage_valid() {
  local m=$STATE/$1.DONE
  [ -f "$m" ] || return 1
  case $2 in
    once) return 0;;
    boot) [ "$(sed -n 's/^boot=//p' "$m")" = "$(boot_id)" ];;
    instance) [ "$(sed -n 's/^instance=//p' "$m")" = "$MINISERVE_INSTANCE" ];;
    commit) [ "$(sed -n 's/^commit=//p' "$m")" = "$(head_commit)" ];;
    *) el "unknown scope $2"; return 1;;
  esac
}
# stage_skipped NAME: a marker says NAME is not to run at this commit (its rehearsal failed).
stage_skipped() { [ -f "$STATE/$1.SKIPPED" ] && [ "$(sed -n 's/^commit=//p' "$STATE/$1.SKIPPED")" = "$(head_commit)" ]; }
# new_files STAMP PREFIX...: files under RESULTS and PROF newer than STAMP whose top-level entry
# there (a file, or a directory such as a genai-bench output) starts with one of the prefixes.
new_files() {
  local stamp=$1 root f rel top p; shift
  for root in "$RESULTS" "$PROF"; do
    [ -d "$root" ] || continue
    find "$root" -type f -newer "$stamp" 2>/dev/null | while read -r f; do
      rel=${f#"$root"/}; top=${rel%%/*}
      for p in "$@"; do case $top in "$p"*) echo "$f"; break;; esac; done
    done
  done | sort -u
}
# relpath FILE: FILE's path below the repository or the data disk (how it is laid out in copies).
relpath() { local r=${1#"$REPO"/}; echo "${r#"$DATA"/}"; }
calib_sha() { [ -f "$CALIB" ] && sha256sum "$CALIB" | cut -c1-16 || echo none; }
# copy_store MARKER: copy the files a DONE marker lists (and the marker) to the file storage,
# keeping their paths below $DATA or the repository, and check every copy.
copy_store() {
  local marker=$1 dest=$STORE/$MINISERVE_INSTANCE sum f rel bad=0
  mkdir -p "$dest/m10_state" || return 1
  while read -r tag sum f; do
    [ "$tag" = file ] || continue
    rel=$(relpath "$f")
    mkdir -p "$dest/$(dirname "$rel")" && cp -p "$f" "$dest/$rel" || { bad=1; continue; }
    [ "$(sha256sum "$dest/$rel" | cut -d' ' -f1)" = "$sum" ] || { el "  copy of $rel differs"; bad=1; }
  done < "$marker"
  cp -p "$marker" "$dest/m10_state/" || bad=1
  return $bad
}
# stage NAME SCOPE TIMEOUT_H PREFIXES CMD...: run CMD as stage NAME unless a marker says it is done
# for SCOPE. PREFIXES (comma-separated, or "-") name the files the stage writes into RESULTS/PROF.
# Returns CMD's status (0 when skipped).
stage() {
  local name=$1 scope=$2 hours=$3 prefixes=$4; shift 4
  if stage_valid "$name" "$scope"; then el "stage $name: done already ($scope), skipped"; return 0; fi
  if stage_skipped "$name"; then el "stage $name: skipped at this commit ($(sed -n 's/^reason=//p' "$STATE/$name.SKIPPED"))"; return 0; fi
  local stamp=$STATE/$name.start t0 rc files ts
  touch "$stamp"; sleep 1; t0=$(date -Is)
  el "stage $name: start (timeout ${hours} h)"
  timeout "$((hours * 3600))" "$@"; rc=$?
  [ -n "$DRY" ] && [ "${DRY_FAIL:-}" = "$name" ] && { el "stage $name: DRY_FAIL"; rc=1; }
  files=""; [ "$prefixes" != "-" ] && files=$(new_files "$stamp" ${prefixes//,/ })
  if [ $rc = 0 ]; then
    {
      echo "stage=$name"; echo "scope=$scope"; echo "instance=$MINISERVE_INSTANCE"; echo "boot=$(boot_id)"
      echo "commit=$(head_commit)"; echo "calib=$(calib_sha)"; echo "start=$t0"; echo "end=$(date -Is)"
      for f in $files; do echo "file $(sha256sum "$f" | cut -d' ' -f1) $f"; done
    } > "$STATE/$name.DONE"
    rm -f "$stamp"
    if copy_store "$STATE/$name.DONE"; then el "stage $name: done, $(echo "$files" | grep -c .) file(s), copied"
    else el "stage $name: done, but the copy to $STORE failed"; fi
  else
    ts=$(date +%Y%m%dT%H%M%S)
    { echo "stage=$name"; echo "rc=$rc"; echo "boot=$(boot_id)"; echo "commit=$(head_commit)"; echo "start=$t0"; echo "end=$(date -Is)"; } > "$STATE/$name.FAILED.$ts"
    for f in $files; do
      mkdir -p "$QUARANTINE/$name.$ts/$(dirname "$(relpath "$f")")" && mv "$f" "$QUARANTINE/$name.$ts/$(relpath "$f")"
    done
    rm -f "$stamp"
    el "stage $name: FAILED (exit $rc); $(echo "$files" | grep -c .) partial file(s) moved to $QUARANTINE/$name.$ts"
  fi
  return $rc
}
# skip_stage NAME REASON: mark NAME as not to run at this commit.
skip_stage() { { echo "stage=$1"; echo "commit=$(head_commit)"; echo "reason=$2"; } > "$STATE/$1.SKIPPED"; el "stage $1: will be skipped ($2)"; }
