#!/usr/bin/env bash
# Every M10 measurement in one boot of one H800 instance, as a chain of stages that can be resumed.
#
#   nohup bash autodl/m10_chain.sh > $DATA/logs/m10_chain.out 2>&1 &
#   ONLY=STAGE bash autodl/m10_chain.sh           one stage (for diagnosis)
#
# Stages, in order (scope = when a completed stage runs again):
#   check       boot      preflight, environments, HEAD and image as in autodl/m10_manifest  -> stop on failure
#   anchors     boot      correctness anchors (autodl/m10_0.sh anchors)                     -> stop on failure
#   rehearsal   commit    every piece with reduced parameters; a failing piece is skipped later;
#                         a failing gate stops the chain
#   calibrate   instance  constants for sizing the workloads (autodl/m10_0.sh calibrate); an item that
#                         fails only fails the pieces that need it
#   m10_1       boot      the merge gate: not passing stops the chain; "inconclusive" goes on and is
#                         recorded in every later sidecar (MINISERVE_GATE)
#   m10_2 ... m10_12      once each, on whichever instance: a failure (its own anchor included) moves
#                         that piece's partial files to quarantine and the chain goes on
# Then every m10_* result and timeline is copied to the file storage, every copy is checked against
# its source, and the instance shuts down -- not if the check fails. Each stage's files are also
# copied as soon as it completes, so a reclaimed instance loses at most the stage it was in.
#
# Every stage starts on an idle GPU: servers an earlier stage left behind are stopped first, and if
# memory is still held after that the chain ends there (copy, shutdown) instead of running every
# later stage into a GPU that cannot hold it.
#
# Run it again after an interruption or a fix: completed stages are skipped by their markers
# ($DATA/m10_state), a failed piece runs again. A failed piece is not retried within one run.
# Knobs: PIECE_DIR (where m10_<n>.sh live), NO_SHUTDOWN=1, GRACE_S, DRY=1 (see m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
PIECE_DIR=${PIECE_DIR:-$HERE}
ONLY=${ONLY:-} NO_SHUTDOWN=${NO_SHUTDOWN:-}
PIECES="m10_2 m10_3 m10_4 m10_5 m10_6 m10_7 m10_8 m10_9 m10_10 m10_11 m10_12"
LOG=$LOGS/m10_chain_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
export PIECE_DIR

# Timeout of a stage, hours: three times its estimate; 12 until a piece has an estimate.
declare -A HOURS=([check]=1 [anchors]=3 [rehearsal]=8 [calibrate]=8 [m10_1]=4
  [m10_2]=27 [m10_3]=28 [m10_4]=8 [m10_5]=18 [m10_6]=9 [m10_7]=11 [m10_8]=3 [m10_9]=8
  [m10_10]=4 [m10_11]=3 [m10_12]=18)
hours() { echo "${HOURS[$1]:-12}"; }
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

# final_copy: every m10_* file under RESULTS and PROF, the logs, the markers and the quarantine,
# to the file storage; every copied result checked against its source.
final_copy() {
  local base=$REPO dest=$STORE/$MINISERVE_INSTANCE rr rp list
  case $RESULTS in /*) base=$DATA;; esac
  rr=${RESULTS#"$base"/}; rp=${PROF#"$base"/}
  list=$(mktemp)
  (cd "$base" && find "$rr" "$rp" -type f -path '*/m10_*' 2>/dev/null | sort) > "$list"
  mkdir -p "$dest" || return 1
  if [ -s "$list" ]; then
    (cd "$base" && tar cf - -T "$list" | tar xf - -C "$dest" && xargs -a "$list" -d '\n' sha256sum > "$dest/sha256.txt") || return 1
    (cd "$dest" && sha256sum -c --quiet sha256.txt) || { el "copy check FAILED"; return 1; }
  fi
  cp -r "$LOGS" "$STATE" "$QUARANTINE" "$dest/" || return 1
  el "copied $(wc -l < "$list") result file(s) to $dest, checksums match"
  rm -f "$list"
}
end_chain() {   # end_chain STATUS MESSAGE
  el "chain: $2"
  el "pieces done: ${DONE_P[*]:-none}; failed: ${FAILED_P[*]:-none}; skipped: ${SKIPPED_P[*]:-none}; no script: ${MISSING_P[*]:-none}"
  if final_copy; then
    if [ -n "$DRY" ] || [ -n "$NO_SHUTDOWN" ] || [ -n "$ONLY" ]; then el "no shutdown (dry run, NO_SHUTDOWN or ONLY)"
    else el "shutdown in ${GRACE_S}s"; sleep "$GRACE_S"; /usr/bin/shutdown; fi
  else
    el "copy failed: NOT shutting down"
  fi
  exit "$1"
}
DONE_P=() FAILED_P=() SKIPPED_P=() MISSING_P=()
# guard STAGE: STAGE starts on an idle GPU, or the chain ends. stop_server (m9_lib.sh; nothing in a
# dry run) stops whatever server is left, with SIGKILL if it must, and waits for the memory.
guard() {
  stop_server && return 0
  el "GPU not idle before stage $1: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
  end_chain 1 "the GPU is not idle before $1 and no server of this chain holds it: nothing later could be measured"
}

el "m10 chain: instance $MINISERVE_INSTANCE, commit $(git -C "$REPO" rev-parse --short HEAD), boot $(boot_id), calibration $CALIB${DRY:+ (dry run, DATA=$DATA)}"
if want check; then guard check; stage check boot "$(hours check)" - bash "$HERE/m10_0.sh" check || end_chain 1 "check failed"; fi
if want anchors; then guard anchors; stage anchors boot "$(hours anchors)" - bash "$HERE/m10_0.sh" anchors || end_chain 1 "anchors failed: the code itself is wrong, nothing is measured"; fi
if want rehearsal; then guard rehearsal; stage rehearsal commit "$(hours rehearsal)" - bash "$HERE/m10_0.sh" rehearse || end_chain 1 "the gate's rehearsal failed"; fi
if want calibrate; then guard calibrate; stage calibrate instance "$(hours calibrate)" m10_0_cal,m10_0_calibration,m10_0_pybench bash "$HERE/m10_0.sh" calibrate \
  || el "calibration failed: pieces that need it will fail"; fi

if want m10_1; then
  if stage_skipped m10_1; then end_chain 1 "the gate is marked skipped at this commit"; fi
  if [ -f "$PIECE_DIR/m10_1.sh" ]; then
    guard m10_1
    stage m10_1 boot "$(hours m10_1)" m10_1_ bash "$PIECE_DIR/m10_1.sh"; rc=$?
    verdict=$(cat "$STATE/gate_verdict" 2>/dev/null || true)
    [ "$rc" = 0 ] || end_chain 1 "the gate did not pass (${verdict:-no verdict}): later numbers would measure regressed code"
    export MINISERVE_GATE=${verdict:-pass}
    el "gate: $MINISERVE_GATE"
  elif [ -n "$DRY" ]; then el "no gate script $PIECE_DIR/m10_1.sh (dry run: going on)"
  else end_chain 1 "no gate script $PIECE_DIR/m10_1.sh"; fi
fi

for p in $PIECES; do
  want "$p" || continue
  s=$PIECE_DIR/$p.sh
  [ -f "$s" ] || { el "stage $p: no script $s"; MISSING_P+=("$p"); continue; }
  if stage_skipped "$p"; then SKIPPED_P+=("$p"); el "stage $p: skipped ($(sed -n 's/^reason=//p' "$STATE/$p.SKIPPED"))"; continue; fi
  guard "$p"
  if stage "$p" once "$(hours "$p")" "${p}_" bash "$s"; then DONE_P+=("$p"); else FAILED_P+=("$p"); fi
done

end_chain "${#FAILED_P[@]}" "end"
