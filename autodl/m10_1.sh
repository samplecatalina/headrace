#!/usr/bin/env bash
# M10.1: the merge gate on the H800, as the chain's m10_1 stage (every boot; also runs alone).
#
#   bash autodl/m10_1.sh
#
# 1. Until the gate has shown its sensitivity on this instance (results/h800 holds a passing
#    self-comparison and two caught injections, all made on this instance):
#    - self-comparison: HEAD against itself, every arm; it must pass. Its spread -- the largest of
#      every arm's |current - reference| / reference and of the reference's movement within the
#      session -- is logged, and flagged when above 1.25% (the 5% threshold is not changed);
#    - injected regressions: autodl/m10_1_inject.patch applied to a worktree of HEAD and committed
#      as a detached commit, run as the current side against HEAD: MINISERVE_INJECT=sync on both
#      0.6B arms and MINISERVE_INJECT=gpu on the 8B fused arm; every one of those arms must fail.
# 2. The comparison (every boot): HEAD against autodl/m10_manifest's gate_ref, every arm.
# 3. $STATE/gate_verdict = the comparison's verdict: pass, inconclusive or fail (also fail when the
#    gate did not complete). When step 1 ran and the self-comparison did not pass or an injection
#    was not caught, the gate has not shown it can see a regression here, and a pass becomes
#    inconclusive. Exit 0 on pass or inconclusive, non-zero on fail (the chain stops).
#
# Records: $RESULTS/m10_1_gate_<kind>.<run id>.json, kind = self, inject_sync, inject_gpu, formal
# (python -m bench.gate --record). The gate's runs and checkouts go to $DATA/m10_1_tmp, not to
# results. REHEARSAL=1: every arm cut to 1/16 of its requests with one run per process, the
# comparison only and against HEAD; any verdict counts as a pass (it shows that the gate runs) and
# $STATE/gate_verdict is left alone. DRY=1: commands are printed and each record is a stand-in
# with the verdict a working gate would give, so the steps after it can be followed.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
RUN_ID=$(date +%Y%m%dT%H%M%S)
LOG=$LOGS/m10_1_$RUN_ID.log
exec > >(tee -a "$LOG") 2>&1
GATE_TMP=$DATA/m10_1_tmp SHRINK=16
HEAD_C=$(head_commit)
INJECT_COMMIT="" VERDICT="" LAST=""

if [ -n "$DRY" ]; then mkdir -p "$GATE_TMP"
else rm -rf "$GATE_TMP" && mkdir -p "$GATE_TMP" && git -C "$REPO" worktree prune; fi

# rec FILE KEY: a top-level field of a gate record (empty when absent or unreadable).
rec() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$1" "$2" 2>/dev/null; }
# arm_verdicts FILE: "arm=verdict ..." of a record.
arm_verdicts() { python3 -c 'import json, sys; print(" ".join(k + "=" + str(v.get("verdict")) for k, v in json.load(open(sys.argv[1])).get("arms", {}).items()))' "$1" 2>/dev/null; }
# every_arm VERDICT FILE: the record's verdict, and every arm's, is VERDICT.
every_arm() {
  python3 -c 'import json, sys; d = json.load(open(sys.argv[2])); w = sys.argv[1]
sys.exit(0 if d.get("verdict") == w and all(a.get("verdict") == w for a in d.get("arms", {}).values()) else 1)' "$1" "$2" 2>/dev/null
}
# has_record KIND VERDICT: the results hold a record of KIND made on this instance whose verdict,
# and every arm's, is VERDICT. Only a record with the expected outcome counts, so the gate keeps
# showing its sensitivity on every boot until it has done so once.
has_record() {
  local f
  for f in "$RESULTS"/m10_1_gate_"$1".*.json; do
    [ -f "$f" ] && [ "$(rec "$f" instance)" = "$MINISERVE_INSTANCE" ] && every_arm "$2" "$f" && return 0
  done
  return 1
}
first_boot() { ! { has_record self pass && has_record inject_sync fail && has_record inject_gpu fail; }; }
# stand_in FILE KIND: a dry run's record, with the verdict a working gate gives for KIND.
stand_in() {
  local v=pass; case $2 in inject_*) v=fail;; esac
  printf '{"dry": true, "instance": "%s", "verdict": "%s", "max_deviation": 0.0, "arms": {}}\n' "$MINISERVE_INSTANCE" "$v" > "$1"
}

# gate KIND INJECT ARGS...: python -m bench.gate ARGS, its record in $RESULTS/m10_1_gate_KIND.$RUN_ID.json
# (LAST); INJECT (sync, gpu, or - for none) sets MINISERVE_INJECT. Sets VERDICT to the record's
# verdict, or "error" when there is no record (the gate refused, or an arm did not complete).
gate() {
  local kind=$1 inject=$2; shift 2
  local envs=("TMPDIR=$GATE_TMP")
  [ "$inject" = - ] || envs+=("MINISERVE_INJECT=$inject")
  LAST=$RESULTS/m10_1_gate_$kind.$RUN_ID.json
  rm -f "$LAST"
  ms env "${envs[@]}" python -m bench.gate "$@" --record "$LAST"
  [ -n "$DRY" ] && stand_in "$LAST" "$kind"
  VERDICT=""; [ -f "$LAST" ] && VERDICT=$(rec "$LAST" verdict)
  VERDICT=${VERDICT:-error}
  local av=""; [ "$VERDICT" = error ] || av=$(arm_verdicts "$LAST")
  if [ "$VERDICT" = error ]; then el "  $kind: no record, the gate did not complete"
  else el "  $kind: $VERDICT${av:+ ($av)}"; fi
}

# ---------------------------------------------------------------- step 1 (first boot)
self_compare() {
  gate self - --reference "$HEAD_C"
  [ "$VERDICT" = error ] && return 1
  local spread; spread=$(rec "$LAST" max_deviation)
  if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0.0125 else 1)' "${spread:-0}"; then
    el "  self-comparison spread $spread, above 0.0125: to be reported (the threshold stays at 5%)"
  else
    el "  self-comparison spread ${spread:-?} (at most 0.0125)"
  fi
  [ "$VERDICT" = pass ]
}
# inject_commit: HEAD with autodl/m10_1_inject.patch, committed in a scratch worktree as a detached
# commit (no branch points to it); sets INJECT_COMMIT.
inject_commit() {
  local patch=$HERE/m10_1_inject.patch wt=$GATE_TMP/inject-worktree
  local msg="Injected regressions for the merge gate's sensitivity check (MINISERVE_INJECT=sync|gpu)"
  if [ -n "$DRY" ]; then
    git -C "$REPO" apply --check "$patch" || return 1
    dry git -C "$REPO" worktree add --detach --quiet "$wt" "$HEAD_C"
    dry git -C "$wt" apply "$patch"
    dry git -C "$wt" commit -q -a -m "\"$msg\""
    dry git -C "$REPO" worktree remove --force "$wt"
    INJECT_COMMIT=DRY_INJECTED_COMMIT
    return 0
  fi
  git -C "$REPO" worktree add --detach --quiet "$wt" "$HEAD_C" || return 1
  if git -C "$wt" apply "$patch" && git -C "$wt" -c user.name=m10_1 -c user.email=m10_1@localhost commit -q -a -m "$msg"; then
    INJECT_COMMIT=$(git -C "$wt" rev-parse HEAD)
  fi
  git -C "$REPO" worktree remove --force "$wt"
  [ -n "$INJECT_COMMIT" ] && el "  injected commit $INJECT_COMMIT (detached, parent ${HEAD_C:0:12})"
}
# injected KIND ARMS: the injected commit against HEAD on ARMS; every arm must fail.
injected() {
  gate "inject_$1" "$1" --reference "$HEAD_C" --current "$INJECT_COMMIT" --arms "$2"
  every_arm fail "$LAST"
}

# ---------------------------------------------------------------- step 2 and the rehearsal
formal() { gate formal - --reference "$REF"; [ "$VERDICT" = pass ] || [ "$VERDICT" = inconclusive ]; }
rehearse() { gate formal - --reference "$HEAD_C" --shrink "$SHRINK"; [ "$VERDICT" != error ]; }
have_ref() { [ -n "$REF" ] && el "  gate_ref $REF"; }

el "m10_1: the merge gate, instance $MINISERVE_INSTANCE, HEAD ${HEAD_C:0:12}${REHEARSAL:+ (rehearsal)}${DRY:+ (dry run)}"
if [ -n "$REHEARSAL" ]; then
  step "rehearsal: HEAD against itself, arms cut to 1/$SHRINK, one run per process" rehearse
  finish
fi

rm -f "$STATE/gate_verdict"
REF=$(manifest gate_ref)
must "reference commit (autodl/m10_manifest gate_ref)" have_ref

NOT_SHOWN=()   # why the gate has not shown on this instance that it catches a regression
if first_boot; then
  el "first boot of instance $MINISERVE_INSTANCE: self-comparison and injected regressions"
  step "self-comparison: HEAD against itself, every arm" self_compare
  step "injected regressions: a detached commit of HEAD with autodl/m10_1_inject.patch" inject_commit
  if [ -n "$INJECT_COMMIT" ]; then
    step "injected sync: both 0.6B arms must fail" injected sync h800_06b_unique,h800_06b_shared
    step "injected gpu: the 8B fused arm must fail" injected gpu h800_8b_fused
  fi
  # These decide only whether a pass below can stand; they do not fail the stage themselves.
  NOT_SHOWN=("${FAILED[@]}"); FAILED=()
else
  el "instance $MINISERVE_INSTANCE has its self-comparison and injection records: the comparison only"
fi

step "the comparison: HEAD against gate_ref ${REF:0:12}, every arm" formal
V=$VERDICT; [ "$V" = error ] && V=fail
if [ "$V" = pass ] && [ ${#NOT_SHOWN[@]} -gt 0 ]; then
  el "the gate's sensitivity was not shown on this instance (${NOT_SHOWN[*]}): pass becomes inconclusive"
  V=inconclusive
fi
echo "$V" > "$STATE/gate_verdict"
el "gate verdict: $V (in $STATE/gate_verdict)"
finish
