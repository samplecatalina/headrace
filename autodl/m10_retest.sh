#!/usr/bin/env bash
# M10's retest boot, on one H800 instance: the groups whose two arms ran at SM clocks too far apart
# to decide (the second chain ran on a card in thermal slowdown), measured again as groups of their
# own, and diagnostics for explanations the readings could only infer. One chain of stages that can
# be resumed, as autodl/m10_chain.sh, but with its own markers, quarantine, manifest and file-storage
# directory (M10_SET=retest: $DATA/m10_retest_state, $DATA/m10_retest_quarantine,
# autodl/m10_retest_manifest, /root/autodl-fs/m10_retest_results).
#
#   nohup bash autodl/m10_retest.sh > $DATA/logs/m10_retest.out 2>&1 &   (from a non-login ssh command)
#   ONLY=STAGE bash autodl/m10_retest.sh                                  one stage (for diagnosis)
#
# Stages, in order (scope = when a completed stage runs again):
#   check       boot    preflight, environments, HEAD and image as in the manifest; then the
#                       calibration must be the manifest's (the groups keep the pools they had)
#   probe       boot    the GPU under full load for PROBE_S (300 s), sampled every second
#                       (autodl/m10_0.sh probe): a thermal slowdown in any sample ends the chain
#                       (copy, shutdown) before anything is measured
#   anchors     boot    the correctness anchors (autodl/m10_0.sh anchors). They run every test the
#                       pieces' own anchors run (tests/test_engine.py, tests/test_fused.py on 0.6B with
#                       the 1.7B and the 8B speculative targets), so the stages below do not run them
#                       again (M10_ANCHORED=1)
#   rehearsal   commit  the gate and every measuring stage with reduced parameters; a stage that fails
#                       is skipped at this commit, a failing gate stops the chain
#   m10_1       boot    the merge gate (autodl/m10_1.sh): not passing stops the chain
#   then once each: first what the readings of this instance are set against (when the retest runs on
#   another instance than the groups it repeats), then in order of what a retest can change most:
#     fingerprint autodl/m10_0.sh fingerprint       copy, read and GEMM rates; the pure-Python
#                                                   micro-benchmark      m10_retest_roofline*, m10_retest_pybench*
#     bridge_2    autodl/m10_2.sh bridge            0.6B fused / sglang at 1 and 32, a pair that ran
#                                                   cleanly on the earlier instance       m10_2_bridge_*
#     retest_2    autodl/m10_2.sh retest            8B fused / sglang at 256, 512, 1,024; 0.6B fused /
#                                                   sglang-default at 1,024               m10_2_retest_*
#     retest_12   autodl/m10_12.sh retest           MT-Bench cap 32: the tree (5,8,32) and its plain
#                                                   denominator, eagle3 against this engine's two-model
#                                                   path; random cap 64: eagle3_auto against standalone
#                                                                                          m10_12_retest_*
#     retest_6    autodl/m10_6.sh retest            unique at cap 1,024, this engine (both operator
#                                                   paths) against mini-sglang             m10_6_retest_*
#     round_12    autodl/m10_12.sh round_timelines  one speculative run each engine, cap 64, nsys
#                                                                                          m10_12_round_*
#     timeline_6  autodl/m10_6.sh bp_timelines      mini-sglang and this engine on unique, caps 256
#                                                   and 1,024, nsys       m10_6_bp_timeline_*, m10_6_ours_timeline_*
#     cache_6     autodl/m10_6.sh bp_cache          mini-sglang on unique with and without emptying
#                                                   its prefix cache before each timed run  m10_6_bp_cache_*
#     extra_7     autodl/m10_7.sh extra             the policy workload at loads 0.60 and 0.80
#                                                                                          m10_7_policy_extra*
#     stepkv_7    autodl/m10_7.sh stepkv            per-step timelines at load 1.10, cache and fcfs
#                                                              m10_7_stepkv_scaled_*, m10_7_stepattn_scaled_*
#     timeline_2  autodl/m10_2.sh timeline_8b       8B decode at batch 256, both operator paths, nsys
#                                                                                          m10_2_decode256_8b_*
# A failing stage moves only its own new files to quarantine, and the chain goes on. There is no
# calibration stage: every group is sized from the calibration M10's groups were.
# Then every completed stage's files, the logs, the markers and the quarantine go to the file
# storage, each copy is checked, and the instance shuts down -- not if a check fails.
# Knobs: NO_SHUTDOWN=1, GRACE_S, PROBE_S, DRY=1 (autodl/m10_lib.sh).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export M10_SET=retest
# shellcheck source=autodl/m10_lib.sh
source "$HERE/m10_lib.sh"
ONLY=${ONLY:-} NO_SHUTDOWN=${NO_SHUTDOWN:-}
export STATE QUARANTINE MANIFEST PROBE_S=${PROBE_S:-300}

# The measuring stages: name|timeout hours (three times the estimate, at least 2)|file prefixes|script and part.
STAGES=(
  "fingerprint|2|m10_retest_roofline,m10_retest_pybench|m10_0.sh fingerprint"
  "bridge_2|3|m10_2_bridge_|m10_2.sh bridge"
  "retest_2|6|m10_2_retest_|m10_2.sh retest"
  "retest_12|3|m10_12_retest_|m10_12.sh retest"
  "retest_6|3|m10_6_retest_|m10_6.sh retest"
  "round_12|2|m10_12_round_|m10_12.sh round_timelines"
  "timeline_6|2|m10_6_bp_timeline_,m10_6_ours_timeline_|m10_6.sh bp_timelines"
  "cache_6|3|m10_6_bp_cache_|m10_6.sh bp_cache"
  "extra_7|2|m10_7_policy_extra|m10_7.sh extra"
  "stepkv_7|2|m10_7_stepkv_scaled_,m10_7_stepattn_scaled_|m10_7.sh stepkv"
  "timeline_2|2|m10_2_decode256_8b_|m10_2.sh timeline_8b"
)

# --rehearse: the gate and every measuring stage with REHEARSAL=1 (their reduced parameters, the
# example calibration, outputs under $DATA/rehearsal/m10); a failing stage is marked skipped at this
# commit. Exits non-zero only if the gate's rehearsal fails.
if [ "${1:-}" = --rehearse ]; then
  LOG=$LOGS/m10_retest_rehearsal_$(date +%Y%m%dT%H%M%S).log
  exec > >(tee -a "$LOG") 2>&1
  failed=()
  el "rehearsal m10_1"
  REHEARSAL=1 SELFSTOP="" bash "$HERE/m10_1.sh" > "$LOGS/m10_retest_rehearsal_m10_1.out" 2>&1; rc=$?
  tail -1 "$LOGS/m10_retest_rehearsal_m10_1.out"
  if [ $rc -ne 0 ]; then el "the gate's rehearsal failed (exit $rc)"; exit 1; fi
  for s in "${STAGES[@]}"; do
    IFS='|' read -r name _ _ cmd <<< "$s"
    el "rehearsal $name: $cmd"
    # shellcheck disable=SC2086
    REHEARSAL=1 SELFSTOP="" bash "$HERE"/$cmd > "$LOGS/m10_retest_rehearsal_$name.out" 2>&1; rc=$?
    tail -1 "$LOGS/m10_retest_rehearsal_$name.out"
    if [ $rc -ne 0 ]; then failed+=("$name"); skip_stage "$name" "rehearsal failed (exit $rc, $LOGS/m10_retest_rehearsal_$name.out)"; fi
  done
  el "rehearsal: ${#failed[@]} stage(s) failed${failed[*]:+: ${failed[*]}}"
  exit 0
fi

LOG=$LOGS/m10_retest_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

# final_copy: the files of every completed stage (copy_store again: idempotent, and it checks each
# copy), the logs, the markers and the quarantine.
final_copy() {
  local m bad=0 dest=$STORE/$MINISERVE_INSTANCE
  for m in "$STATE"/*.DONE; do [ -f "$m" ] || continue; copy_store "$m" || bad=1; done
  mkdir -p "$dest" && cp -r "$LOGS" "$STATE" "$QUARANTINE" "$dest/" || bad=1
  if [ $bad = 0 ]; then el "copied every completed stage's files to $dest, checksums match"; else el "copy check FAILED"; fi
  return $bad
}
DONE_S=() FAILED_S=() SKIPPED_S=()
end_chain() {   # end_chain STATUS MESSAGE
  el "retest chain: $2"
  el "stages done: ${DONE_S[*]:-none}; failed: ${FAILED_S[*]:-none}; skipped: ${SKIPPED_S[*]:-none}"
  if final_copy; then
    if [ -n "$DRY" ] || [ -n "$NO_SHUTDOWN" ] || [ -n "$ONLY" ]; then el "no shutdown (dry run, NO_SHUTDOWN or ONLY)"
    else el "shutdown in ${GRACE_S}s"; sleep "$GRACE_S"; /usr/bin/shutdown; fi
  else
    el "copy failed: NOT shutting down"
  fi
  exit "$1"
}
guard() {   # guard STAGE: STAGE starts on an idle GPU, or the chain ends
  stop_server && return 0
  el "GPU not idle before stage $1: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
  end_chain 1 "the GPU is not idle before $1 and no server of this chain holds it"
}
# calib_check: the calibration every group plans from is the one M10's groups were sized from.
calib_check() {
  local want got; want=$(manifest calib)
  if [ -n "$DRY" ]; then el "calibration $CALIB (dry run: the manifest's $want is not enforced)"; return 0; fi
  got=$(calib_sha)
  if [ "$got" = "$want" ]; then el "calibration $CALIB: $got, as in the manifest"; return 0; fi
  el "calibration $CALIB: $got, the manifest says $want"; return 1
}

el "m10 retest chain: instance $MINISERVE_INSTANCE, commit $(git -C "$REPO" rev-parse --short HEAD), boot $(boot_id), state $STATE${DRY:+ (dry run, DATA=$DATA)}"
if want check; then
  guard check
  stage check boot 1 - bash "$HERE/m10_0.sh" check || end_chain 1 "check failed"
  calib_check || end_chain 1 "not the calibration M10's groups were sized from"
fi
if want probe; then guard probe; stage probe boot 1 m10_retest_probe bash "$HERE/m10_0.sh" probe \
  || end_chain 1 "thermal slowdown under load at the start of the boot (or no load): nothing measured"; fi
if want anchors; then
  guard anchors
  stage anchors boot 3 - bash "$HERE/m10_0.sh" anchors || end_chain 1 "anchors failed: the code itself is wrong, nothing is measured"
fi
# Every stage below relies on this boot's anchors (passed now, or by a marker of this boot).
case $ONLY in
  check|probe|anchors) ;;
  *) if stage_valid anchors boot || [ -n "$DRY" ]; then export M10_ANCHORED=1
     else end_chain 1 "no anchors passed in this boot (run the anchors stage first)"; fi;;
esac
if want rehearsal; then guard rehearsal; stage rehearsal commit 3 - bash "$0" --rehearse || end_chain 1 "the gate's rehearsal failed"; fi

if want m10_1; then
  if stage_skipped m10_1; then end_chain 1 "the gate is marked skipped at this commit"; fi
  guard m10_1
  stage m10_1 boot 4 m10_1_ bash "$HERE/m10_1.sh"; rc=$?
  verdict=$(cat "$STATE/gate_verdict" 2>/dev/null || true)
  [ "$rc" = 0 ] || end_chain 1 "the gate did not pass (${verdict:-no verdict}): later numbers would measure regressed code"
  export MINISERVE_GATE=${verdict:-pass}
  el "gate: $MINISERVE_GATE"
fi

for s in "${STAGES[@]}"; do
  IFS='|' read -r name hours prefixes cmd <<< "$s"
  want "$name" || continue
  if stage_skipped "$name"; then SKIPPED_S+=("$name"); el "stage $name: skipped ($(sed -n 's/^reason=//p' "$STATE/$name.SKIPPED"))"; continue; fi
  guard "$name"
  # shellcheck disable=SC2086
  if stage "$name" once "$hours" "$prefixes" bash "$HERE"/$cmd; then DONE_S+=("$name"); else FAILED_S+=("$name"); fi
done

end_chain "${#FAILED_S[@]}" "end"
