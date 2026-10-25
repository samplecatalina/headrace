# Shared by the autodl/ scripts: timestamped steps, a failure list, a summary.
#   step NAME CMD...   runs CMD, logs "[t+Ns] NAME", records NAME in FAILED if CMD fails
#   must NAME CMD...   the same, but exits at once on failure (a step later ones depend on)
#   finish             prints the failed steps and exits with their number
T0=${T0:-$(date +%s)}
FAILED=()
el() { echo "[$(date -Is) t+$(( $(date +%s) - T0 ))s] $*"; }
step() {
  local name=$1; shift
  el "$name"
  if "$@"; then el "  $name: ok"; else el "  $name: FAILED"; FAILED+=("$name"); fi
}
must() {
  local name=$1; shift
  el "$name"
  if "$@"; then el "  $name: ok"; else el "  $name: FAILED, stopping"; FAILED+=("$name"); finish; fi
}
finish() {
  if [ ${#FAILED[@]} -eq 0 ]; then el "done: every step passed"; else el "done: ${#FAILED[@]} step(s) failed: ${FAILED[*]}"; fi
  exit ${#FAILED[@]}
}
