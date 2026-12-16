#!/usr/bin/env bash
# Model weights on the data disk, checked file by file against weights.sha256.
#   bash autodl/weights.sh [MODEL ...]     download (default: DR-Tulu-8B 0.6B), the MT-Bench
#                                          prompts, then verify
#   bash autodl/weights.sh --verify        verify only
#   bash autodl/weights.sh --backup        verify, then copy the snapshots to the file storage
#   bash autodl/weights.sh --restore       copy them back from the file storage, then verify
# MODEL is a registered name or a repository id listed in weights.sha256 (OWNER/NAME).
#   bash autodl/weights.sh --link MODEL    point the cache at the file storage's copy instead of copying
#                                          it (when the data disk has no room: a model is read once per
#                                          process, at load time), then verify
# HF_ENDPOINT may name a mirror; the hashes, not the host, decide what is accepted.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
STORE=${STORE:-/root/autodl-fs/miniserve-weights}
# WEIGHTS_MANIFEST, not MANIFEST: the M10 chains export MANIFEST for their own manifest, which a
# caller of this script would otherwise pass on as the list of weight files.
WEIGHTS_MANIFEST=${WEIGHTS_MANIFEST:-$HERE/weights.sha256}
HUB=$HF_HOME/hub
mode=download; models=()
for a in "$@"; do case $a in --verify|--backup|--restore|--link) mode=${a#--};; *) models+=("$a");; esac; done
[ ${#models[@]} -gt 0 ] || models=(DR-Tulu-8B 0.6B)

snapdir() { echo "$HUB/models--${1//\//--}/snapshots/$2"; }
# The repositories of the names asked for (the manifest is keyed by repository): a registered
# name (0.6B, 8B, ...) through the model registry, or a repository id given as is (OWNER/NAME,
# for files the registry does not know, such as the EAGLE-3 heads).
repos() { ( cd "$REPO" && for m in "${models[@]}"; do
  case $m in */*) echo "$m";; *) python -c "from miniserve.model.weights import spec_for; print(spec_for('$m').repo_id)" || exit 1;; esac
done ); }

verify() {
  local bad=0 n=0 sum repo rev file f got wanted
  wanted=" $(repos | tr '\n' ' ') " || return 1
  while read -r sum repo rev file; do
    [ -z "$sum" ] || [ "${sum:0:1}" = "#" ] && continue
    case "$wanted" in *" $repo "*) ;; *) continue;; esac
    f=$(snapdir "$repo" "$rev")/$file
    if [ ! -e "$f" ]; then echo "  missing $repo $file"; bad=$((bad + 1)); continue; fi
    got=$(sha256sum "$(readlink -f "$f")" | cut -d' ' -f1)
    if [ "$got" = "$sum" ]; then n=$((n + 1)); else echo "  MISMATCH $repo $file: $got"; bad=$((bad + 1)); fi
  done < "$WEIGHTS_MANIFEST"
  echo "  $n file(s) match, $bad bad"
  [ $bad = 0 ] && [ $n -gt 0 ]
}

# Plain HTTP rather than the Xet protocol by default: in the no-GPU mode (2 GB) the Xet
# client downloading several 4 GB shards at once was killed for memory, while plain
# streaming keeps the process near the size of the interpreter. HF_HUB_DISABLE_XET=0 undoes it.
download() {
  [ -f /etc/network_turbo ] && source /etc/network_turbo >/dev/null
  ( cd "$REPO" && export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} && python -m miniserve.tools.fetch_weights "${models[@]}" && python -m bench.mtbench )
  local rc=$?; unset http_proxy https_proxy; return $rc
}

# The file storage is a mount that exists only once it has been enabled for the region;
# without it, mkdir would put the copy on the system disk and so into the saved image.
off_system_disk() { local p=$1; while [ ! -e "$p" ]; do p=$(dirname "$p"); done; [ "$(df --output=target "$p" | tail -1)" != / ]; }
backup() {
  off_system_disk "$STORE" || { echo "  $STORE is on the system disk (is the file storage mounted?); not copying"; return 1; }
  mkdir -p "$STORE" && for r in $(repos); do rsync -a "$HUB/models--${r//\//--}" "$STORE/" || return 1; done; du -sh "$STORE"; }
restore() { mkdir -p "$HUB" && for r in $(repos); do rsync -a "$STORE/models--${r//\//--}" "$HUB/" || return 1; done; }
link() {
  mkdir -p "$HUB" && for r in $(repos); do
    local d=models--${r//\//--}
    [ -d "$STORE/$d" ] || { echo "  no $STORE/$d"; return 1; }
    [ -e "$HUB/$d" ] && [ ! -L "$HUB/$d" ] && { echo "  $HUB/$d is a copy already; not replacing it"; return 1; }
    ln -sfn "$STORE/$d" "$HUB/$d" && echo "  $HUB/$d -> $STORE/$d"
  done
}

case $mode in
  download) must "download ${models[*]}" download; must "verify" verify;;
  verify) must "verify" verify;;
  backup) must "verify" verify; must "copy to $STORE" backup;;
  restore) must "copy from $STORE" restore; must "verify" verify;;
  link) must "link to $STORE" link; must "verify" verify;;
esac
finish
