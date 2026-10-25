#!/usr/bin/env bash
# Run on the workstation, not on the instance. The instance's data disk is not guaranteed to
# survive, so results come back after every session.
#
#   bash autodl/sync.sh traces "-p PORT root@HOST" FILE.trace.jsonl ...   upload traces (and their meta)
#   bash autodl/sync.sh fetch  "-p PORT root@HOST" PRIVATE_DIR            download results/h800 into the
#                                                                         repository; logs and request logs
#                                                                         (prompts include retrieved web
#                                                                         text) into PRIVATE_DIR
# REMOTE_DATA (default /root/autodl-tmp) and DEVICE (default h800) can be overridden.
set -euo pipefail
cmd=${1:?traces|fetch} ssh_args=${2:?'"-p PORT root@HOST"'}; shift 2
DATA=${REMOTE_DATA:-/root/autodl-tmp} DEVICE=${DEVICE:-h800}
port=$(sed -n 's/.*-p *\([0-9]*\).*/\1/p' <<< "$ssh_args"); host=${ssh_args##* }
RSYNC=(rsync -az --info=stats1 -e "ssh -p ${port:-22} -o ServerAliveInterval=30")
case $cmd in
  traces)
    [ $# -gt 0 ] || { echo "no trace files" >&2; exit 2; }
    ssh -p "${port:-22}" "$host" mkdir -p "$DATA/traces"
    for f in "$@"; do
      "${RSYNC[@]}" "$f" "$host:$DATA/traces/"
      m=${f%.jsonl}.meta.json; [ -f "$m" ] && "${RSYNC[@]}" "$m" "$host:$DATA/traces/"
      echo "$(sha256sum "$f" | cut -c1-16) $f -> $DATA/traces/"
    done;;
  fetch)
    priv=${1:?PRIVATE_DIR}
    mkdir -p "results/$DEVICE" "$priv/logs" "$priv/requests"
    "${RSYNC[@]}" "$host:$DATA/headrace/results/$DEVICE/" "results/$DEVICE/"
    "${RSYNC[@]}" "$host:$DATA/logs/" "$priv/logs/"
    "${RSYNC[@]}" "$host:$DATA/m8/" "$priv/requests/" || true
    echo "results/$DEVICE: $(ls "results/$DEVICE" | wc -l) files; $priv: logs and request logs";;
  *) echo "usage: sync.sh traces|fetch ..." >&2; exit 2;;
esac
