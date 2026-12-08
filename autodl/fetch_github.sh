#!/usr/bin/env bash
# A large GitHub release asset through a GitHub file proxy, in parallel byte ranges, accepted only
# if it hashes to the given sha256 (the official index's). From the instance, GitHub through the
# platform's proxy ran at about 70 KB/s; a public file proxy at about 2 MB/s per connection.
#
#   bash autodl/fetch_github.sh URL SHA256 OUT_DIR
# PROXY (https://gh-proxy.com/; set it empty to fetch URL directly, e.g. from a model mirror), PARTS (8).
set -uo pipefail
url=$1 want=$2 out=$3
PROXY=${PROXY-https://gh-proxy.com/} PARTS=${PARTS:-8}
name=$(basename "${url%%\?*}"); name=${name//%2B/+}
mkdir -p "$out" && cd "$out" || exit 1
if [ -s "$name" ] && [ "$(sha256sum "$name" | cut -d' ' -f1)" = "$want" ]; then echo "  $name: already here"; exit 0; fi
# The size from a one-byte ranged GET (Content-Range: bytes 0-0/SIZE); a HEAD through the proxy hung.
size=$(curl -sL --max-time 60 -r 0-0 -D - -o /dev/null "$PROXY$url" | tr -d '\r' | awk -F/ 'tolower($0) ~ /^content-range:/ {n = $2} END {print n + 0}')
[ "$size" -gt 0 ] || { echo "  no size for $url"; exit 1; }
chunk=$(( (size + PARTS - 1) / PARTS ))
for i in $(seq 0 $((PARTS - 1))); do
  from=$((i * chunk)); to=$(( from + chunk - 1 )); [ $to -ge $size ] && to=$((size - 1))
  ( for t in 1 2 3 4 5 6 7 8; do
      have=$(stat -c %s "$name.part$i" 2>/dev/null || echo 0)
      [ $have -ge $((to - from + 1)) ] && break
      curl -sfL --max-time 3600 -r $((from + have))-$to "$PROXY$url" >> "$name.part$i" || sleep 10
    done ) &
done
wait
cat $(for i in $(seq 0 $((PARTS - 1))); do echo "$name.part$i"; done) > "$name.tmp"
got=$(sha256sum "$name.tmp" | cut -d' ' -f1)
if [ "$got" = "$want" ]; then mv "$name.tmp" "$name" && rm -f "$name".part*; echo "  $name: $size bytes, sha256 ok"; exit 0; fi
echo "  $name: sha256 $got, expected $want; kept the parts"; rm -f "$name.tmp"; exit 1
