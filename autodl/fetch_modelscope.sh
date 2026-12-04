#!/usr/bin/env bash
# A pinned Qwen model into the Hugging Face cache when Hugging Face itself is out of reach from
# the instance: the weight shards from ModelScope (Qwen publishes the same files there), the small
# files from hf-mirror at the exact pinned revision, then autodl/weights.sh --verify checks every
# file in weights.sha256 against Hugging Face's own LFS sha256. Neither mirror is trusted: a file
# that hashes differently is reported and the step fails.
#
#   bash autodl/fetch_modelscope.sh MODEL [MODEL ...]      (registered names: 0.6B 1.7B 8B)
# STAGE (optional): a directory that already holds some of the files (e.g. an earlier download on
# the file storage); they are moved in instead of downloaded again.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
STAGE=${STAGE:-}
SMALL="config.json generation_config.json merges.txt model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json"

one() {
  local spec repo rev dir f
  spec=$(cd "$REPO" && python -c "from miniserve.model.weights import spec_for; s = spec_for('$1'); print(s.repo_id, s.revision)") || return 1
  read -r repo rev <<< "$spec"
  dir=$HF_HOME/hub/models--${repo//\//--}/snapshots/$rev
  mkdir -p "$dir" "$HF_HOME/hub/models--${repo//\//--}/refs" && echo "$rev" > "$HF_HOME/hub/models--${repo//\//--}/refs/main"
  local shards; shards=$(awk -v r="$repo" '$2 == r && $4 ~ /safetensors$/ {print $4}' "$HERE/weights.sha256")
  [ -n "$shards" ] || { echo "  $repo has no shards in weights.sha256"; return 1; }
  for f in $shards $SMALL; do
    [ -n "$STAGE" ] && [ -s "$STAGE/$f" ] && [ ! -s "$dir/$f" ] && mv "$STAGE/$f" "$dir/$f"
  done
  for f in $shards; do
    local want; want=$(awk -v r="$repo" -v f="$f" '$2 == r && $4 == f {print $1}' "$HERE/weights.sha256")
    [ -s "$dir/$f" ] && [ "$(sha256sum "$dir/$f" | cut -d' ' -f1)" = "$want" ] && { echo "  $f: already complete"; continue; }
    ( cd "$dir" && for t in 1 2 3 4 5; do curl -sfL -C - --retry 5 -o "$f" "https://www.modelscope.cn/models/$repo/resolve/master/$f" && break; sleep 5; done ) &
  done
  for f in $SMALL; do
    [ -s "$dir/$f" ] || curl -sfL --retry 5 -C - -o "$dir/$f" "https://hf-mirror.com/$repo/resolve/$rev/$f" || echo "  $f: not fetched"
  done
  wait
  # The small files are not in the LFS manifest; a cut-off download of one (it happened to a
  # tokenizer.json) must at least fail to parse.
  python -c "import json, sys; [json.load(open(f)) for f in sys.argv[1:]]" "$dir"/*.json || { echo "  a JSON file in $dir does not parse"; return 1; }
  echo "  $repo at $rev: $(du -sh "$dir" | cut -f1)"
}
for m in "$@"; do step "fetch $m" one "$m"; done
step "verify $*" bash "$HERE/weights.sh" --verify "$@"
finish
