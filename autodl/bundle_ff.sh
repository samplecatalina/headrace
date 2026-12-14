#!/usr/bin/env bash
# Move an instance's repository (whose origin is a bundle file: it has no credentials for the
# hosting service) forward to a tag of an incremental bundle made on a workstation:
#
#   git bundle create NAME.bundle ^<the instance's HEAD> main TAG     (workstation)
#   bash autodl/bundle_ff.sh NAME.bundle TAG                           (instance, in the repository)
#
# Results measured on the instance and committed on the workstation afterwards are untracked here
# and stop the checkout. Each untracked file that the incoming commits add is moved to
# $DATA/pre_ff_untracked/<time>/ when its content is exactly the incoming version (git hash-object
# equal to the blob at TAG); if any differs, nothing is moved and nothing changes. Then HEAD is
# detached at TAG and the work tree must be clean. HEAD must be an ancestor of TAG.
set -euo pipefail
BUNDLE=${1:?bundle file} TAG=${2:?tag}
DATA=${DATA:-/root/autodl-tmp}
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files are modified here: nothing done"; exit 1; }
git bundle verify -q "$BUNDLE"
git fetch -q "$BUNDLE" "refs/heads/main:refs/remotes/origin/main" "refs/tags/$TAG:refs/tags/$TAG"
target=$(git rev-parse "$TAG^{commit}")
git merge-base --is-ancestor HEAD "$target" || { echo "HEAD $(git rev-parse --short HEAD) is not an ancestor of $TAG"; exit 1; }

# The files the incoming commits add that exist here untracked, and whether each is the incoming version.
same=() differ=()
while IFS= read -r -d '' f; do
  [ -e "$f" ] || continue
  if [ "$(git hash-object -- "$f")" = "$(git rev-parse "$target:$f")" ]; then same+=("$f"); else differ+=("$f"); fi
done < <(git diff -z --name-only --diff-filter=A HEAD "$target")
if [ ${#differ[@]} -gt 0 ]; then
  echo "${#differ[@]} untracked file(s) differ from $TAG's version (nothing moved, nothing changed):"
  printf '  %s\n' "${differ[@]:0:20}"
  exit 1
fi
if [ ${#same[@]} -gt 0 ]; then
  dest=$DATA/pre_ff_untracked/$(date +%Y%m%dT%H%M%S)
  for f in "${same[@]}"; do mkdir -p "$dest/$(dirname "$f")"; mv -- "$f" "$dest/$f"; done
  echo "moved ${#same[@]} untracked file(s) identical to $TAG's version to $dest"
fi
git checkout -q --detach "$target"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the work tree is not clean after the checkout"; exit 1; }
echo "HEAD $(git rev-parse --short HEAD) = $TAG, work tree clean"
