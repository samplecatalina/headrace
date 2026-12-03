#!/usr/bin/env bash
# The reference environments of the engines and the load generator compared on a rented
# instance, read out of their images on a workstation that has docker.
#
# A rented instance is itself a container: it cannot run these images. So each one is
# rebuilt there as a virtual environment (autodl/venvs.sh), and what "the same environment"
# means is fixed here, from the image itself rather than from a guess at it:
#
#   <name>.packages   every importable distribution, name==version (PEP 503 names), sorted
#   <name>.sources    distributions installed from a local path or a VCS URL, not an index
#   <name>.env        the image's ENV entries that change how the engine runs
#   <name>.meta       image id and repo digest, python version, CUDA_VERSION, nvcc version
#
# Every engine is held to its own image in the same way, ours included (its lock file is
# the reference): the only layer the engines share and cannot each match is the instance
# itself (OS user space, driver, CPU, GPU), and that layer is the same for all of them.
#
#   bash autodl/ref/extract.sh                 all of them
#   bash autodl/ref/extract.sh sglang-v0.5.10  one
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

# name | image | python inside the image
IMAGES=(
  "sglang-v0.5.10|lmsysorg/sglang:v0.5.10|python3"
  "minisgl-9a91cfa|minisgl-9a91cfa:blueprint|python"
  "genai-bench-0.0.5|miniserve-bench:latest|python"
)
# ENV entries that matter to a run. PATH-like and NVIDIA runtime entries describe the
# image's layout or the container toolkit, not the engine, and are left out.
ENV_KEEP='^(CUDA_VERSION|NCCL_|TORCH_|SGLANG_|SGL_|FLASHINFER_|TRITON_|PYTORCH_|CUDA_MODULE_LOADING|OMP_NUM_THREADS|TOKENIZERS_PARALLELISM|HF_HUB_ENABLE_HF_TRANSFER|PYTHONUNBUFFERED|DEBIAN_FRONTEND)'

LIST_PY='
import importlib.metadata as m, json, re, sys
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
pk, src = set(), set()
for d in m.distributions():
    n = d.metadata["Name"]
    if not n:
        continue
    pk.add(f"{norm(n)}=={d.version}")
    du = d.read_text("direct_url.json")
    if du:
        u = json.loads(du)
        url = u.get("url", "")
        commit = u.get("vcs_info", {}).get("commit_id")
        editable = u.get("dir_info", {}).get("editable")
        src.add(norm(n) + "==" + d.version + " " + url + ("@" + commit if commit else "") + (" editable" if editable else ""))
open(sys.argv[1], "w").write("\n".join(sorted(pk)) + "\n")
open(sys.argv[2], "w").write("\n".join(sorted(src)) + ("\n" if src else ""))
print(sys.version.split()[0])
'

one() {
  local name=$1 image=$2 py=$3 tmp
  docker image inspect "$image" >/dev/null || { echo "$image: not present (docker pull / build it first)" >&2; return 1; }
  tmp=$(mktemp -d); chmod 777 "$tmp"
  local pyver
  pyver=$(docker run --rm --entrypoint "$py" -v "$tmp:/out" "$image" -c "$LIST_PY" /out/packages /out/sources)
  cp "$tmp/packages" "$HERE/$name.packages"; cp "$tmp/sources" "$HERE/$name.sources"; rm -rf "$tmp"
  docker image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E "$ENV_KEEP" | sort > "$HERE/$name.env" || true
  local nvcc
  nvcc=$(docker run --rm --entrypoint sh "$image" -c 'command -v nvcc >/dev/null && nvcc --version | tail -1 || echo none')
  {
    echo "image=$image"
    echo "image_id=$(docker image inspect "$image" --format '{{.Id}}')"
    echo "repo_digest=$(docker image inspect "$image" --format '{{join .RepoDigests " "}}')"
    echo "python=$pyver"
    echo "cuda_version=$(docker image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^CUDA_VERSION=//p')"
    echo "nvcc=$nvcc"
    echo "packages_sha256=$(sha256sum "$HERE/$name.packages" | cut -d' ' -f1)"
  } > "$HERE/$name.meta"
  echo "$name: $(wc -l < "$HERE/$name.packages") packages, $(wc -l < "$HERE/$name.sources") from sources, python $pyver"
}

for entry in "${IMAGES[@]}"; do
  IFS='|' read -r name image py <<< "$entry"
  if [ $# -eq 0 ] || [[ " $* " == *" $name "* ]]; then one "$name" "$image" "$py"; fi
done
