#!/usr/bin/env bash
# The environments of the engines and the load generator this engine is compared against, on a
# rented instance that cannot run their images (it is a container itself). Each is rebuilt as a
# virtual environment holding exactly its image's package list (autodl/ref/<name>.packages, read
# out of the image by autodl/ref/extract.sh), under its image's Python version, next to its
# image's CUDA toolkit; then checked against that list. This engine's own environment is built
# the same way from its lock file by setup.sh. So every engine stands at the same distance from
# its own image: only the instance (OS user space, driver, CPU, GPU) is shared and not matched.
#
#   bash autodl/venvs.sh [NAME ...]     build (default: all three), then check
#   bash autodl/venvs.sh --check        check only
#   bash autodl/venvs.sh --backup       check, then pack each environment into STORE
#   bash autodl/venvs.sh --restore      unpack them from STORE, then check
#
# Names: sglang-v0.5.10, minisgl-9a91cfa, genai-bench-0.0.5. They live on the data disk
# ($DATA/envs, reached as /opt/envs): together they are about 30 GB, more than the system disk
# that a saved image keeps. A new instance gets them back with --restore.
#
# Where packages come from: autodl/ref/<name>.requirements pins every file to the sha256 the
# official index publishes (PyPI, PyTorch's index for the +cuXXX builds, FlashInfer's for its JIT
# cache); the bytes are fetched from mirrors near the instance (PyPI straight from the instance
# runs at about 170 KB/s) and refused unless they hash to an official value. Installed with
# --no-deps, so the list is the whole environment and nothing is resolved on the instance. Distributions the image built from source are built here from the
# same commit (sglang at v0.5.10, mini-sglang at 9a91cfa, both editable as in their images).
# autodl/ref/<name>.exclude lists, with reasons, what is deliberately not installed.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/lib.sh"
REF=$HERE/ref
ENVS=${ENVS:-/opt/envs}
ROOT=${ENVS_ROOT:-$DATA/envs}
STORE=${STORE:-/root/autodl-fs/miniserve-envs}
GHPROXY=${GHPROXY:-https://gh-proxy.com/}   # a GitHub file proxy, for when GitHub itself is too slow
WHEELS=${WHEELS:-$DATA/wheels}   # large wheels fetched ahead (autodl/fetch_github.sh)
# uv's cache sits on the data disk next to the environments, and the environments are hardlinked
# from it rather than copied: a copy would need twice the room (sglang's environment alone is
# 20 GB on a 50 GB disk). Removing the cache afterwards leaves the environments whole.
UV_CACHE=${UV_CACHE:-$ROOT/.uv-cache}
PYPI_MIRROR=${PYPI_MIRROR:-http://mirrors.aliyun.com/pypi/simple/}       # the platform's own pip configuration
MIRROR_HOST=${MIRROR_HOST:-mirrors.aliyun.com}
MIRRORS=${MIRRORS:-"$PYPI_MIRROR https://repo.huaweicloud.com/repository/pypi/simple/ https://pypi.tuna.tsinghua.edu.cn/simple/ $PYPI_MIRROR https://repo.huaweicloud.com/repository/pypi/simple/"}
TORCH_MIRROR=${TORCH_MIRROR:-http://mirrors.aliyun.com/pytorch-wheels}
ALL=(sglang-v0.5.10 minisgl-9a91cfa genai-bench-0.0.5)
SGLANG_REPO=${SGLANG_REPO:-https://github.com/sgl-project/sglang.git}
SGLANG_COMMIT=1519acf37c23f2189adb93f57ca9cd2db1bebf18     # tag v0.5.10, the commit the image was built from
MINISGL_REPO=${MINISGL_REPO:-https://github.com/sgl-project/mini-sglang.git}
MINISGL_COMMIT=9a91cfafe754aa85daee49998176275667eb58f2
mode=build; names=()
for a in "$@"; do case $a in --check|--backup|--restore) mode=${a#--};; *) names+=("$a");; esac; done
[ ${#names[@]} -gt 0 ] || names=("${ALL[@]}")
mkdir -p "$DATA/logs"
exec > >(tee -a "$DATA/logs/venvs_${mode}_$(date +%Y%m%dT%H%M%S).log") 2>&1
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
turbo() { if [ -f /etc/network_turbo ]; then source /etc/network_turbo >/dev/null; fi; }
noturbo() { unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; }
ref_get() { sed -n "s/^$2=//p" "$REF/$1.meta"; }

# /opt/envs is a link (in the saved image) to the data disk (not in it).
link() {
  mkdir -p "$ROOT" || return 1
  if [ -L "$ENVS" ]; then [ "$(readlink "$ENVS")" = "$ROOT" ] || $SUDO ln -sfn "$ROOT" "$ENVS"
  elif [ -e "$ENVS" ]; then echo "  $ENVS exists and is not a link"; return 1
  else $SUDO ln -s "$ROOT" "$ENVS"; fi
  echo "  $ENVS -> $(readlink "$ENVS")"
}

# The image's CUDA toolkit, the same minimal set of packages setup.sh installs for 12.8, from
# the NVIDIA repository setup.sh configured.
toolkit() {
  local v; v=$(ref_get "$1" nvcc | sed -n 's/.*cuda_\([0-9]*\)\.\([0-9]*\).*/\1-\2/p')
  [ -n "$v" ] || { echo "  $1: no nvcc in its image"; return 0; }
  local dot=${v/-/.}
  if [ -x "/usr/local/cuda-$dot/bin/nvcc" ]; then echo "  nvcc $dot present"; return 0; fi
  $SUDO apt-get update -qq || return 1
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends \
    cuda-nvcc-$v cuda-cudart-dev-$v cuda-cccl-$v cuda-nvrtc-dev-$v libcublas-dev-$v libcurand-dev-$v cuda-nvtx-$v cuda-profiler-api-$v \
    || { echo "  cuda $dot packages not available (run setup.sh first: it adds NVIDIA's repository)"; return 1; }
  "/usr/local/cuda-$dot/bin/nvcc" --version | tail -1
}

excluded() { grep -v '^#' "$REF/$1.exclude" 2>/dev/null | awk 'NF {print $1}'; }
# The requirements, hash-pinned to the official indexes' files (autodl/ref/hashes.py). Any mirror
# can serve them: a file whose sha256 is not an official one is refused. FlashInfer's JIT cache is
# not on PyPI or its mirrors and comes from FlashInfer's own index, through the platform's proxy.
split_req() {  # split_req NAME: $DATA/req_NAME.main and $DATA/req_NAME.flashinfer
  awk -v m="$DATA/req_$1.main" -v f="$DATA/req_$1.flashinfer" '
    /^#/ { next } /^[a-z0-9]/ { out = ($0 ~ /^flashinfer-jit-cache==/) ? f : m } { print > out }' "$REF/$1.requirements"
  touch "$DATA/req_$1.flashinfer"
}
cu_of() { grep -oE '^torch==[^+]*\+(cu[0-9]+)' "$REF/$1.packages" | sed 's/.*+//'; }
build_one() {
  local name=$1 py dir=$ROOT/$1 src=$ROOT/src
  local pyver; pyver=$(ref_get "$name" python)
  export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=$UV_CACHE UV_LINK_MODE=hardlink UV_COMPILE_BYTECODE=1
  # The image's exact patch release when uv can install it; otherwise the newest of that minor
  # version uv knows (a patch release newer than the pinned uv), said in the log and in env.python.
  turbo; uv python install "$pyver" || { echo "  python $pyver not available to uv $(uv --version | cut -d' ' -f2); using ${pyver%.*}"; pyver=${pyver%.*}; uv python install "$pyver"; }
  local rc=$?; noturbo; [ $rc = 0 ] || return 1
  py=$(uv python find "$pyver") || return 1
  mkdir -p "$ROOT" && "$py" -c "import sys; print(sys.version.split()[0])" > "$ROOT/$name.python"
  rm -rf "$dir" && uv venv -q "$dir" --python "$py" || return 1
  split_req "$name"
  local cu; cu=$(cu_of "$name")
  echo "  $name: python $(cat "$ROOT/$name.python"), $(grep -c '^[a-z0-9]' "$DATA/req_$name.main") packages from $PYPI_MIRROR"
  # Mirrors stall on single files under many parallel connections (uv opens 50): at most
  # UV_CONCURRENT_DOWNLOADS at once, and each attempt on the next mirror in MIRRORS (uv keeps what
  # it already has in its cache). The hashes decide what is accepted, whichever mirror served it.
  local try=0 m host
  for m in $MIRRORS; do
    try=$((try + 1)); host=$(echo "$m" | sed -E 's#^[a-z]+://([^/]+).*#\1#')
    echo "  attempt $try: $m"
    UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-8} uv pip install -q --python "$dir/bin/python" \
       --no-deps --require-hashes --index-strategy unsafe-best-match --index-url "$m" --allow-insecure-host "$host" \
       --allow-insecure-host "$MIRROR_HOST" ${cu:+--find-links "$TORCH_MIRROR/$cu/"} -r "$DATA/req_$name.main" && break
    [ $try -ge $(echo $MIRRORS | wc -w) ] && return 1
  done
  if [ -s "$DATA/req_$name.flashinfer" ]; then
    # 7 GB from a GitHub release: through the platform's proxy about 70 KB/s, so fetch it first
    # with autodl/fetch_github.sh into $WHEELS; the hashes are the same check either way.
    if ls "$WHEELS"/flashinfer_jit_cache-*.whl >/dev/null 2>&1; then
      echo "  $name: FlashInfer's JIT cache from $WHEELS"
      uv pip install -q --python "$dir/bin/python" --no-deps --require-hashes --no-index \
          --find-links "$WHEELS" -r "$DATA/req_$name.flashinfer" || return 1
    else
      echo "  $name: FlashInfer's JIT cache from flashinfer.ai/whl/${cu:-cu128} (slow; see autodl/fetch_github.sh)"
      turbo; UV_HTTP_TIMEOUT=600 uv pip install -q --python "$dir/bin/python" --no-deps --require-hashes --no-index \
          --find-links "https://flashinfer.ai/whl/${cu:-cu128}/flashinfer-jit-cache/" -r "$DATA/req_$name.flashinfer"
      local rc=$?; noturbo; [ $rc = 0 ] || return 1
    fi
  fi
  mkdir -p "$src"
  case $name in
    sglang-v0.5.10) checkout "$SGLANG_REPO" "$SGLANG_COMMIT" "$src/sglang" v0.5.10 && \
                    uv pip install -q --python "$dir/bin/python" --no-deps -e "$src/sglang/python" || return 1;;
    minisgl-9a91cfa) checkout "$MINISGL_REPO" "$MINISGL_COMMIT" "$src/mini-sglang" && \
                     uv pip install -q --python "$dir/bin/python" --no-deps -e "$src/mini-sglang" || return 1;;
  esac
  du -sh "$dir"
}
checkout() {  # checkout URL COMMIT DIR [TAG]
  # TAG, when the build computes its version from it (setuptools-scm): fetched as well, so the
  # version is the one the image recorded rather than 0.0.0.devN.
  # Only the one commit (a full clone of sglang broke off through the platform's proxy), straight
  # from GitHub first and then through GHPROXY. The commit id is the content's hash, so the
  # checkout is the pinned source whichever way it came.
  mkdir -p "$3" && git -C "$3" init -q || return 1
  local base
  for base in "" "$GHPROXY"; do
    [ -z "$base" ] && turbo
    git -C "$3" fetch -q --depth 1 "$base$1" "$2" ${4:+"refs/tags/$4:refs/tags/$4"}; local rc=$?
    noturbo
    [ $rc = 0 ] && git -C "$3" checkout -q --force FETCH_HEAD && [ "$(git -C "$3" rev-parse HEAD)" = "$2" ] \
      && { echo "  $(basename "$3") at $(git -C "$3" rev-parse --short HEAD)${base:+ (through $base)}"; return 0; }
    echo "  fetching $2 from $base$1 failed"
  done
  return 1
}

LIST_PY='
import importlib.metadata as m, re
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
print("\n".join(sorted({norm(d.metadata["Name"]) + "==" + d.version for d in m.distributions() if d.metadata["Name"]})))
'
check_one() {
  local name=$1 d
  [ -x "$ENVS/$name/bin/python" ] || { echo "  no $ENVS/$name"; return 1; }
  d=$(diff <(grep -v '^#' "$REF/$name.packages" | grep -vE "^($(excluded "$name" | paste -sd'|'))==") \
           <("$ENVS/$name/bin/python" -c "$LIST_PY")) \
    || { echo "  $name differs from its image (< image, > here):"; echo "$d" | sed 's/^/    /'; return 1; }
  "$ENVS/$name/bin/python" -c "$LIST_PY" | sha256sum | cut -d' ' -f1 > "$ROOT/$name.installed.sha256"
  echo "  $name: identical to its image ($(grep -vc '^#' "$REF/$name.packages") listed, $(excluded "$name" | wc -l) excluded);" \
       "installed list sha256 $(cut -c1-16 "$ROOT/$name.installed.sha256")"
}

off_system_disk() { local p=$1; while [ ! -e "$p" ]; do p=$(dirname "$p"); done; [ "$(df --output=target "$p" | tail -1)" != / ]; }
backup() {
  off_system_disk "$STORE" || { echo "  $STORE is on the system disk (is the file storage mounted?)"; return 1; }
  mkdir -p "$STORE" && (cd "$ROOT" && tar cf "$STORE/envs.tar" "${names[@]}" src *.installed.sha256 2>/dev/null) \
    && sha256sum "$STORE/envs.tar" > "$STORE/envs.tar.sha256" && du -sh "$STORE/envs.tar"
}
restore() { (cd "$STORE" && sha256sum -c --quiet envs.tar.sha256) && mkdir -p "$ROOT" && tar xf "$STORE/envs.tar" -C "$ROOT"; }

el "venvs: $mode ${names[*]}; $ENVS -> $ROOT"
case $mode in
  build)
    must "link $ENVS" link
    for n in "${names[@]}"; do
      step "$n: CUDA toolkit" toolkit "$n"
      step "$n: build" build_one "$n" && step "$n: check" check_one "$n"
    done
    # uv's cache goes only once everything asked for is built: a failed environment rebuilds
    # from it instead of downloading again.
    if [ ${#FAILED[@]} -eq 0 ]; then rm -rf "$UV_CACHE"; else echo "  keeping $UV_CACHE for the next attempt"; fi
    df -h / "$DATA" | sed 's/^/  /';;
  check) for n in "${names[@]}"; do step "$n: check" check_one "$n"; done;;
  backup) for n in "${names[@]}"; do must "$n: check" check_one "$n"; done; must "pack into $STORE" backup;;
  restore) must "link $ENVS" link; must "unpack from $STORE" restore; for n in "${names[@]}"; do step "$n: check" check_one "$n"; done;;
esac
finish
