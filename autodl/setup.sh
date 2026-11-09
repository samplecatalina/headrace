#!/usr/bin/env bash
# One-time installation on a rented instance, in its no-GPU mode (cheap, slow: 0.5 core,
# 2 GB). Everything that goes into the saved image lands on the system disk (/opt, /usr,
# /etc); the repository clone, caches and weights land on the data disk ($DATA), which a
# saved image does not keep.
#
#   COMMIT=<sha> bash setup.sh        (from a copy of this directory, or from a clone)
#
# When the instance cannot clone REPO_URL (no credentials for a private remote), clone a
# bundle copied over ssh instead (git bundle create headrace.bundle --all; git clone
# headrace.bundle $REPO): an existing clone is fetched from its own origin, here the bundle.
#
# Steps: disk report; build tools from apt; nvcc 12.8 (only if the image has another
# version); Nsight Systems (only if there is no nsys); uv 0.9.28 from its GitHub release,
# checksum verified; Python 3.12 managed by uv; the repository at COMMIT; the locked
# environment in /opt/venv; the run-time environment in /etc/profile.d; the C++ core; the
# checks that need no GPU; cleanup.
#
# Python packages come from the URLs in uv.lock. If that fails (those hosts can be slow
# or unreachable from the instance), the same lock is exported with its hashes and
# installed from PYPI_MIRROR with --require-hashes: a mirror cannot change the bytes.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-/root/autodl-tmp}
REPO=${REPO:-$DATA/headrace}
REPO_URL=${REPO_URL:-https://github.com/samplecatalina/headrace.git}
COMMIT=${COMMIT:-}
UV_VERSION=0.9.28
PYPI_MIRROR=${PYPI_MIRROR:-https://mirrors.aliyun.com/pypi/simple/}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
CUDA_PKGS=${CUDA_PKGS:-"cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-cccl-12-8 cuda-nvrtc-dev-12-8 libcublas-dev-12-8 libcurand-dev-12-8 cuda-nvtx-12-8 cuda-profiler-api-12-8"}
NSYS_PKGS=${NSYS_PKGS:-nsight-systems-2026.1.3}   # the workstation's version: its reports open there as they are
TESTS=${TESTS:-subset}   # subset | full | none: the CPU tests run at the end
mkdir -p "$DATA/logs"
LOG=$DATA/logs/setup_$(date +%Y%m%dT%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
source "$HERE/lib.sh"
el "setup: commit ${COMMIT:-<branch head>}, data disk $DATA, log $LOG"

# The platform's proxy for GitHub and Hugging Face; it can slow other hosts down, so it
# is on only around the steps that need it.
turbo() { if [ -f /etc/network_turbo ]; then source /etc/network_turbo >/dev/null; fi; }
noturbo() { unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; }
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo

# What lands on the system disk (the saved image) is listed by directory: df alone does not say.
disk() {
  df -h / "$DATA" | sed 's/^/  /'
  du -sh /opt/venv /opt/uv-python /usr/local/cuda-12.8 /opt/nvidia 2>/dev/null | sed 's/^/  /' || true
}

apt_tools() {
  local need=()
  for c in gcc g++ make cmake git curl rsync; do command -v $c >/dev/null || need+=($c); done
  [ -f /etc/ssl/certs/ca-certificates.crt ] || need+=(ca-certificates)
  [ ${#need[@]} -eq 0 ] && { echo "  build tools present"; return 0; }
  local pkgs=(); for c in "${need[@]}"; do case $c in gcc|g++|make) pkgs+=(build-essential);; *) pkgs+=($c);; esac; done
  $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends $(printf '%s\n' "${pkgs[@]}" | sort -u)
}

# NVIDIA's apt repository for this Ubuntu release, once (the .cn host serves the same files).
# Skipped only when apt already offers the package about to be installed: a CUDA base image
# can have its CUDA packages, cuda-keyring among them, installed while its apt sources and
# lists have been replaced by the platform's mirror. So an installed package says nothing
# about whether the repository is there, and the source line is written here rather than
# left to cuda-keyring: reinstalling the same version does not restore a deleted file.
cuda_repo() {
  apt-cache policy "$1" 2>/dev/null | grep "Candidate: [0-9]" >/dev/null && return 0
  . /etc/os-release
  local rel=ubuntu${VERSION_ID//./} base
  for base in https://developer.download.nvidia.com https://developer.download.nvidia.cn; do
    curl -fsSL -o /tmp/cuda-keyring.deb "$base/compute/cuda/repos/$rel/x86_64/cuda-keyring_1.1-1_all.deb" || continue
    $SUDO dpkg -i /tmp/cuda-keyring.deb || return 1
    echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] $base/compute/cuda/repos/$rel/x86_64/ /" \
      | $SUDO tee /etc/apt/sources.list.d/cuda-$rel-x86_64.list >/dev/null
    $SUDO apt-get update -qq || continue
    apt-cache policy "$1" 2>/dev/null | grep "Candidate: [0-9]" >/dev/null && return 0
    echo "  $1 is not in $base"
  done
  return 1
}

nvcc_128() {
  for d in /usr/local/cuda-12.8 /usr/local/cuda; do
    if [ -x $d/bin/nvcc ] && $d/bin/nvcc --version | grep "release 12.8," >/dev/null; then echo "  nvcc 12.8 at $d"; return 0; fi
  done
  cuda_repo cuda-nvcc-12-8 || return 1
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends $CUDA_PKGS || return 1
  /usr/local/cuda-12.8/bin/nvcc --version | tail -2
}

# Nsight Systems for the timelines (under /opt/nvidia). Not fatal: the measurements do not
# need it, and whether it can trace on this host is checked in G1. Not the one CUDA 12.8
# pairs with (2024.6.2): under WSL2 that version records no kernels, so the workstation
# could not check the probe with it.
nsys_install() {
  if command -v nsys >/dev/null; then nsys --version; return 0; fi
  cuda_repo "${NSYS_PKGS%% *}" || return 1
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends $NSYS_PKGS || return 1
  nsys --version
}

install_uv() {
  if command -v uv >/dev/null && [ "$(uv --version | cut -d' ' -f2)" = $UV_VERSION ]; then echo "  uv $UV_VERSION present"; return 0; fi
  local url=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz d
  d=$(mktemp -d)
  turbo
  curl -fsSL -o "$d/uv.tgz" "$url" && curl -fsSL -o "$d/uv.tgz.sha256" "$url.sha256"
  local rc=$?; noturbo; [ $rc = 0 ] || return 1
  [ "$(sha256sum "$d/uv.tgz" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$d/uv.tgz.sha256")" ] || { echo "  uv checksum mismatch"; return 1; }
  tar -xzf "$d/uv.tgz" -C "$d" && $SUDO install -m 755 "$d"/uv-x86_64-unknown-linux-gnu/uv "$d"/uv-x86_64-unknown-linux-gnu/uvx /usr/local/bin/
  uv --version
}

export UV_PYTHON_INSTALL_DIR=/opt/uv-python   # system disk: the venv's interpreter must survive in the image
install_python() {
  turbo; uv python install 3.12; local rc=$?; noturbo; [ $rc = 0 ] || return 1
  uv python find 3.12
}

clone() {
  turbo
  if [ -d "$REPO/.git" ]; then git -C "$REPO" fetch -q origin; else git clone -q "$REPO_URL" "$REPO"; fi
  local rc=$?; noturbo; [ $rc = 0 ] || return 1
  if [ -n "$COMMIT" ]; then git -C "$REPO" checkout -q "$COMMIT"; else git -C "$REPO" checkout -q origin/HEAD 2>/dev/null || true; fi
  echo "  $(git -C "$REPO" rev-parse HEAD)"
}

venv() {
  export UV_PROJECT_ENVIRONMENT=/opt/venv UV_CACHE_DIR=$DATA/uv-cache UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
  local py; py=$(uv python find 3.12) || return 1
  ( cd "$REPO" && uv sync --frozen --no-install-project --group dev --python "$py" ) && return 0
  echo "  uv sync from the lock's URLs failed; installing the same hashes from $PYPI_MIRROR"
  ( cd "$REPO" && uv export --frozen --no-emit-project --group dev --format requirements-txt -o "$DATA/requirements.lock.txt" ) || return 1
  [ -x /opt/venv/bin/python ] || uv venv /opt/venv --python "$py" || return 1
  uv pip install --python /opt/venv/bin/python --require-hashes -r "$DATA/requirements.lock.txt" \
     --index-url "$PYPI_MIRROR" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match
}

profile() {
  local f=/etc/profile.d/miniserve.sh
  { echo "# Installed by autodl/setup.sh from autodl/env.sh"; echo "DATA=$DATA"; cat "$HERE/env.sh"; } | $SUDO tee $f >/dev/null
  $SUDO mkdir -p "$DATA"/cache/{flashinfer,triton,tvm-ffi,huggingface} && $SUDO chmod -R 1777 "$DATA/cache"
  [ -L /cache ] || [ ! -e /cache ] || { echo "  /cache exists and is not a link"; return 1; }
  $SUDO ln -sfn "$DATA/cache" /cache
  echo "  $f; /cache -> $(readlink /cache)"
}

minicore() { ( source "$HERE/env.sh" && cd "$REPO" && make minicore >/dev/null && python -c "import miniserve.cache._minicore as m; print('  minicore', m.__file__)" ); }

cpu_checks() {
  ( source "$HERE/env.sh" && cd "$REPO" && bash autodl/preflight.sh --no-gpu ) || return 1
  case $TESTS in
    none) return 0;;
    full) ( source "$HERE/env.sh" && cd "$REPO" && python -m pytest -q -m "not slow" -p no:cacheprovider );;
    *) ( source "$HERE/env.sh" && cd "$REPO" && python -m pytest -q -m "not slow" -p no:cacheprovider \
           tests/test_radix.py tests/test_trace.py tests/test_trace_replay.py tests/test_block_allocator.py );;
  esac
}

cleanup() {
  $SUDO apt-get clean; $SUDO rm -rf /var/lib/apt/lists/* "$DATA/uv-cache" /tmp/cuda-keyring.deb
  disk
}

step "disk before" disk
must "build tools (apt)" apt_tools
must "nvcc 12.8" nvcc_128
step "nsight systems" nsys_install
must "uv $UV_VERSION" install_uv
must "python 3.12" install_python
must "repository" clone
must "python environment (/opt/venv)" venv
must "run-time environment" profile
step "C++ core" minicore
step "checks without a GPU" cpu_checks
step "cleanup and disk after" cleanup
el "next: weights (bash autodl/weights.sh), then shut down and save the image"
finish
