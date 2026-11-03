#!/usr/bin/env bash
# Every check must pass before anything is installed on top or measured.
#   bash autodl/preflight.sh [--no-gpu] [--gpu SUBSTRING]     (default GPU: H800)
# Checks: the compiler runs and compiles C++20 with the pinned baseline (no -march=native);
# nvcc is 12.8 and CUDA_HOME holds it; every JIT and model cache is outside $HOME; python 3.12
# from /opt/venv imports torch and flashinfer. With a GPU: its name, the driver's CUDA version
# (at least 12.8) and torch seeing the device.
set -uo pipefail
GPU_WANTED=H800 NO_GPU=0
while [ $# -gt 0 ]; do
  case $1 in --no-gpu) NO_GPU=1;; --gpu) GPU_WANTED=$2; shift;; *) echo "unknown argument $1" >&2; exit 2;; esac
  shift
done
fail() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
command -v "${CXX:-g++}" >/dev/null || fail "no C++ compiler (${CXX:-g++})"
case "${CFLAGS:-} ${CXXFLAGS:-} ${TORCH_CUDA_ARCH_LIST:-} ${FLASHINFER_CUDA_ARCH_LIST:-}" in *native*) fail "native in compiler flags";; esac
[[ " ${CXXFLAGS:-} " == *" -march=x86-64-v2 "* ]] || fail "CXXFLAGS='${CXXFLAGS:-}' lacks -march=x86-64-v2"
tmp=$(mktemp -d)
printf '#include <span>\n#include <concepts>\ntemplate <std::integral T> T twice(T x) { return 2 * x; }\nint main() { int a[1] = {3}; return twice(std::span<int>(a)[0]) == 6 ? 0 : 1; }\n' > "$tmp/t.cpp"
"${CXX:-g++}" -std=c++20 $CXXFLAGS "$tmp/t.cpp" -o "$tmp/t" && "$tmp/t" || fail "C++20 test program does not build or run"
echo "$("${CXX:-g++}" --version | head -1): -std=c++20 $CXXFLAGS ok"
rm -rf "$tmp"
[ -x "${CUDA_HOME:-/nonexistent}/bin/nvcc" ] || fail "no nvcc under CUDA_HOME=${CUDA_HOME:-unset}"
nv=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')
[ "$nv" = "12.8" ] || fail "nvcc $nv, expected 12.8 (the CUDA of the locked torch)"
echo "nvcc $nv at $CUDA_HOME"
home=$(realpath -m "$HOME")
for v in FLASHINFER_WORKSPACE_BASE TRITON_CACHE_DIR TVM_FFI_CACHE_DIR HF_HOME; do
  val=${!v:-}; [ -n "$val" ] || fail "$v is not set"
  mkdir -p "$val" && [ -w "$val" ] || fail "$v=$val is not writable"
  case "$(realpath -m "$val")/" in "$home"/*) fail "$v=$val is under \$HOME ($HOME)";; esac
done
echo "caches outside \$HOME=$HOME: $(realpath /cache 2>/dev/null || echo /cache)"
py=$(command -v python) || fail "no python on PATH"
[ "$py" = /opt/venv/bin/python ] || fail "python is $py, expected /opt/venv/bin/python"
python - <<'PY' || fail "python environment"
import sys, torch, flashinfer
assert sys.version_info[:2] == (3, 12), sys.version
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "flashinfer", flashinfer.__version__)
PY
if [ $NO_GPU = 0 ]; then
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'NR == 1') || fail "nvidia-smi failed"
  [[ "$name" == *"$GPU_WANTED"* ]] || fail "GPU is '$name', expected '$GPU_WANTED'"
  # The driver's own answer (cuDriverGetVersion); nvidia-smi's banner changes wording across drivers.
  drv=$(python -c "import ctypes; v = ctypes.c_int(); ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(v)); print(f'{v.value // 1000}.{v.value % 1000 // 10}')") \
    || fail "cannot ask the driver for its CUDA version (libcuda.so.1)"
  python -c "import sys; sys.exit(0 if tuple(map(int, '$drv'.split('.'))) >= (12, 8) else 1)" \
    || fail "the driver supports CUDA $drv, the locked torch needs 12.8"
  echo "driver supports CUDA $drv"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.max_limit,clocks.max.sm --format=csv
  python -c "import torch; assert torch.cuda.is_available(); print('torch sees', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))" \
    || fail "torch does not see the GPU"
fi
[ -n "${MINISERVE_IMAGE_ID:-}" ] || echo "note: MINISERVE_IMAGE_ID is not set (write the saved image's name to \$DATA/IMAGE_ID)"
echo "PREFLIGHT OK"
