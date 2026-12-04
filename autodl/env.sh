# The run-time environment of the development image (Dockerfile, section 4), for a
# machine that runs the repository without docker: a rented instance is itself a
# container and cannot run another one. Two differences from the image: the GPU
# architecture (default 9.0, Hopper; override ARCH) and /cache, a symbolic link to
# the data disk, which does not go into a saved image.
#
#   source autodl/env.sh        (setup.sh also installs it as /etc/profile.d/miniserve.sh)
DATA=${DATA:-/root/autodl-tmp}
ARCH=${ARCH:-9.0}
# The locked torch is built for CUDA 12.8; a base image may carry another toolkit at
# /usr/local/cuda, so the 12.8 one installed next to it is named explicitly.
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -x /usr/local/cuda-12.8/bin/nvcc ]; then export CUDA_HOME=/usr/local/cuda-12.8; else export CUDA_HOME=/usr/local/cuda; fi
fi
export VIRTUAL_ENV=/opt/venv
case ":$PATH:" in *":/opt/venv/bin:"*) ;; *) export PATH=/opt/venv/bin:$CUDA_HOME/bin:$PATH;; esac
export PYTHONUNBUFFERED=1
export HOME=/tmp/home
export MINISERVE_CACHE=/cache
export FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
export TRITON_CACHE_DIR=/cache/triton
export TVM_FFI_CACHE_DIR=/cache/tvm-ffi
export HF_HOME=/cache/huggingface
export CFLAGS="-march=x86-64-v2"
export CXXFLAGS="-march=x86-64-v2"
export TORCH_CUDA_ARCH_LIST=$ARCH
export FLASHINFER_CUDA_ARCH_LIST=$ARCH
export MINISERVE_IN_CONTAINER=1
# The saved image's name, written once after saving it (the platform shows it in the console).
[ -z "${MINISERVE_IMAGE_ID:-}" ] && [ -f "$DATA/IMAGE_ID" ] && export MINISERVE_IMAGE_ID=$(cat "$DATA/IMAGE_ID")
mkdir -p "$HOME"
# On a new instance the data disk is empty and /cache (a link in the saved image) points nowhere.
[ -L /cache ] && [ ! -e /cache ] && mkdir -p "$(readlink /cache)"/{flashinfer,triton,tvm-ffi,huggingface} 2>/dev/null
