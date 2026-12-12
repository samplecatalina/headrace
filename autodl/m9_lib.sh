# Shared by the autodl/m9_*.sh job scripts: the same measurements as the cluster jobs, on a
# rented H800 instance, with every engine in its own reference environment.
#
# Environments (autodl/venvs.sh builds them, autodl/ref/ defines them):
#   ms ...          this engine: /opt/venv, from uv.lock (autodl/setup.sh)
#   in_env NAME ... sglang-v0.5.10 | minisgl-9a91cfa | genai-bench-0.0.5: /opt/envs/NAME, the
#                   package list of NAME's image, that image's nvcc and run-time ENV
# Each runs with its caches on the data disk, none under $HOME, and MINISERVE_ENV_REF naming the
# reference it was checked against (recorded in every sidecar).
#
# A group of measurements (every arm of one comparison) runs on one instance in one boot;
# MINISERVE_INSTANCE labels the instance in every sidecar ($DATA/INSTANCE_ID, else the hostname).
# ROUNDS (default 5) is the number of rounds per arm.
#
# Variables: REPO, DATA, RESULTS (results/h800), PROF (profiling/h800), LOGS, ENVS (/opt/envs),
# GPU (H800), ROUNDS, STORE and GRACE_S and SELFSTOP (as in g3.sh).
HERE=${HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
source "$HERE/env.sh"
source "$HERE/lib.sh"
REPO=${REPO:-$(cd "$HERE/.." && pwd)}
REF=$HERE/ref
ENVS=${ENVS:-/opt/envs}
GPU=${GPU:-H800}
ROUNDS=${ROUNDS:-5}
RESULTS=${RESULTS:-results/h800}
PROF=${PROF:-profiling/h800}
LOGS=${LOGS:-$DATA/logs}
STORE=${STORE:-/root/autodl-fs/m9_results} GRACE_S=${GRACE_S:-360} SELFSTOP=${SELFSTOP:-}
export MINISERVE_INSTANCE=${MINISERVE_INSTANCE:-$(cat "$DATA/INSTANCE_ID" 2>/dev/null || hostname)}
export NSYS_NVTX_PROFILER_REGISTER_ONLY=0
# Open files. A connection is a descriptor in the load generator and another in the server, and
# both inherit this shell's limit. The instances start a shell with a soft limit of 1,024; at
# concurrency 1,024 the client then fails most requests with "Too many open files" and the server
# cannot accept. Raised here, before anything starts (the hard limit on the instances is
# 1,048,576); m9_preflight refuses to measure below NOFILE.
NOFILE=${NOFILE:-65536}
ulimit -n "$NOFILE" 2>/dev/null || true
nofile_ok() {
  local n; n=$(ulimit -n)
  [ "$n" = unlimited ] || [ "$n" -ge "$NOFILE" ] || { echo "  open-file limit $n, need $NOFILE (hard limit $(ulimit -Hn))"; return 1; }
  echo "  open-file limit $n"
}
cd "$REPO"
mkdir -p "$LOGS" "$RESULTS" "$PROF"   # relative to the repository, or absolute (a rehearsal outside results/)

# ---------------------------------------------------------------- environments
ref_get() { sed -n "s/^$2=//p" "$REF/$1.meta"; }          # ref_get NAME KEY
cuda_home() {                                              # the toolkit of NAME's image
  local v; v=$(ref_get "$1" nvcc | sed -n 's/.*cuda_\([0-9]*\.[0-9]*\).*/\1/p')
  if [ -n "$v" ] && [ -x "/usr/local/cuda-$v/bin/nvcc" ]; then echo "/usr/local/cuda-$v"; else echo "$CUDA_HOME"; fi
}

# The package list of an interpreter, as autodl/ref/extract.sh reads it from an image.
LIST_PY='
import importlib.metadata as m, re
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
print("\n".join(sorted({norm(d.metadata["Name"]) + "==" + d.version for d in m.distributions() if d.metadata["Name"]})))
'
# env_check NAME: the venv's packages are exactly the image's. Any difference refuses the run:
# an engine compared in an environment that drifted from its own is not the engine it names.
env_check() {
  local name=$1 py=$ENVS/$1/bin/python d
  [ -x "$py" ] || { echo "  no environment $ENVS/$name (bash autodl/venvs.sh)"; return 1; }
  # Less the distributions autodl/ref/NAME.exclude lists, with reasons, as deliberately not installed.
  local ex; ex=$(grep -v '^#' "$REF/$name.exclude" 2>/dev/null | awk 'NF {print $1}' | paste -sd'|')
  d=$(diff <(grep -v '^#' "$REF/$name.packages" | grep -vE "^(${ex:-^$})==") <("$py" -c "$LIST_PY")) || {
    echo "  $name differs from its image's package list ($REF/$name.packages; < image, > here):"; echo "$d" | sed 's/^/    /'; return 1; }
  echo "  $name: $(wc -l < "$REF/$name.packages") packages, identical to the image's ($(echo "${ex}" | awk -F'|' 'NF {print NF}') excluded)"
}
# ms_check: this engine's environment is still the lock file's.
ms_check() {
  ( export UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never; uv sync --frozen --check --no-install-project --group dev -q ) \
    || { echo "  /opt/venv is not in sync with uv.lock"; return 1; }
  echo "  this engine: /opt/venv matches uv.lock ($(sha256sum uv.lock | cut -c1-16))"
}

in_env() {  # in_env NAME CMD...: CMD in NAME's environment
  local name=$1; shift
  local ch; ch=$(cuda_home "$name")
  local cache=$DATA/cache/envs/$name
  mkdir -p "$cache" "/tmp/home-$name"
  (
    # The image's run-time ENV, except where it points at a cache inside the image.
    while IFS= read -r kv; do
      case ${kv%%=*} in *_CACHE_DIR|*_WORKSPACE_BASE|HF_HOME|HOME) ;; *) export "$kv";; esac
    done < <(grep -v '^#' "$REF/$name.env" 2>/dev/null)
    export VIRTUAL_ENV=$ENVS/$name CUDA_HOME=$ch
    export PATH=$ENVS/$name/bin:$ch/bin:/usr/local/bin:/usr/bin:/bin
    export HOME=/tmp/home-$name XDG_CACHE_HOME=$cache
    export FLASHINFER_WORKSPACE_BASE=$cache/flashinfer TRITON_CACHE_DIR=$cache/triton TVM_FFI_CACHE_DIR=$cache/tvm-ffi
    export TORCHINDUCTOR_CACHE_DIR=$cache/inductor OUTLINES_CACHE_DIR=$cache/outlines
    export HF_HOME=$DATA/cache/huggingface HF_HUB_OFFLINE=1
    export TORCH_CUDA_ARCH_LIST=$ARCH FLASHINFER_CUDA_ARCH_LIST=$ARCH
    export MINISERVE_ENV_REF="$name packages:$(ref_get "$name" packages_sha256 | cut -c1-16) image:$(ref_get "$name" image_id | cut -c8-23)"
    exec "$@"
  )
}
ms() {  # ms CMD...: CMD in this engine's environment (env.sh is already sourced)
  ( export PYTHONPATH=$REPO MINISERVE_ENV_REF="miniserve uv.lock:$(sha256sum uv.lock | cut -c1-16)"; exec "$@" )
}
load() {  # load CMD...: the load generator, the same client for every engine
  in_env genai-bench-0.0.5 env PYTHONPATH="$REPO" MINISERVE_HOST="$MINISERVE_INSTANCE" \
    MINISERVE_BENCH_IMAGE="genai-bench-0.0.5 packages:$(ref_get genai-bench-0.0.5 packages_sha256 | cut -c1-16)" "$@"
}

# model_dir NAME: the pinned snapshot of a registered model (0.6B, 8B) in the shared cache;
# model_repo NAME: its repository id (the name sglang serves it under).
model_dir() { ms python -c "from miniserve.model.weights import spec_for; s = spec_for('$1'); import os; print(os.environ['HF_HOME'] + '/hub/models--' + s.repo_id.replace('/', '--') + '/snapshots/' + s.revision)"; }
model_repo() { ms python -c "from miniserve.model.weights import spec_for; print(spec_for('$1').repo_id)"; }

# ---------------------------------------------------------------- servers
# A port nobody listens on, and readiness that means "our process is alive and the server that
# answers says which engine it is" (on a shared host someone else's server once answered for ours).
free_port() { local p=$1; while (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; do p=$((p + 1)); done; echo "$p"; }
SERVER_PID=""
# gpu_idle: the GPU's memory is back (under 2,000 MiB in use) within GPU_IDLE_S; fails if it is not.
GPU_IDLE_S=${GPU_IDLE_S:-90}
gpu_idle() {
  local used i
  for i in $(seq 1 "$GPU_IDLE_S"); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR == 1')
    [ "${used:-99999}" -lt 2000 ] && return 0
    sleep 1
  done
  el "    WARNING: ${used} MiB still in use after ${GPU_IDLE_S}s"
  return 1
}
# The servers this library starts, and sglang's scheduler and detokenizer processes, by command
# line (an extended regular expression for pgrep -f).
SERVER_PATTERNS=${SERVER_PATTERNS:-'sglang\.launch_server|sglang::|miniserve\.server --host|bench\.ttft_stub --host'}
STOP_WAIT_S=${STOP_WAIT_S:-30}
descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
# server_pids: every server process and everything below it (a server's wrapper shell, an engine's
# worker processes), never this shell.
server_pids() {
  local p
  for p in $SERVER_PID $(pgrep -f -- "$SERVER_PATTERNS" 2>/dev/null); do
    [ "$p" != "$$" ] && [ "$p" != "$BASHPID" ] && kill -0 "$p" 2>/dev/null || continue
    echo "$p"; descendants "$p"
  done | sort -un
}
# running PID...: one of them is still a live process (a zombie is not).
running() { local p s; for p in "$@"; do s=$(ps -o stat= -p "$p" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ] && return 0; done; return 1; }
# stop_server: SIGTERM to every server process, STOP_WAIT_S for them to leave, then SIGKILL to what
# is left, and the GPU's memory back; fails if it is not. The list is taken once, before the first
# signal, so that a child outliving its parent is still on it. SIGKILL is not optional: sglang
# answers SIGTERM by waiting for its requests in flight to drain, and after a load whose clients
# are gone that wait never ends -- such a server once held 70 GB through every later measurement.
stop_server() {
  local pids i
  pids=$(server_pids | tr '\n' ' ')
  if [ -n "${pids// /}" ]; then
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null
    # shellcheck disable=SC2086
    for i in $(seq 1 "$STOP_WAIT_S"); do running $pids || break; sleep 1; done
    # shellcheck disable=SC2086
    if running $pids; then
      el "    a server is still running ${STOP_WAIT_S}s after SIGTERM: SIGKILL"
      kill -9 $pids 2>/dev/null; sleep 2
    fi
  fi
  [ -n "$SERVER_PID" ] && wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  gpu_idle
}
trap stop_server EXIT
wait_up() {  # wait_up PORT LOG ROUTE PATTERN
  local i
  for i in $(seq 1 900); do
    kill -0 "$SERVER_PID" 2>/dev/null || { el "    server exited"; tail -40 "$2"; return 1; }
    curl -sf "http://127.0.0.1:$1$3" 2>/dev/null | grep -q "$4" && { el "    up after ${i}s on port $1"; return 0; }
    sleep 1
  done
  el "    server never answered"; tail -40 "$2"; return 1
}

# start_miniserve LOG FLAGS... / start_sglang LOG FLAGS...: a server on a free port, the flags
# exactly as given (no defaults here, so a script states every setting it measures). Sets PORT.
start_miniserve() {
  local log=$1; shift
  stop_server || { el "    the GPU is not idle: no server started"; return 1; }
  PORT=$(free_port 18000)
  ms python -m miniserve.server --host 127.0.0.1 --port "$PORT" "$@" > "$log" 2>&1 &
  SERVER_PID=$!; wait_up "$PORT" "$log" /server_info '"server": *"miniserve"'
}
start_sglang() {
  local log=$1; shift
  stop_server || { el "    the GPU is not idle: no server started"; return 1; }
  PORT=$(free_port 19000)
  in_env sglang-v0.5.10 python -m sglang.launch_server --host 127.0.0.1 --port "$PORT" "$@" > "$log" 2>&1 &
  SERVER_PID=$!; wait_up "$PORT" "$log" /get_server_info '"model_path"'
}
# server_env ENGINE LOG: what the server side ran in and chose at start-up, for the sidecar.
server_env() {
  local ref backend
  case $1 in
    sglang*) ref="sglang-v0.5.10 packages:$(ref_get sglang-v0.5.10 packages_sha256 | cut -c1-16) image:$(ref_get sglang-v0.5.10 image_id | cut -c8-23)";;
    *) ref="miniserve uv.lock:$(sha256sum uv.lock | cut -c1-16)";;
  esac
  backend=$(grep -oE "attention_backend='?[a-z0-9_]+'?" "$2" | head -1)
  printf '{"engine": "%s", "env_ref": "%s", "startup": "%s", "log": "%s"}' "$1" "$ref" "${backend:-}" "$(basename "$2")"
}
# serving_run LABEL KIND LOG OUT PREFLIGHT ARGS...: genai-bench against the server on PORT. A
# rehearsal fails on any failed request (it exists to show the script works); a measurement
# records them in its rows and leaves the judgement to whoever reads the results.
serving_run() {
  local label=$1 kind=$2 slog=$3 out=$4 pre=$5; shift 5
  MINISERVE_SERVER_ENV=$(server_env "$label" "$slog") load python -m bench.serving --url "http://127.0.0.1:$PORT" \
      --server-kind "$kind" --label "$label" --results-dir "$RESULTS" --out "$out" --preflight-json "$pre" \
      $([ "$kind" = sglang ] && echo "--server-engine SGLang") $([ -n "${REHEARSAL:-}" ] && echo "--fail-on-errors") "$@"
}
# rotation N ARM...: the arms of round N, forwards in odd rounds and backwards in even ones.
rotation() { local r=$1; shift; if [ $((r % 2)) = 1 ]; then echo "$@"; else echo "$@" | tr ' ' '\n' | tac | tr '\n' ' '; fi; }

# ---------------------------------------------------------------- results
# selfstop PREFIX: copy RESULTS and PROF files named PREFIX* and the logs to STORE, check the
# copies, wait GRACE_S (five times that if a step failed) and shut the instance down. Not if
# the copy check fails.
selfstop() {
  local prefix=$1 dest=$STORE/$MINISERVE_INSTANCE files
  mkdir -p "$dest" || return 1
  files=$( (cd "$REPO" && ls -d "$RESULTS"/"$prefix"* "$PROF"/"$prefix"* 2>/dev/null) )
  [ -n "$files" ] || { el "selfstop: no $prefix* files"; return 1; }
  (cd "$REPO" && tar cf - $files | tar xf - -C "$dest" && sha256sum $files > "$dest/sha256.txt") || return 1
  cp -r "$LOGS" "$dest/" || return 1
  (cd "$dest" && sha256sum -c --quiet sha256.txt) || { el "copy check FAILED: not shutting down"; return 1; }
  touch "$dest/COPIED_$prefix"
  local grace=$GRACE_S; [ ${#FAILED[@]} -gt 0 ] && grace=$((GRACE_S * 5))
  el "copied $(echo $files | wc -w) files to $dest, checksums match; shutdown in ${grace}s"
  sleep "$grace"
  /usr/bin/shutdown
}

# The checks every job starts with; any failure stops the job before it measures anything.
m9_preflight() {
  must "preflight" bash autodl/preflight.sh --gpu "$GPU"
  must "open-file limit" nofile_ok
  must "this engine's environment" ms_check
  local e; for e in "$@"; do must "environment $e" env_check "$e"; done
  el "instance $MINISERVE_INSTANCE, commit $(git rev-parse --short HEAD), image ${MINISERVE_IMAGE_ID:-unset}, rounds $ROUNDS"
  el "cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
}
