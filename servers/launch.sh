#!/usr/bin/env bash
# Start, check or stop the two model servers ReAgent calls: Qwen3.5 (vLLM) and FLUX.2 klein.
#
#   bash servers/launch.sh start --qwen-gpus 0 --flux-gpus 1,2,3    the paper's single-node layout
#   bash servers/launch.sh status
#   bash servers/launch.sh stop
#
# Options for start:
#   --qwen-gpus LIST   GPUs for Qwen3.5, one vLLM replica per GPU                   (default 0)
#   --flux-gpus LIST   GPUs for FLUX.2 klein, one worker per GPU                    (default 1)
#   --only qwen|flux   start only one of the two servers
#   --qwen-port N      Qwen gateway port (OpenAI-compatible API); its replicas use N+100 and up
#                                                                                   (default 8000)
#   --flux-port N      FLUX gateway port; its workers use N+10 and up               (default 8180)
#   --host ADDR        address both gateways listen on                              (default 0.0.0.0)
#   --models-dir DIR   weights from scripts/download_models.py   (default $REAGENT_MODELS or ./models)
#   --run-dir DIR      logs, PIDs and generated images                    (default ./runs/servers)
#   --dry-run          print the commands instead of running them
#
# Each Qwen replica and each FLUX worker needs one 48 GB GPU. The first Qwen start takes about
# 5 minutes (it compiles), 20 if the environment is on NFS; later starts reuse what it compiled.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="${1:-}"
[ $# -gt 0 ] && shift
QWEN_GPUS="0"; FLUX_GPUS="1"; ONLY=""; QWEN_PORT=8000; FLUX_PORT=8180; HOST="0.0.0.0"
MODELS_DIR=""; RUN_DIR="$ROOT/runs/servers"; DRY=0

usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --qwen-gpus)  QWEN_GPUS="$2"; shift 2 ;;
    --flux-gpus)  FLUX_GPUS="$2"; shift 2 ;;
    --only)       ONLY="$2"; shift 2 ;;
    --qwen-port)  QWEN_PORT="$2"; shift 2 ;;
    --flux-port)  FLUX_PORT="$2"; shift 2 ;;
    --host)       HOST="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --run-dir)    RUN_DIR="$2"; shift 2 ;;
    --dry-run)    DRY=1; shift ;;
    -h|--help)    usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

QWEN_WORKER_BASE_PORT=$((QWEN_PORT + 100)); FLUX_WORKER_BASE_PORT=$((FLUX_PORT + 10))

# The environment from setup.sh, unless one is already active.
if ! command -v vllm >/dev/null 2>&1 && [ -f "$ROOT/env.sh" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/env.sh" || true
fi
PY="$(command -v python || command -v python3)"
MODELS_DIR="$(realpath -m "${MODELS_DIR:-${REAGENT_MODELS:-$ROOT/models}}")"
RUN_DIR="$(realpath -m "$RUN_DIR")"
PID_DIR="$RUN_DIR/pids"
LOG_DIR="$RUN_DIR/logs"

# Model ids and pinned revisions: QWEN_REPO, QWEN_REV, FLUX_REPO, FLUX_REV.
eval "$("$PY" "$ROOT/reagent/models.py" --shell)"

# Exactly the flags the paper's Qwen server ran with (one replica per GPU, no tensor parallelism).
QWEN_ARGS=(
  --revision "$QWEN_REV" --tokenizer-revision "$QWEN_REV"
  --quantization moe_wna16 --dtype bfloat16 --tensor-parallel-size 1
  --enable-prefix-caching
  --structured-outputs-config '{"backend": "xgrammar"}'
  --reasoning-parser qwen3
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --max-num-seqs 128 --max-model-len 32768 --gpu-memory-utilization 0.90
  --trust-remote-code
)

die() { echo "error: $*" >&2; exit 1; }

# vLLM compiles GPU kernels when the engine starts (flashinfer), with the CUDA toolkit in CUDA_HOME,
# else with the system's nvcc, which may be missing or too old (it needs CUDA 12 or newer). Use the
# toolkit installed in the environment: the CUDA 13 packages, or with `setup.sh --cuda 12.9` the
# 12.9 compiler. The packages' compiler and headers are different minor versions of CUDA 13, which
# is safe but refused by a check in the headers; NVCC_APPEND_FLAGS turns that check off. They also
# have no libcudart.so, the name the linker looks for, only libcudart.so.13: it gets a link to it.
use_env_cuda_toolkit() {
  local env home runtime cache
  env="$("$PY" -c 'import sys; print(sys.prefix)')"
  home="$env/cuda-12.9"
  [ -x "$home/bin/nvcc" ] || \
    home="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
  if [ ! -x "$home/bin/nvcc" ]; then
    echo "warning: no CUDA compiler in the environment ($home); vLLM will look for the system's" >&2
    return 0
  fi
  export CUDA_HOME="$home" PATH="$home/bin:$PATH"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+$NVCC_APPEND_FLAGS }-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
  runtime="$(ls "$home"/lib/libcudart.so.1[0-9] | head -n 1)"
  mkdir -p "$RUN_DIR/cuda-link"
  ln -sfn "$runtime" "$RUN_DIR/cuda-link/libcudart.so"
  export FLASHINFER_EXTRA_LDFLAGS="-L'$RUN_DIR/cuda-link'${FLASHINFER_EXTRA_LDFLAGS:+ $FLASHINFER_EXTRA_LDFLAGS}"
  # Compiled code stays in the environment, per CUDA version: in ~/.cache it could be another
  # install's, and on an NFS home it makes the first start take 20 minutes instead of 5.
  cache="$env/server-cache/$(basename "$home")"
  export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$cache/vllm}" FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$cache}"
  command -v g++ >/dev/null 2>&1 || die "g++ not found: vLLM compiles GPU kernels when it starts (install your system's C++ compiler, e.g. the package g++)"
}

gpu_list() {
  [[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "bad GPU list '$1' (expected e.g. 1,2,3)"
  tr ',' ' ' <<< "$1"
}

# launch NAME GPU -- COMMAND...   (GPU empty for the CPU-only gateways)
launch() {
  local name="$1" gpu="$2"
  shift 3
  if [ "$DRY" = 1 ]; then
    printf '%s' "${gpu:+CUDA_VISIBLE_DEVICES=$gpu }"
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  mkdir -p "$PID_DIR" "$LOG_DIR"
  CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_CACHE="$MODELS_DIR/hf" HF_HUB_OFFLINE=1 \
    setsid nohup "$@" > "$LOG_DIR/$name.log" 2>&1 < /dev/null &
  echo $! > "$PID_DIR/$name.pid"
  echo "  started $name (pid $!${gpu:+, GPU $gpu}), log $LOG_DIR/$name.log"
}

# wait_http NAME URL TIMEOUT_SECONDS: until NAME answers. Gives up as soon as any started server has
# exited, not only NAME (a FLUX worker that fails at once shouldn't wait for Qwen's compile).
wait_http() {
  local name="$1" url="$2" timeout="$3" t=0 f dead
  [ "$DRY" = 1 ] && return 0
  until curl -fs -o /dev/null "$url"; do
    for f in "$PID_DIR"/*.pid; do
      kill -0 "$(cat "$f")" 2>/dev/null && continue
      dead="$(basename "$f" .pid)"
      echo "  $dead exited. Last lines of $LOG_DIR/$dead.log:" >&2
      tail -n 20 "$LOG_DIR/$dead.log" >&2 || true
      return 1
    done
    if [ "$t" -ge "$timeout" ]; then
      echo "  $name not healthy after ${timeout}s; see $LOG_DIR/$name.log" >&2
      return 1
    fi
    sleep 5
    t=$((t + 5))
    if [ $((t % 60)) -eq 0 ]; then echo "  waiting for $name (${t}s) ..."; fi
  done
  echo "  $name healthy"
}

# A port somebody already listens on would answer our health checks in our servers' place.
need_free_port() {
  if (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; then
    die "port $1 is already in use on this machine; pick others with --qwen-port and --flux-port"
  fi
}

# Every server is its own process group (setsid in launch), named by the pid we recorded. A vLLM
# replica that dies abnormally leaves its engine in the group, holding the GPU's memory.
alive() { kill -0 -- "-$1" 2>/dev/null; }

any_running() {
  local f
  for f in "$PID_DIR"/*.pid; do
    [ -e "$f" ] && alive "$(cat "$f")" && return 0
  done
  return 1
}

start() {
  local do_qwen=1 do_flux=1 i g h port
  case "$ONLY" in
    "") ;;
    qwen) do_flux=0 ;;
    flux) do_qwen=0 ;;
    *) die "--only must be qwen or flux" ;;
  esac
  local -a qg fg
  read -r -a qg <<< "$(gpu_list "$QWEN_GPUS")"
  read -r -a fg <<< "$(gpu_list "$FLUX_GPUS")"
  if [ "$do_qwen" = 1 ] && [ "$do_flux" = 1 ]; then
    for g in "${qg[@]}"; do for h in "${fg[@]}"; do
      [ "$g" != "$h" ] || die "GPU $g is in both --qwen-gpus and --flux-gpus"
    done; done
  fi
  if [ "$DRY" = 0 ]; then
    command -v vllm >/dev/null 2>&1 || die "vllm not found; run setup.sh and source env.sh first"
    ! any_running || die "servers already running from $RUN_DIR (use status or stop)"
    if [ "$do_qwen" = 1 ]; then
      need_free_port "$QWEN_PORT"
      for i in "${!qg[@]}"; do need_free_port $((QWEN_WORKER_BASE_PORT + i)); done
    fi
    if [ "$do_flux" = 1 ]; then
      need_free_port "$FLUX_PORT"
      for i in "${!fg[@]}"; do need_free_port $((FLUX_WORKER_BASE_PORT + i)); done
    fi
    local repo rev
    for repo in QWEN FLUX; do
      [ "$repo" = QWEN ] && [ "$do_qwen" = 0 ] && continue
      [ "$repo" = FLUX ] && [ "$do_flux" = 0 ] && continue
      eval "rev=\$${repo}_REV; name=\$${repo}_REPO"
      [ -d "$MODELS_DIR/hf/models--${name//\//--}/snapshots/$rev" ] || \
        die "$name @ $rev not in $MODELS_DIR (python scripts/download_models.py --only $(tr 'A-Z' 'a-z' <<< "$repo"))"
    done
    mkdir -p "$RUN_DIR"
    printf 'QWEN_PORT=%s\nFLUX_PORT=%s\n' "$QWEN_PORT" "$FLUX_PORT" > "$RUN_DIR/ports.env"
  fi
  echo "weights: $MODELS_DIR    run dir: $RUN_DIR"

  local flux_urls="" qwen_urls=""
  if [ "$do_flux" = 1 ]; then
    echo "FLUX.2 klein: ${#fg[@]} worker(s) on GPU(s) $FLUX_GPUS"
    for i in "${!fg[@]}"; do
      port=$((FLUX_WORKER_BASE_PORT + i))
      launch "flux-$i" "${fg[$i]}" -- "$PY" "$ROOT/servers/flux2_klein/server.py" \
        --host 127.0.0.1 --port "$port" --worker-id "flux-$i" \
        --repo "$FLUX_REPO" --revision "$FLUX_REV" --output-dir "$RUN_DIR/flux/outputs"
      flux_urls="${flux_urls:+$flux_urls,}http://127.0.0.1:$port"
    done
  fi
  if [ "$do_qwen" = 1 ]; then
    [ "$DRY" = 1 ] || use_env_cuda_toolkit
    echo "Qwen3.5: ${#qg[@]} replica(s) on GPU(s) $QWEN_GPUS"
    for i in "${!qg[@]}"; do
      port=$((QWEN_WORKER_BASE_PORT + i))
      launch "qwen-$i" "${qg[$i]}" -- vllm serve "$QWEN_REPO" "${QWEN_ARGS[@]}" \
        --host 127.0.0.1 --port "$port"
      qwen_urls="${qwen_urls:+$qwen_urls,}http://127.0.0.1:$port"
      # One at a time: the first replica compiles, the others reuse its compile cache.
      wait_http "qwen-$i" "http://127.0.0.1:$port/v1/models" 2400 || \
        die "a server failed to start; stop the rest with: bash servers/launch.sh stop"
    done
    launch qwen-gateway "" -- "$PY" "$ROOT/servers/qwen_vllm/gateway.py" \
      --host "$HOST" --port "$QWEN_PORT" --workers "$qwen_urls"
    wait_http qwen-gateway "http://127.0.0.1:$QWEN_PORT/health" 60 || die "Qwen gateway failed to start"
  fi
  if [ "$do_flux" = 1 ]; then
    for i in "${!fg[@]}"; do
      wait_http "flux-$i" "http://127.0.0.1:$((FLUX_WORKER_BASE_PORT + i))/health" 1800 || \
        die "a server failed to start; stop the rest with: bash servers/launch.sh stop"
    done
    launch flux-gateway "" -- "$PY" "$ROOT/servers/flux2_klein/gateway.py" \
      --host "$HOST" --port "$FLUX_PORT" --workers "$flux_urls" --output-dir "$RUN_DIR/flux/outputs"
    wait_http flux-gateway "http://127.0.0.1:$FLUX_PORT/health" 60 || die "FLUX gateway failed to start"
  fi
  if [ "$DRY" = 0 ]; then
    echo
    [ "$do_qwen" = 1 ] && echo "Qwen3.5: http://$(hostname):$QWEN_PORT/v1"
    [ "$do_flux" = 1 ] && echo "FLUX.2 klein: http://$(hostname):$FLUX_PORT"
  fi
  return 0
}

status() {
  local f name pid any=0
  for f in "$PID_DIR"/*.pid; do
    [ -e "$f" ] || continue
    any=1
    name="$(basename "$f" .pid)"
    pid="$(cat "$f")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "  $name: running (pid $pid)"
    else
      echo "  $name: NOT running (pid $pid; see $LOG_DIR/$name.log)"
    fi
  done
  if [ "$any" = 0 ]; then echo "no servers started from $RUN_DIR"; return 0; fi
  # shellcheck disable=SC1091
  [ -f "$RUN_DIR/ports.env" ] && source "$RUN_DIR/ports.env"
  [ -e "$PID_DIR/qwen-gateway.pid" ] && \
    echo "  Qwen health: $(curl -fs "http://127.0.0.1:$QWEN_PORT/health" || echo unreachable)"
  [ -e "$PID_DIR/flux-gateway.pid" ] && \
    echo "  FLUX health: $(curl -fs "http://127.0.0.1:$FLUX_PORT/health" || echo unreachable)"
  return 0
}

stop() {
  local f name pid
  # Gateways first, then the workers. Each process leads its own process group (setsid), so the
  # whole group is signalled, including vLLM's engine processes.
  for f in "$PID_DIR"/*gateway.pid "$PID_DIR"/*.pid; do
    [ -e "$f" ] || continue
    name="$(basename "$f" .pid)"
    pid="$(cat "$f")"
    if alive "$pid"; then
      kill -TERM -- "-$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do alive "$pid" || break; sleep 1; done
      if alive "$pid"; then
        kill -KILL -- "-$pid" 2>/dev/null || true
      fi
      echo "  stopped $name (pid $pid)"
    fi
    rm -f "$f"
  done
}

case "$CMD" in
  start)  start ;;
  status) status ;;
  stop)   stop ;;
  -h|--help|"") usage 0 ;;
  *) echo "unknown command: $CMD" >&2; usage 1 ;;
esac
