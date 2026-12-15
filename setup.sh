#!/usr/bin/env bash
# One-command setup for ReAgent: the Python environment (harness and both model servers),
# optionally the Codex CLI, the model weights, and a self-check.
#
#   bash setup.sh                     environment in ./.venv (CUDA 13.0 wheels: NVIDIA driver >= 580)
#   bash setup.sh --cuda 12.9         CUDA 12.9 wheels, for older drivers
#   bash setup.sh --env-dir DIR       put the environment elsewhere (e.g. local disk if home is on NFS)
#   bash setup.sh --with-codex        also install the Codex CLI (only the GPT-diagnosis ablation uses it)
#   bash setup.sh --download-models   also download the model weights (about 64 GB) to --models-dir
#   bash setup.sh --models-dir DIR    where the weights go (default ./models)
#   bash setup.sh --check             run scripts/check_env.py at the end
#
# Afterwards: source env.sh  (activates the environment and points the model caches at --models-dir)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$ROOT/.venv"
MODELS_DIR="${REAGENT_MODELS:-$ROOT/models}"
CUDA="13.0"
WITH_CODEX=0
DOWNLOAD=0
CHECK=0
CODEX_VERSION="0.163.0"

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --env-dir)         ENV_DIR="$2"; shift 2 ;;
    --models-dir)      MODELS_DIR="$2"; shift 2 ;;
    --cuda)            CUDA="$2"; shift 2 ;;
    --with-codex)      WITH_CODEX=1; shift ;;
    --download-models) DOWNLOAD=1; shift ;;
    --check)           CHECK=1; shift ;;
    -h|--help)         usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done
case "$CUDA" in
  13.0) LOCK="requirements.lock" ;;
  12.9) LOCK="requirements-cu129.lock" ;;
  *) echo "--cuda must be 13.0 or 12.9 (got '$CUDA')" >&2; exit 1 ;;
esac
ENV_DIR="$(realpath -m "$ENV_DIR")"
MODELS_DIR="$(realpath -m "$MODELS_DIR")"
PY="$ENV_DIR/bin/python"
# If uv has to download Python 3.11, keep it next to the environment, on the same disk: unpacked
# into a home directory on NFS, it makes the install and every Python start slow.
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(dirname "$ENV_DIR")/.uv-python}"
# The same for uv's package cache (~11 GB), which also lets uv hardlink instead of copying.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$(dirname "$ENV_DIR")/.uv-cache}"
say() { printf '\n==> %s\n' "$*"; }

# 1. uv, which creates the environment and installs the lock exactly. If it is missing, it is
# installed with pip from the first Python >= 3.8 found (uv's own minimum); the default `python3`
# of some systems is older than that.
if ! command -v uv >/dev/null 2>&1; then
  BOOT_PY=""
  for cand in python3 /usr/bin/python3 python3.13 python3.12 python3.11 python3.10 python3.9 python3.8; do
    if command -v "$cand" >/dev/null 2>&1 &&
       "$cand" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null &&
       "$cand" -m pip --version >/dev/null 2>&1; then
      BOOT_PY="$cand"; break
    fi
  done
  if [ -n "$BOOT_PY" ]; then
    say "Installing uv ($BOOT_PY -m pip install --user uv)"
  fi
  if [ -z "$BOOT_PY" ] || ! "$BOOT_PY" -m pip install --user --quiet uv; then
    echo "Could not install uv with pip (it needs a Python >= 3.8 with pip). Install it as" \
         "described at https://docs.astral.sh/uv/getting-started/installation/ and rerun." >&2
    exit 1
  fi
  export PATH="$("$BOOT_PY" -m site --user-base)/bin:$PATH"
fi

# 2. The environment: Python 3.11 (uv downloads it if the system has none), then exactly the lock.
if [ -x "$PY" ]; then
  say "Reusing the environment in $ENV_DIR"
else
  say "Creating the environment in $ENV_DIR (Python 3.11)"
  uv venv --python 3.11 "$ENV_DIR"
fi
say "Installing the pinned packages from $LOCK (several GB on the first run)"
uv pip sync --python "$PY" "$ROOT/$LOCK"
# ultralytics wants opencv-python and vLLM opencv-python-headless. They are the same cv2 folder, so
# whichever is written last stays: the headless one, as the other needs OpenGL (libGL.so.1).
uv pip install --python "$PY" --no-deps --reinstall-package opencv-python-headless \
  "$(grep '^opencv-python-headless==' "$ROOT/$LOCK")"
uv pip install --python "$PY" --no-deps -e "$ROOT"
echo "$LOCK" > "$ENV_DIR/.reagent-lock"

# 3. With CUDA 12.9, NVIDIA's compiler: vLLM compiles GPU kernels when it starts, and PyPI only has
# CUDA 13's. NVIDIA's own archives, checksums from its redistrib_12.9.1.json.
if [ "$CUDA" = 12.9 ] && [ ! -x "$ENV_DIR/cuda-12.9/bin/nvcc" ]; then
  say "Installing the CUDA 12.9 compiler (80 MB)"
  rm -rf "$ENV_DIR/cuda-12.9.part"; mkdir -p "$ENV_DIR/cuda-12.9.part"
  while read -r part version sha; do
    archive="$ENV_DIR/cuda-12.9.part/$part.tar.xz"
    curl -fsSL --retry 3 -o "$archive" \
      "https://developer.download.nvidia.com/compute/cuda/redist/$part/linux-x86_64/$part-linux-x86_64-$version-archive.tar.xz"
    echo "$sha  $archive" | sha256sum --check --quiet
    tar -xJf "$archive" -C "$ENV_DIR/cuda-12.9.part" --strip-components=1
    rm "$archive"
  done <<'EOF'
cuda_nvcc 12.9.86 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
cuda_cudart 12.9.79 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
EOF
  mv "$ENV_DIR/cuda-12.9.part" "$ENV_DIR/cuda-12.9"
fi

# 4. The Codex CLI (optional): the standalone release the paper's GPT-diagnosis runs used.
if [ "$WITH_CODEX" = 1 ]; then
  say "Installing the Codex CLI $CODEX_VERSION"
  if [ "$(uname -m)" != x86_64 ]; then
    echo "The pinned Codex build is for x86_64 Linux; install Codex $CODEX_VERSION another way." >&2
    exit 1
  fi
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/codex.tar.gz" \
    "https://github.com/openai/codex/releases/download/rust-v${CODEX_VERSION}/codex-x86_64-unknown-linux-musl.tar.gz"
  tar -xzf "$tmp/codex.tar.gz" -C "$tmp"
  install -m 755 "$tmp/codex-x86_64-unknown-linux-musl" "$ENV_DIR/bin/codex"
  rm -rf "$tmp"
  "$ENV_DIR/bin/codex" --version
fi

# 5. env.sh: activate the environment and point the model caches at the weights.
cat > "$ROOT/env.sh" <<EOF
# Written by setup.sh. Usage: source env.sh
source "$ENV_DIR/bin/activate"
export REAGENT_MODELS="$MODELS_DIR"
export HF_HUB_CACHE="\$REAGENT_MODELS/hf"
export TORCH_HOME="\$REAGENT_MODELS/torch"
EOF

# 6. Weights and self-check (optional).
if [ "$DOWNLOAD" = 1 ]; then
  say "Downloading model weights to $MODELS_DIR"
  REAGENT_MODELS="$MODELS_DIR" "$PY" "$ROOT/scripts/download_models.py"
fi
if [ "$CHECK" = 1 ]; then
  say "Checking the environment"
  REAGENT_MODELS="$MODELS_DIR" "$PY" "$ROOT/scripts/check_env.py"
fi
say "Done. Next: source env.sh"
