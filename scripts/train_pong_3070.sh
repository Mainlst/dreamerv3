#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOGDIR="${REPO_ROOT}/logdir/pong3070/{timestamp}"
STEPS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --logdir)
      if [[ $# -lt 2 ]]; then
        echo "[train_pong_3070] --logdir requires a value" >&2
        exit 2
      fi
      LOGDIR="$2"
      shift 2
      ;;
    --steps)
      if [[ $# -lt 2 ]]; then
        echo "[train_pong_3070] --steps requires a value" >&2
        exit 2
      fi
      STEPS="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/train_pong_3070.sh [LOGDIR] [STEPS]
   or: ./scripts/train_pong_3070.sh [--logdir PATH] [--steps VALUE]

Examples:
  ./scripts/train_pong_3070.sh
  ./scripts/train_pong_3070.sh ./logdir/pong3070/{timestamp} 1.0e7
  ./scripts/train_pong_3070.sh --steps 1.0e7
EOF
      exit 0
      ;;
    *)
      if [[ -z "${LOGDIR_SET:-}" ]]; then
        LOGDIR="$1"
        LOGDIR_SET=1
        shift
      elif [[ -z "${STEPS}" ]]; then
        STEPS="$1"
        shift
      else
        echo "[train_pong_3070] Unknown argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

uv sync --python 3.11 >/dev/null

CUDA_LIBS="$(
uv run --python 3.11 python - <<'PY'
import glob
import site
paths = []
for base in site.getsitepackages():
  paths += glob.glob(base + '/nvidia/*/lib')
  paths += glob.glob(base + '/nvidia/*/lib64')
print(':'.join(paths))
PY
)"

export LD_LIBRARY_PATH="${CUDA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

GPU_CHECK='import jax, jax.numpy as jnp; assert any(d.platform=="gpu" for d in jax.devices()); x=jnp.ones((64,64), jnp.float32); y=x@x; _=float(y[0,0])'

if uv run --python 3.11 python -c "$GPU_CHECK" >/dev/null 2>&1; then
  echo "[train_pong_3070] JAX GPU is healthy. Starting RTX 3070 config."
  CMD=(
    uv run --python 3.11 python dreamerv3/main.py
    --configs atari_pong_3070
    --logdir "$LOGDIR"
  )
  if [[ -n "$STEPS" ]]; then
    CMD+=(--run.steps "$STEPS")
    echo "[train_pong_3070] Overriding run.steps=$STEPS"
  fi
  "${CMD[@]}"
else
  echo "[train_pong_3070] JAX GPU sanity check failed. Aborting. Re-run scripts/setup_gpu_env.sh."
  exit 1
fi
