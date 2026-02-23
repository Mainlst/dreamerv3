#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOGDIR="${REPO_ROOT}/logdir/walker2d3070/{timestamp}"
STEPS=""
ENV_ID="Walker2d-v4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --logdir)
      if [[ $# -lt 2 ]]; then
        echo "[train_walker2d_3070] --logdir requires a value" >&2
        exit 2
      fi
      LOGDIR="$2"
      shift 2
      ;;
    --steps)
      if [[ $# -lt 2 ]]; then
        echo "[train_walker2d_3070] --steps requires a value" >&2
        exit 2
      fi
      STEPS="$2"
      shift 2
      ;;
    --env-id)
      if [[ $# -lt 2 ]]; then
        echo "[train_walker2d_3070] --env-id requires a value" >&2
        exit 2
      fi
      ENV_ID="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'HELP'
Usage: ./scripts/train_walker2d_3070.sh [LOGDIR] [STEPS]
   or: ./scripts/train_walker2d_3070.sh [--logdir PATH] [--steps VALUE] [--env-id ENV_ID]

Examples:
  ./scripts/train_walker2d_3070.sh
  ./scripts/train_walker2d_3070.sh ./logdir/walker2d3070/{timestamp} 1.0e6
  ./scripts/train_walker2d_3070.sh --steps 1.0e6 --env-id Walker2d-v4
HELP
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
        echo "[train_walker2d_3070] Unknown argument: $1" >&2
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
  echo "[train_walker2d_3070] JAX GPU is healthy. Starting RTX 3070 config."
  echo "[train_walker2d_3070] task=gym_${ENV_ID}"

  CMD=(
    uv run --python 3.11 python dreamerv3/main.py
    --configs dmc_proprio
    --task "gym_${ENV_ID}"
    --logdir "$LOGDIR"
    --run.envs 4
    --run.eval_envs 2
    --run.train_ratio 256
    --jax.platform cuda
    --jax.compute_dtype bfloat16
    --jax.prealloc False
  )

  if [[ -n "$STEPS" ]]; then
    CMD+=(--run.steps "$STEPS")
    echo "[train_walker2d_3070] Overriding run.steps=$STEPS"
  fi

  "${CMD[@]}"
else
  echo "[train_walker2d_3070] JAX GPU sanity check failed. Aborting. Re-run scripts/setup_gpu_env.sh."
  exit 1
fi
