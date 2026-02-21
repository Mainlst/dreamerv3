#!/usr/bin/env bash
set -euo pipefail

uv sync --python 3.11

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

if [[ -z "${CUDA_LIBS}" ]]; then
  echo "[setup_gpu_env] CUDA runtime libraries were not found in the venv."
  exit 1
fi

cat > .env.gpu <<EOF
export LD_LIBRARY_PATH=${CUDA_LIBS}:\${LD_LIBRARY_PATH:-}
EOF

echo "[setup_gpu_env] Wrote .env.gpu"
echo "[setup_gpu_env] Run: source .env.gpu"

source .env.gpu
uv run --python 3.11 python - <<'PY'
import jax
import jax.numpy as jnp
assert any(d.platform == 'gpu' for d in jax.devices()), jax.devices()
x = jnp.ones((128, 128), jnp.float32)
y = x @ x
print('[setup_gpu_env] GPU check passed:', jax.__version__, jax.devices(), float(y[0, 0]))
PY
