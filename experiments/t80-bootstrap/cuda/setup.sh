#!/bin/bash
# PyTorch for CUDA 12.6 in a user folder. Stops if the disk would fall below MIN_FREE_GB (default 25).
set -euo pipefail
: "${PY_DIR:?}" "${CUDA_LIB:?}"; MIN=${MIN_FREE_GB:-25}
mkdir -p "$PY_DIR" "$PY_DIR.tmp"; export TMPDIR="$PY_DIR.tmp"
free(){ df --output=avail -BG "$PY_DIR" | tail -1 | tr -dc 0-9; }
[ "$(free)" -ge $((MIN + 5)) ] || { echo "only $(free) GB free, need $((MIN + 5))"; exit 1; }
get(){ nice -n 19 python3 -m pip install -q --no-cache-dir --no-deps --target "$PY_DIR" --upgrade --index-url https://download.pytorch.org/whl/cu126 "$@"; }
get torch==2.7.1
# one call: --upgrade replaces the shared nvidia folder, so separate calls would delete each other
get nvidia-cuda-cupti-cu12==12.6.80 nvidia-cudnn-cu12==9.5.1.17 nvidia-nccl-cu12==2.26.2 nvidia-cusparselt-cu12==0.6.3 nvidia-cufile-cu12==1.11.1.6
get numpy sympy mpmath typing_extensions filelock fsspec Jinja2 MarkupSafe networkx setuptools==78.1.0
rmdir "$PY_DIR.tmp" || true
PYTHONPATH="$PY_DIR" LD_LIBRARY_PATH="$CUDA_LIB" python3 -c "
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch.cuda.get_arch_list())
assert 'sm_60' in torch.cuda.get_arch_list(), 'no Pascal kernels in this build'  # sm_60 code runs on the 1080 Ti (sm_61)"
du -sh "$PY_DIR"; echo "free: $(free) GB"
