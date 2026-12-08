#!/usr/bin/env bash
set -Eeuo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$here/../.." && pwd)
env_dir=${1:?Usage: bash ae/wan_env/install.sh /absolute/path/to/wan-env}
[[ $env_dir == /* ]] || { echo 'Use an absolute environment path.' >&2; exit 2; }

python3.12 -m venv "$env_dir"
py="$env_dir/bin/python"
export PATH=/usr/local/cuda/bin:$PATH
export PIP_DISABLE_PIP_VERSION_CHECK=1

constraints="$env_dir/ae-constraints.txt"
cat >"$constraints" <<'CONSTRAINTS'
torch==2.11.0+cu130
torchvision==0.26.0+cu130
torchaudio==2.11.0+cu130
transformers==5.10.1
diffusers==0.38.0
triton==3.6.0
nvidia-cutlass-dsl==4.5.2
numpy==2.3.5
quack-kernels==0.5.0
torch-c-dlpack-ext==0.1.5
CONSTRAINTS

"$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -c "$constraints" \
    'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' 'torchaudio==2.11.0+cu130'

xattn_dir="$env_dir/src/x-attention"
mkdir -p "$env_dir/src"
if [[ ! -d $xattn_dir/.git ]]; then
    git init -q "$xattn_dir"
    git -C "$xattn_dir" remote add origin https://github.com/mit-han-lab/x-attention.git
    git -C "$xattn_dir" fetch -q --depth=1 origin e37988770b9d1bebd489eba011d615f35587ba08
    git -C "$xattn_dir" checkout -q --detach FETCH_HEAD
fi
for p in lazy-execution-import noncausal-padding; do
    pf="$repo_root/third_party/xattention/$p.patch"
    if ! git -C "$xattn_dir" apply --reverse --check "$pf" 2>/dev/null; then
        git -C "$xattn_dir" apply "$pf"
    fi
done

export VLLM_OMNI_TARGET_DEVICE=cuda
export VLLM_OMNI_VERSION_OVERRIDE=0.20.0+wavealign
"$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -c "$constraints" \
    'vllm==0.20.0' 'flash-attn-4==4.0.0b4' 'numba==0.65.0' 'sentencepiece==0.2.1' \
    'transformers==5.10.1' 'diffusers==0.38.0' 'lpips==0.1.4' 'scikit-image==0.26.0' \
    'kahypar==1.3.7' 'scipy' 'ftfy' 'opencv-python-headless' 'matplotlib' -e "$repo_root"
"$py" -m pip install --no-deps -e "$xattn_dir"
"$py" -m pip install --no-deps 'pyiqa==0.1.16' 'addict==2.4.0' 'future==1.0.0'

"$py" - <<'SMOKE'
import torch, vllm, vllm_omni, diffusers, transformers, lpips
from xattn.src.Xattention import xattn_estimate
assert torch.cuda.is_available(), "CUDA unavailable in wan-env"
print("Wan/LTX generation env smoke passed:", torch.cuda.get_device_name(0), vllm.__version__)
SMOKE
