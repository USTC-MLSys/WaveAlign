#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
env_dir=${1:?Usage: bash ae/fa4/install.sh /absolute/path/to/venv}
[[ $env_dir == /* ]] || { echo 'Use an absolute environment path.' >&2; exit 2; }
python3.12 -m venv "$env_dir"
py="$env_dir/bin/python"
export PATH=/usr/local/cuda/bin:$PATH
# QuACK declares a CUTLASS dev pin. Use the complete package set measured on H100.
"$py" -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu130 -r "$here/requirements.txt"
"$py" -m pip install kahypar==1.3.7 matplotlib
if ! issues=$("$py" -m pip check); then
    [[ $issues == 'quack-kernels 0.5.3 has requirement nvidia-cutlass-dsl==4.6.0.dev0, but you have nvidia-cutlass-dsl 4.6.2.' ]] || { echo "$issues" >&2; exit 1; }
fi
src=$(mktemp -d)
trap 'rm -rf -- "$src"' EXIT
rev=d9c4d15f5c591adb4f216dae3864333ea8bb6b61
git -C "$src" init -q
git -C "$src" fetch -q --depth=1 https://github.com/Dao-AILab/flash-attention.git "$rev"
git -C "$src" checkout -q --detach FETCH_HEAD
pkg=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/flash_attn
mkdir -p "$pkg/cute"
cp -a "$src/flash_attn/cute/." "$pkg/cute/"
printf '%s\n' '"""Isolated FA4 PR2903 import namespace."""' > "$pkg/__init__.py"
patch --batch --fuzz=0 -p1 -d "$pkg/cute" < "$here/row-permutation.patch"
overlay="$env_dir/fa4-overlay"
mkdir -p "$overlay"
sp=$(dirname "$pkg")
for pat in flash_attn nvidia_cutlass_dsl* quack* tvm_ffi* apache_tvm_ffi*; do
    for item in "$sp"/$pat; do
        [[ -e $item ]] || continue
        ln -sfn "$item" "$overlay/$(basename "$item")"
    done
done
"$py" "$here/smoke.py" fa4
