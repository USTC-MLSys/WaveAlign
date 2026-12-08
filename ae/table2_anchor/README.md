# Table II & Fig. 11 Kernel Replay (`ae/table2_anchor`)

This directory contains the BF16 chunked `zstd` tensor codec (`qkv_codec.py`), `128×128` FA4 block-sparse metadata builder (`kv_compact.py`), and the H100 kernel replay harness (`replay.py`).

Run all commands from the repository root following [../README.md](../README.md):

```bash
export GPU_PY="${GPU_PY:-$PWD/ae/outputs/fa4-env/bin/python}"
export N="${N:-$PWD/ae/outputs/fig11-native}"

# 1. Replay Original vs. WaveAlign + 4-component overheads on native F401 capture (from Stage 1):
"$GPU_PY" ae/table2_anchor/replay.py run --family xattention --wavealign-costs \
  --native-dir "$N/F401/step16_layer24_positive" --samples 3 \
  --output ae/outputs/table2-wavealign-costs.json

# 2. Full live 8-method Table II + Fig. 3 + Fig. 12 + Fig. 13 suite (Stage 2):
"$GPU_PY" ae/run_f401_suite.py \
  --native-dir "$N/F401/step16_layer24_positive" \
  --out ae/outputs/h100_results/f401_suite
```

Every invocation verifies per-head row-permutation bijections and 40-head bit-for-bit BF16 attention output preservation after inverse permutation.
