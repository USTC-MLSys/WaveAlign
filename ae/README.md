# WaveAlign Artifact Evaluation (HPCA 2027 #3861)

This artifact reproduces the experimental figures and tables in *WaveAlign: Cache-Aware Query-Row Scheduling for Sparse Attention in Long-Video Generation* (HPCA 2027 #3861). Run all commands from the repository root.

---

## 1. Environment Preparation

Hardware and software requirements for H100 evaluation:
- 1× NVIDIA H100 SXM 80 GB (tested with driver `580.196.07`, CUDA `13.0`, Nsight Compute `2025.3+` with counter access enabled via root or `NVreg_RestrictProfilingToAdminUsers=0`)
- Ubuntu 24.04, Python 3.12 (`python3.12-venv`, `python3.12-dev`), `build-essential`, `git`, `patch`, `libzstd1`:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    python3.12-venv python3.12-dev \
    build-essential git patch libzstd1
  ```
- Diffusers model checkpoints for live trajectory capture and end-to-end generation (both public & ungated on Hugging Face):
  - `Wan2.1-T2V-14B` (`Wan-AI/Wan2.1-T2V-14B-Diffusers`, placed at or symlinked to `models/Wan2.1-D`, or overridden via `WAN_MODEL`)
  - `LTX-2.3-22B` (`diffusers/LTX-2.3-Diffusers`, placed at or symlinked to `models/LTX-2.3-D`, or overridden via `LTX_MODEL`)

### 1.1 Install Isolated Python Environments (`GPU_PY` & `WAN_PY`)

Build `fa4-env` for FlashAttention-4 kernel profiling and `wan-env` for `vLLM-Omni` + `Diffusers` + patched `XAttention` live capture and end-to-end generation:

```bash
bash ae/fa4/install.sh "$PWD/ae/outputs/fa4-env"
bash ae/wan_env/install.sh "$PWD/ae/outputs/wan-env"
```

Export the interpreter, CUDA, and model paths:

```bash
export GPU_PY="$PWD/ae/outputs/fa4-env/bin/python"
export WAN_PY="$PWD/ae/outputs/wan-env/bin/python"
export WAN_MODEL="$PWD/models/Wan2.1-D"
export LTX_MODEL="$PWD/models/LTX-2.3-D"
export PATH="/usr/local/cuda/bin:$PATH"
```

### 1.2 Download Model Checkpoints (If Not Already Local)

```bash
"$WAN_PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Wan-AI/Wan2.1-T2V-14B-Diffusers", local_dir="models/Wan2.1-D")
snapshot_download("diffusers/LTX-2.3-Diffusers", local_dir="models/LTX-2.3-D")
PY
```

### 1.3 Materialize Instrumented Runtime Source Trees (Bundled in Repository)

All instrumented `Wan2.1` and `LTX-2.3` capture, 22-step wave-census, and end-to-end benchmark source trees are bundled inside `ae/vendor/runtime_sources/` (described by `ae/vendor/runtime_sources/MANIFEST.json`) and materialized via:

```bash
"$GPU_PY" ae/runtime_sources.py --kind all
```

### 1.4 Quick CPU Functional Self-Checks (No GPU or Model Weights Required)

Stage 1 (`ae/paper_constructor.py`) computes the rank-2 2D spectral row coordinates via bit-packed matrix-free centered subspace iteration (Algorithm 1, with 1D prefix/suffix cumulative integrals, rank-1 column-mean centering corrections, register 2-column thin QR, and closed-form $2 \times 2$ Rayleigh–Ritz) and partitions the 2D embedding into wave-sized ($W = 132$) buckets via capacity-balanced closed-form $2 \times 2$ principal-axis bisection with polar-angle intra-bucket ordering before Stage 2 intra-wave descending-NNZ alignment.

```bash
"$GPU_PY" ae/paper_constructor.py
"$GPU_PY" ae/table2_constructors.py
"$GPU_PY" ae/vendor/e2e_runtime/adaptive_guard.py --self-test-cpu
"$GPU_PY" ae/reproduce_fig14_live.py --self-test-cpu
```

The LaTeX camera-ready Artifact Appendix is provided at [`ae/ARTIFACT_APPENDIX.tex`](ARTIFACT_APPENDIX.tex), and all paper-style Matplotlib figure renderers are centralized in [`ae/paper_plot_styles.py`](paper_plot_styles.py).

---

## 2. Live H100 Reproduction Workflow

Export the workspace paths once before running either the master script or individual stages:

```bash
export GPU_PY="${GPU_PY:-$PWD/ae/outputs/fa4-env/bin/python}"
export WAN_PY="${WAN_PY:-$PWD/ae/outputs/wan-env/bin/python}"
export WAN_MODEL="${WAN_MODEL:-$PWD/models/Wan2.1-D}"
export LTX_MODEL="${LTX_MODEL:-$PWD/models/LTX-2.3-D}"
export N="${N:-$PWD/ae/outputs/fig11-native}"
export OUT="${OUT:-$PWD/ae/outputs/h100_results}"
export PATH="/usr/local/cuda/bin:$PATH"
```

### End-to-end sequential runner
```bash
# Default workflow (~15 hours; executes representative E2E subsets via AE_E2E_MODE=subset):
bash ae/run_all_ae_live.sh

# Full 40-step E2E grid (~72 hours):
AE_E2E_MODE=full bash ae/run_all_ae_live.sh
```

### Stage-by-stage commands

1. **Native `Wan2.1-T2V-14B` 5-length Q/K/V capture & verification (`F161, F241, F321, F401, F481` → `148K..436K` tokens at `step 16 / layer 24`)**:
   ```bash
   N="${N:-$PWD/ae/outputs/fig11-native}"
   "$GPU_PY" ae/prepare_fig11.py --dump 161 241 321 401 481 \
     --dump-to "$N" --wan-python "$WAN_PY" --model "$WAN_MODEL"
   "$GPU_PY" ae/prepare_fig11.py --require-full-sweep \
     --native-dir "$N/F161/step16_layer24_positive" \
     --native-dir "$N/F241/step16_layer24_positive" \
     --native-dir "$N/F321/step16_layer24_positive" \
     --native-dir "$N/F401/step16_layer24_positive" \
     --native-dir "$N/F481/step16_layer24_positive"
   ```

2. **Table I, Fig. 3 (Roofline), Fig. 12 (24 independent NCU runs), Table II (8 reordering methods + overheads), and Fig. 13 (24 ablations)** on `F401`:
   ```bash
   N="${N:-$PWD/ae/outputs/fig11-native}"
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   "$GPU_PY" ae/run_f401_suite.py \
     --native-dir "$N/F401/step16_layer24_positive" \
     --out "$OUT/f401_suite"
   ```

3. **Fig. 11 (5 sequence lengths × 4 sparse methods × 4 configurations = 80 bars)**:
   ```bash
   N="${N:-$PWD/ae/outputs/fig11-native}"
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   mkdir -p "$N/all-orders" "$OUT/fig11"
   for f in 161 241 321 401 481; do
     "$GPU_PY" ae/prepare_fig11_selectors.py "$N/F$f/step16_layer24_positive"
     for fam in xattention minference sparge flexprefill; do
       [ -f "$N/all-orders/F$f-$fam.json" ] || \
         "$GPU_PY" ae/table2_anchor/replay.py run --family "$fam" --fig11-all \
           --native-dir "$N/F$f/step16_layer24_positive" --samples 3 \
           --output "$N/all-orders/F$f-$fam.json"
     done
   done
   "$GPU_PY" ae/summarize_fig11_native.py "$N"
   cp "$N/all-orders/fig11_live.csv" "$OUT/fig11/fig11_live.csv"
   "$GPU_PY" ae/render_fig11_native.py "$OUT/fig11/fig11_live.csv" "$OUT/fig11/fig11_live.pdf"
   ```

4. **Fig. 14 (Sequence-length, retained-density, and wave-KV-reuse $s_w$ sweeps with the frozen §IV-E policy tree + online GPU Adaptive guard; offline tree retraining is skipped by default — pass `--retrain-tree --save-tree-profile` to capture calibration trajectories and refit the §IV-E decision tree live)**:
   ```bash
   N="${N:-$PWD/ae/outputs/fig11-native}"
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   "$GPU_PY" ae/reproduce_fig14_live.py \
     --out "$OUT/fig14" --f401-dir "$N/F401/step16_layer24_positive" \
     --wan-python "$WAN_PY" --model "$WAN_MODEL"
   ```

5. **Fig. 5 (22-step `Wan2.1-14B` `F401` trajectory streaming online 4-selector wave statistics at `Steps 3, 13, 22`)**:
   ```bash
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   "$GPU_PY" ae/reproduce_fig5_live.py \
     --out "$OUT/fig5" --wan-python "$WAN_PY" --model "$WAN_MODEL"
   ```

6. **Fig. 2 (`LTX-2.3-22B` `601..1401` frames + `Wan2.1-14B` `161..401` frames upper-bound gap $G$)**:
   ```bash
   N="${N:-$PWD/ae/outputs/fig11-native}"
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   "$GPU_PY" ae/reproduce_fig2_live.py \
     --out "$OUT/fig2" --ltx-model "$LTX_MODEL" --wan-model "$WAN_MODEL" \
     --wan-fig11-root "$N" --wan-python "$WAN_PY"
   ```

7. **Optional Per-Combination Adaptive Skip Offline Calibration (§IV-E: `Wan2.1` & `LTX-2.3` × `XAttention` & `SpargeAttn`; skipped by default in `run_all_ae_live.sh` via `AE_SKIP_CALIBRATION=1`, using the frozen profiles in `ae/vendor/e2e_runtime/profiles/`)**:
   ```bash
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   "$WAN_PY" ae/calibrate_adaptive_skip.py \
     --steps 2 --work-dir "$OUT/adaptive_calibration" \
     --out-json "$OUT/adaptive_skip_calibration.json" \
     --out-csv "$OUT/adaptive_skip_calibration.csv" \
     --wan-python "$WAN_PY" \
     --wan-model-dir "$WAN_MODEL" --ltx-model-dir "$LTX_MODEL"
   ```

8. **Table III (E2E video generation quality & bitwise equivalence on Penguin Video Benchmark)**:
   ```bash
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   # Representative subset (2 prompts × 2 models × 5 modes = 20 full 40-step decoded videos):
   "$WAN_PY" ae/reproduce_table3_e2e.py --mode subset --num-prompts 2 \
     --work-dir "$OUT/table3_e2e" \
     --out-csv "$OUT/table3_live.csv" --out-json "$OUT/table3_live.json" \
     --wan-python "$WAN_PY" --wan-model-dir "$WAN_MODEL" --ltx-model-dir "$LTX_MODEL"
   # Full 20-prompt benchmark (200 full 40-step decoded videos):
   "$WAN_PY" ae/reproduce_table3_e2e.py --mode full \
     --work-dir "$OUT/table3_e2e" \
     --out-csv "$OUT/table3_live.csv" --out-json "$OUT/table3_live.json" \
     --wan-python "$WAN_PY" --wan-model-dir "$WAN_MODEL" --ltx-model-dir "$LTX_MODEL"
   ```

9. **Fig. 9 (E2E video generation latency & speedup across sequence lengths with live online Adaptive Skip)**:
   ```bash
   OUT="${OUT:-$PWD/ae/outputs/h100_results}"
   # Representative 4-step verification subset:
   "$GPU_PY" ae/reproduce_fig9_e2e.py --mode subset --steps 4 \
     --work-dir "$OUT/fig9_e2e" \
     --out-csv "$OUT/fig9_live.csv" --out-json "$OUT/fig9_live.json" --out-pdf "$OUT/fig9_live.pdf" \
     --wan-python "$WAN_PY" --wan-model-dir "$WAN_MODEL" --ltx-model-dir "$LTX_MODEL"
   # Full 40-step reproduction (all 40 steps × 5 lengths × 4 panels = 80 full 40-step E2E runs):
   "$GPU_PY" ae/reproduce_fig9_e2e.py --mode full \
     --work-dir "$OUT/fig9_e2e" \
     --out-csv "$OUT/fig9_live.csv" --out-json "$OUT/fig9_live.json" --out-pdf "$OUT/fig9_live.pdf" \
     --wan-python "$WAN_PY" --wan-model-dir "$WAN_MODEL" --ltx-model-dir "$LTX_MODEL"
   ```

---

## 3. Generated Outputs Layout (`$OUT/`)

Running `bash ae/run_all_ae_live.sh` writes validated CSV/JSON summaries and paper-style PDF figures under `$OUT` (default `ae/outputs/h100_results/`):

| Paper Deliverable | Script | Generated Files under `$OUT/` |
|---|---|---|
| **Table I** | `ae/run_f401_suite.py` | `f401_suite/table1/table1_live.csv` |
| **Table II** | `ae/run_f401_suite.py` | `f401_suite/table2/table2_live.csv`, `f401_suite/table2/table2_live.json` |
| **Table III** | `ae/reproduce_table3_e2e.py` | `table3_live.csv`, `table3_live.json` |
| **Fig. 2** | `ae/reproduce_fig2_live.py` | `fig2/fig2_live.csv`, `fig2/fig2_live.pdf` |
| **Fig. 3** | `ae/run_f401_suite.py` | `f401_suite/fig3/fig3_roofline_live.json`, `f401_suite/fig3/fig3.pdf` |
| **Fig. 5** | `ae/reproduce_fig5_live.py` | `fig5/fig5_live.json`, `fig5/fig5_live.pdf` |
| **Fig. 9** | `ae/reproduce_fig9_e2e.py` | `fig9_live.csv`, `fig9_live.json`, `fig9_live.pdf` |
| **Fig. 11** | `ae/table2_anchor/replay.py`, `ae/summarize_fig11_native.py`, `ae/render_fig11_native.py` | `fig11/fig11_live.csv`, `fig11/fig11_live.pdf` |
| **Fig. 12** | `ae/run_f401_suite.py` | `f401_suite/fig12/fig12_live.json`, `f401_suite/fig12/fig12.pdf` |
| **Fig. 13** | `ae/run_f401_suite.py` | `f401_suite/fig13/fig13_live.csv`, `f401_suite/fig13/fig13.pdf` |
| **Fig. 14** | `ae/reproduce_fig14_live.py` | `fig14/fig14_live.csv`, `fig14/fig14_live.json`, `fig14/fig14_live.pdf` |
