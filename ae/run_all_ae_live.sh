#!/usr/bin/env bash
set -Eeuo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
export REPO
export N="${N:-$REPO/ae/outputs/fig11-native}"
export OUT="${OUT:-$REPO/ae/outputs/h100_results}"
export GPU_PY="${GPU_PY:-$REPO/ae/outputs/fa4-env/bin/python}"
export WAN_PY="${WAN_PY:-$REPO/ae/outputs/wan-env/bin/python}"
export WAN_MODEL="${WAN_MODEL:-$REPO/models/Wan2.1-D}"
export LTX_MODEL="${LTX_MODEL:-$REPO/models/LTX-2.3-D}"
export PATH="/usr/local/cuda/bin:$PATH"

mkdir -p "$OUT/logs" "$REPO/ae/outputs"

exec 9>"$REPO/ae/outputs/.gpu-ae.lock"
flock 9
echo "[$(date -u +%FT%TZ)] Acquired GPU lock. Starting self-contained WaveAlign AE pipeline."

# Materialize all instrumented runtime source trees upfront
"$GPU_PY" -u "$REPO/ae/runtime_sources.py" --kind all

# Stage 1: Capture & verify all 5 native Wan dumps (F161, F241, F321, F401, F481)
if ! grep -q '"frames": 481' "$OUT/logs/stageA_verify_5dumps.log" 2>/dev/null; then
  echo "[$(date -u +%FT%TZ)] === STAGE 1: Capturing & verifying 5 native Wan Q/K/V dumps ==="
  "$GPU_PY" -u "$REPO/ae/prepare_fig11.py" --dump 161 241 321 401 481 \
    --dump-to "$N" --wan-python "$WAN_PY" --model "$WAN_MODEL" \
    2>&1 | tee -a "$OUT/logs/stageA_dump_5dumps.log"
  "$GPU_PY" -u "$REPO/ae/prepare_fig11.py" --require-full-sweep \
    --native-dir "$N/F161/step16_layer24_positive" \
    --native-dir "$N/F241/step16_layer24_positive" \
    --native-dir "$N/F321/step16_layer24_positive" \
    --native-dir "$N/F401/step16_layer24_positive" \
    --native-dir "$N/F481/step16_layer24_positive" \
    | tee "$OUT/logs/stageA_verify_5dumps.log"
fi

# Stage 2: Run F401 unified suite (Table I, Fig. 3 Roofline, Fig. 12, Table II all 8 live, Fig. 13 all 24 live)
if [ ! -f "$OUT/f401_suite/fig13/fig13.pdf" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 2: Running F401 Suite (Table I, Fig. 3, Fig. 12, Table II, Fig. 13) ==="
  "$GPU_PY" -u "$REPO/ae/run_f401_suite.py" \
    --native-dir "$N/F401/step16_layer24_positive" \
    --out "$OUT/f401_suite" \
    2>&1 | tee -a "$OUT/logs/stageB_f401_suite.log"
fi

# Stage 3: Complete Fig. 11 full 80-bar matrix across all 5 lengths + validate all 80 rows
if [ ! -f "$OUT/fig11/fig11_live.pdf" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 3: Running Fig. 11 across 5 lengths & validating 80/80 bars ==="
  mkdir -p "$OUT/fig11" "$N/all-orders"
  for f in 161 241 321 401 481; do
    "$GPU_PY" -u "$REPO/ae/prepare_fig11_selectors.py" "$N/F$f/step16_layer24_positive"
    for fam in xattention minference sparge flexprefill; do
      target_json="$N/all-orders/F$f-$fam.json"
      if [ ! -f "$target_json" ]; then
        "$GPU_PY" -u "$REPO/ae/table2_anchor/replay.py" run \
          --family "$fam" --fig11-all \
          --native-dir "$N/F$f/step16_layer24_positive" \
          --samples 3 --output "$target_json" \
          2>&1 | tee "$N/all-orders/F$f-$fam.log"
      fi
    done
  done
  "$GPU_PY" -u "$REPO/ae/summarize_fig11_native.py" "$N" | tee "$OUT/fig11/validate_80_rows.log"
  cp "$N/all-orders/fig11_live.csv" "$OUT/fig11/fig11_live.csv"
  "$GPU_PY" -u "$REPO/ae/render_fig11_native.py" "$OUT/fig11/fig11_live.csv" "$OUT/fig11/fig11_live.pdf"
fi

# Stage 4: Run Fig. 14 live (4 native short/medium captures + §IV-E frozen policy tree + online adaptive guard;
# offline tree retraining is skipped by default unless AE_SKIP_CALIBRATION=0 is explicitly requested)
if [ ! -f "$OUT/fig14/fig14_live.pdf" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 4: Running Fig. 14 Live (Native Captures + Online Adaptive Guard) ==="
  FIG14_EXTRA_ARGS=()
  if [ "${AE_SKIP_CALIBRATION:-1}" != "1" ]; then
    FIG14_EXTRA_ARGS=(--retrain-tree --save-tree-profile)
  fi
  "$GPU_PY" -u "$REPO/ae/reproduce_fig14_live.py" \
    --out "$OUT/fig14" \
    --f401-dir "$N/F401/step16_layer24_positive" \
    --wan-python "$WAN_PY" \
    --model "$WAN_MODEL" \
    "${FIG14_EXTRA_ARGS[@]}" \
    2>&1 | tee -a "$OUT/logs/stageD_fig14.log"
fi

# Stage 5: Run Fig. 5 live (22-step Wan2.1 F401 trajectory + online 4-selector wave census at Steps 3, 13, 22)
if [ ! -f "$OUT/fig5/fig5_live.pdf" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 5: Running Fig. 5 Live (22-step Wan2.1 F401 Online Wave Census) ==="
  "$GPU_PY" -u "$REPO/ae/reproduce_fig5_live.py" \
    --out "$OUT/fig5" \
    --wan-python "$WAN_PY" \
    --model "$WAN_MODEL" \
    2>&1 | tee -a "$OUT/logs/stageE_fig5.log"
fi

# Stage 6: Run Fig. 2 live (LTX-2.3 5 native lengths + Wan2.1 4 native lengths + circular-KV dense + 4 selectors NCU)
if [ ! -f "$OUT/fig2/fig2_live.pdf" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 6: Running Fig. 2 Live (Native LTX-2.3 & Native Wan2.1 Upper-Bound Gap) ==="
  "$GPU_PY" -u "$REPO/ae/reproduce_fig2_live.py" \
    --out "$OUT/fig2" \
    --ltx-model "$LTX_MODEL" \
    --wan-model "$WAN_MODEL" \
    --wan-fig11-root "$N" \
    --wan-python "$WAN_PY" \
    2>&1 | tee -a "$OUT/logs/stageF_fig2.log"
fi

# Stage 7: Optional offline per-combination Adaptive Skip policy calibration (§IV-E; skipped by default, set AE_SKIP_CALIBRATION=0 to retrain)
if [ "${AE_SKIP_CALIBRATION:-1}" != "1" ] && [ ! -f "$OUT/adaptive_skip_calibration.json" ]; then
  echo "[$(date -u +%FT%TZ)] === STAGE 7: Calibrating 4 Per-Combination Adaptive Skip Profiles (§IV-E) ==="
  "$WAN_PY" -u "$REPO/ae/calibrate_adaptive_skip.py" \
    --steps 2 \
    --work-dir "$OUT/adaptive_calibration" \
    --out-json "$OUT/adaptive_skip_calibration.json" \
    --out-csv "$OUT/adaptive_skip_calibration.csv" \
    --wan-python "$WAN_PY" \
    --wan-model-dir "$WAN_MODEL" \
    --ltx-model-dir "$LTX_MODEL" \
    2>&1 | tee -a "$OUT/logs/stageG_adaptive_calibration.log"
  "$GPU_PY" -u "$REPO/ae/runtime_sources.py" --kind e2e_unified
fi

# Stage 8: Table III E2E video generation quality & bitwise equivalence
echo "[$(date -u +%FT%TZ)] === STAGE 8: Running Table III E2E Quality & Consistency (mode=${AE_E2E_MODE:-subset}) ==="
"$WAN_PY" -u "$REPO/ae/reproduce_table3_e2e.py" \
  --mode "${AE_E2E_MODE:-subset}" \
  --work-dir "$OUT/table3_e2e" \
  --out-csv "$OUT/table3_live.csv" \
  --out-json "$OUT/table3_live.json" \
  --wan-python "$WAN_PY" \
  --wan-model-dir "$WAN_MODEL" \
  --ltx-model-dir "$LTX_MODEL" \
  2>&1 | tee -a "$OUT/logs/stageH_table3_e2e.log"

# Stage 9: Fig. 9 E2E latency & speedup with live per-combination Adaptive Skip
echo "[$(date -u +%FT%TZ)] === STAGE 9: Running Fig. 9 E2E Latency & Speedup (mode=${AE_E2E_MODE:-subset}) ==="
"$GPU_PY" -u "$REPO/ae/reproduce_fig9_e2e.py" \
  --mode "${AE_E2E_MODE:-subset}" \
  --work-dir "$OUT/fig9_e2e" \
  --out-csv "$OUT/fig9_live.csv" \
  --out-json "$OUT/fig9_live.json" \
  --out-pdf "$OUT/fig9_live.pdf" \
  --wan-python "$WAN_PY" \
  --wan-model-dir "$WAN_MODEL" \
  --ltx-model-dir "$LTX_MODEL" \
  2>&1 | tee -a "$OUT/logs/stageI_fig9_e2e.log"

echo "[$(date -u +%FT%TZ)] === ALL 11 AE DELIVERABLES COMPLETED SUCCESSFULLY! ==="
