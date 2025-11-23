#!/bin/bash

# Run full analysis pipeline for all models:
# 1) parse_trainer_log.py per model
# 2) plot_metrics.py per model
# 3) speedup_summary.py
# 4) merge_metrics.py
# 5) experiments_summary.py

set -euo pipefail

LOGS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${LOGS_ROOT%/logs}"

MODELS=(model1 model2 model3 model4 model5 model7 model8)

echo "[INFO] Logs root: ${LOGS_ROOT}"
echo "[INFO] Repo root: ${REPO_ROOT}"

# 1) Parse logs and generate metrics for each model
for m in "${MODELS[@]}"; do
  echo "[INFO] Parsing logs for ${m}"
  MODEL_DIR="${LOGS_ROOT}/${m}"
  python "${LOGS_ROOT}/parse_trainer_log.py" \
    "${MODEL_DIR}/trainer_log.jsonl" \
    "${MODEL_DIR}/metrics.csv" \
    --summary-json "${MODEL_DIR}/all_results.json" \
    --memory-log "${MODEL_DIR}/gpu_mem_${m}.log"

  echo "[INFO] Plotting metrics for ${m}"
  python "${LOGS_ROOT}/plot_metrics.py" \
    "${MODEL_DIR}/metrics.csv" \
    --summary-json "${MODEL_DIR}/metrics_summary.json" \
    --out-dir "${MODEL_DIR}/charts"
done

# 2) Compute speedup and parallel efficiency summary
echo "[INFO] Running speedup_summary.py"
python "${LOGS_ROOT}/speedup_summary.py" --logs-root "${LOGS_ROOT}"

# 3) Merge metrics across models
echo "[INFO] Running merge_metrics.py"
python "${LOGS_ROOT}/merge_metrics.py" --logs-root "${LOGS_ROOT}"

# 4) Build experiments summary table
echo "[INFO] Running experiments_summary.py"
python "${LOGS_ROOT}/experiments_summary.py" --logs-root "${LOGS_ROOT}" --output experiments_summary.csv

echo "[INFO] All analysis steps completed."
