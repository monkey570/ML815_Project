# `parse_trainer_log.py` – Metric Calculation Overview

This document explains how `logs/parse_trainer_log.py` computes per-step and run-level metrics from the training logs and memory logs.

## Inputs

Required:
- **`input_log`** (positional): JSONL training log (e.g. `trainer_log.jsonl`).

Optional:
- **`--summary-json`**: Path to `all_results.json` (HF / LLaMA-Factory summary).
- **`--memory-log`**: GPU memory usage log (ROCm SMI-style or nvidia-smi-style).
- **`--samples-per-step`**: Global samples per optimizer step (defaults to **32** if omitted).

Outputs:
- A **per-step CSV** (e.g. `metrics.csv`).
- An **aggregate JSON** (`*_summary.json`) with run-level stats and memory peaks.

---

## 1. Key Inference and Log Parsing

1. **Read JSONL log**:
   - Uses `read_jsonl(input_log)` to load all records from `trainer_log.jsonl`.

2. **Infer field names** from the first record via `infer_keys`:
   - Step: one of `step`, `steps`, `global_step`, `current_steps`.
   - Loss: one of `loss`, `train_loss`.
   - Elapsed time: one of `elapsed_time`, `elapsed`, `time_elapsed`.
   - Tokens: one of `tokens`, `tokens_processed`, `num_tokens`.
   - Samples per step: one of `batch_size`, `global_batch_size`, `samples_per_step`.
   - World size: one of `world_size`, `num_gpus`, `n_gpus`, `ngpu`.
   - Baseline throughput: one of `baseline_throughput`, `ddp_throughput`.
   - In-log memory: one of `max_memory_allocated`, `max_memory_reserved`, `gpu_memory_gb`, `memory_usage`.

3. **Read `all_results.json`** (if provided) with `read_trainer_summary` to get run-level metrics.

---

## 2. Per-step Metrics from `trainer_log.jsonl`

Per-step metrics are computed in `compute_per_step_metrics`.

For each log record, the script extracts and normalizes:

- `step_f`: numeric step index.
- `loss_f`: loss value at that step.
- `elapsed_s`: elapsed time in seconds (supports `H:MM:SS` or `M:SS` strings via `parse_hms_string`).
- `tokens_f`: tokens processed (if logged).
- `samples_per_step_f`: batch size per step, from log or `--samples-per-step` (default **32**).
- `memory_f`: any single numeric memory field from the training log (may later be overwritten by the external memory log alignment).

### Throughput

- **Steps per second**:
  - If `step_f` and `elapsed_s > 0`:
  - `throughput_steps_per_s = step_f / elapsed_s`.

- **Samples per second**:
  - If `tokens_f` and `elapsed_s > 0`:
    - `throughput_samples_per_s = tokens_f / elapsed_s`.
  - Else if `step_f`, `samples_per_step_f`, and `elapsed_s > 0`:
    - `throughput_samples_per_s = (step_f * samples_per_step_f) / elapsed_s`.

### Time-to-loss

- Maintains `first_time_per_loss`, keyed by rounded loss (4 decimal places).
- For each row with `loss_f` and `elapsed_s`:
  - If this rounded loss hasn’t been seen, store `elapsed_s` as its first occurrence.
  - `time_to_loss_seconds` is set to the stored first occurrence time.
- Interpreted as: **how long it took to first reach each loss level**.

### Statistical Efficiency (SE)

- The parser implements a **single-iteration** statistical efficiency window, corresponding to
  \( \mathrm{SE}(t, 1) = \frac{|\mathcal{L}(A_t) - \mathcal{L}(A_{t-1})|}{\text{samples\_per\_step}} \).
- Implementation details:
  - Tracks `prev_loss_f` across records.
  - Uses `samples_per_step_f` (from the log or `--samples-per-step`, default 32) as the number of data samples per iteration.
  - For each step \(t > 1\):
    - If `loss_f`, `prev_loss_f`, and `samples_per_step_f > 0` are all available:
      - `stat_eff_se_1 = abs(loss_f - prev_loss_f) / samples_per_step_f`.
    - For the first step (no previous loss), `stat_eff_se_1` is left empty / `null`.
- The resulting SE column is exported as **`stat_eff_se_1`** in `metrics.csv`.

### Speedup and Parallel Efficiency

- If the log has a `baseline_throughput` key, the first record’s value is used as `baseline_throughput`.
- If `world_size` is present, it is read from the first record as well.

For each row with `throughput_samples_per_s`:

- **Speedup**:
  - `speedup_vs_baseline = throughput_samples_per_s / baseline_throughput`.

- **Parallel efficiency** (if `world_size` is known):
  - `parallel_efficiency = speedup_vs_baseline / world_size`.

### Goodput

Goodput is defined in terms of statistical efficiency and throughput, rather than directly in terms of loss.

- **Definition**:
  - \( \text{goodput}(t) = \mathrm{SE}(t, 1) \times \text{throughput}(t) \).

- Implementation:
  - Uses the already-computed `stat_eff_se_1` per step.
  - **Step-based goodput**:
    - If `stat_eff_se_1` and `throughput_steps_per_s` are available:
      - `step_goodput = stat_eff_se_1 * throughput_steps_per_s`.
  - **Sample-based goodput**:
    - If `stat_eff_se_1` and `throughput_samples_per_s` are available:
      - `sample_goodput = stat_eff_se_1 * throughput_samples_per_s`.

These measure **empirical improvement per sample** (SE) scaled by how many steps or samples are processed per second (throughput).

### In-log Memory Metric

- Sets `memory_metric = memory_f` from whatever memory key was inferred.
- This value is later overwritten by the external GPU memory log alignment (see below) if `--memory-log` is provided.

### Tracking First/Last Step and Time

While iterating records, it also tracks:

- `first_step`, `last_step`.
- `first_time`, `last_time`.

These are used as fallbacks to estimate run-level throughput/runtime if not provided by `all_results.json`.

---

## 3. Run-level Aggregates from `all_results.json` and Fallbacks

After building per-step rows, the script constructs an `aggregates` dict:

1. **From `all_results.json` (if present)**:
   - `train_runtime_seconds = summary["train_runtime"]`.
   - `train_samples_per_second = summary["train_samples_per_second"]`.
   - `train_steps_per_second = summary["train_steps_per_second"]`.
   - `final_train_loss = summary["train_loss"]`.

2. **Fallback throughput/runtime estimation** (if `train_steps_per_second` is missing):
   - Uses `first_step`, `last_step`, `first_time`, `last_time`:
     - `total_steps = last_step - first_step`.
     - `total_time = last_time - first_time`.
     - If `total_time > 0`:
       - `train_steps_per_second = total_steps / total_time`.
       - `train_runtime_seconds = total_time`.

This ensures the `_summary.json` contains at least a coarse run-level throughput and runtime, even if the trainer did not log them explicitly.

---

## 4. GPU Memory Log Parsing and Alignment

### Parsing the Memory Log

`parse_memory_log` supports two formats:

1. **ROCm SMI-style logs**:
   - Timestamp lines such as:
     - `===== Sun Nov 23 08:32:25 UTC 2025 =====`.
   - Per-GPU memory lines such as:
     - `GPU[0]    : VRAM Total Used Memory (B): 48681037824`.

   Behavior:
   - Parses the datetime, normalizes all timestamps to **seconds since the first snapshot**.
   - For each snapshot:
     - Converts bytes → MiB per GPU.
     - Tracks `peak_by_gpu[gpu_id]` as the maximum used MiB per GPU.
     - Stores snapshot-average over GPUs as `avg_used_mib`.

2. **nvidia-smi-style CSV lines** (fallback):
   - Example: `0, 37671 MiB, 49140 MiB, 100 %`.
   - Parses GPU id and used MiB, and updates `peak_by_gpu`.

Returns a dict with:

- `memory_peak_per_gpu_mib`: peak MiB per GPU.
- `memory_peak_max_mib`: max peak over GPUs.
- `memory_peak_min_mib`: min peak over GPUs.
- `memory_peak_avg_mib`: average of per-GPU peaks.
- Optional `series`: list of `{ "timestamp": seconds_since_start, "avg_used_mib": float }` for ROCm logs.

### Time-aligning Memory to Training Steps

In `main`, after `rows` and `aggregates` are computed:

1. If `mem_stats` has a `series` and `rows` is non-empty:
   - Sorts `series` by `timestamp`.
   - Extracts two lists: `ts` (timestamps) and `vals` (`avg_used_mib`).

2. Defines a `nearest_memory(t)` helper:
   - For a given time `t`, finds the series entry with the closest timestamp in `ts` and returns its `avg_used_mib`.

3. For each row in `rows`:
   - Looks at `elapsed_seconds`.
   - If present, sets `row["memory_metric"] = nearest_memory(elapsed_seconds)`.

4. Removes the `series` key from `mem_stats` and merges the remaining peak statistics into `aggregates`.

Result:
- The per-step `memory_metric` column in the CSV becomes an aligned **average GPU memory usage (MiB)** per training step.
- The `_summary.json` keeps only peak memory statistics.

---

## 5. Writing Outputs

### CSV (`metrics.csv`)

- The output path is resolved with `resolve_output_path`:
  - If you pass a directory, it writes `metrics.csv` inside it.
  - If you pass a `.csv` file, that exact path is used.

- `write_csv`:
  - If there are no rows, writes an empty CSV with a basic header.
  - Otherwise, collects **all keys seen across rows** so conditional metrics are included.
  - Writes one row per training record with columns such as:
    - `step`, `loss`, `elapsed_seconds`.
    - `throughput_steps_per_s`, `throughput_samples_per_s`.
    - `time_to_loss_seconds`.
    - `speedup_vs_baseline`, `parallel_efficiency`.
    - `step_goodput`, `sample_goodput`.
    - `memory_metric` (aligned from memory log when provided).

### Summary JSON (`*_summary.json`)

- Same stem as the CSV, with `_summary.json` suffix.
- Contains:
  - Run-level metrics from `all_results.json` (or inferred fallback):
    - `train_runtime_seconds`, `train_samples_per_second`, `train_steps_per_second`, `final_train_loss`.
  - Memory peak statistics from the memory log:
    - `memory_peak_per_gpu_mib`, `memory_peak_max_mib`, `memory_peak_min_mib`, `memory_peak_avg_mib`.

---

## High-level Summary

`parse_trainer_log.py` fuses three sources:

1. **Per-step trainer log (`trainer_log.jsonl`)**
   - Provides step, loss, elapsed time, tokens, etc.
   - Used to compute per-step throughput, time-to-loss, goodput, and an initial memory metric.

2. **Run-level summary (`all_results.json`)**
   - Provides total runtime, throughput, and final loss.
   - Used to populate run-level aggregates or to validate approximations.

3. **GPU memory log (`gpu_mem_*.log`)**
   - Provides time-stamped, per-GPU memory usage.
   - Used to compute peak memory statistics and a time-aligned per-step `memory_metric`.

The result is:
- A detailed **per-step metrics CSV** for plotting and analysis.
- A compact **aggregate JSON summary** per run for high-level comparisons across experiments.
