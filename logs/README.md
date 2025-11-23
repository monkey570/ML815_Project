# ML815 Distributed Training Experiment Files

This directory contains all configuration files, DeepSpeed settings, training scripts, and memory logs used in the ML815 project. The goal is to compare multiple distributed training strategies applied to the Qwen2.5-Coder-1.5B model using LLaMA-Factory, DeepSpeed, and optimized ROCm training on multi-GPU nodes.

---

## 1. File Types

### Training Configuration Files (`ml815_model*.yaml`)

Each YAML file defines a specific training experiment, including:

* Base model and data source
* Hyperparameters
* FlashAttention, Liger kernels, gradient checkpointing
* Optional DeepSpeed configuration
* Logging, checkpointing, and HuggingFace Hub metadata

Each `ml815_modelX.yaml` corresponds to one experimental training run.

---

### DeepSpeed Configuration Files (`ds_*.json`)

These JSON files describe the DeepSpeed engine settings used in different experiments.

| File                        | Description                                                   |
| --------------------------- | ------------------------------------------------------------- |
| `ds_z1_config.json`         | ZeRO-1 (optimizer state partitioning)                         |
| `ds_z2_config.json`         | ZeRO-2 (optimizer + gradient sharding)                        |
| `ds_z2_compress.json`       | ZeRO-2 with 8-bit gradient compression                        |
| `ds_z2_offload_config.json` | ZeRO-2 with CPU offloading of parameters and optimizer states |

These configurations significantly affect performance, memory overhead, and communication cost.

---

### Training Launch Scripts (`train_model*.sh`)

Each shell script activates the ROCm environment, sets multi-GPU distributed variables, launches LLaMA-Factory via `torchrun`, and logs GPU VRAM usage every five minutes.
The scripts map one-to-one with the corresponding YAML files.

---

### GPU Memory Logs (`gpu_mem_model*.log`)

These logs contain periodic VRAM readings from `rocm-smi`.
They are used to compare memory usage across training strategies.

---

## 2. Overview of the Eight Model Variants

Eight training runs were executed using different distributed training strategies and DeepSpeed optimizations.
Only six of these represent distinct methods; one is a baseline and one is redundant (ZeRO-0).

| Model       | Config File         | Technique                                | Notes                                                                      |
| ----------- | ------------------- | ---------------------------------------- | -------------------------------------------------------------------------- |
| **Model 1** | `ml815_model1.yaml` | Baseline Distributed Data Parallel (DDP) | Standard multi-GPU training without DeepSpeed.                             |
| **Model 2** | `ml815_model2.yaml` | ZeRO-1                                   | Partitions optimizer states across GPUs.                                   |
| **Model 3** | `ml815_model3.yaml` | ZeRO-2                                   | Partitions optimizer states and gradients.                                 |
| **Model 4** | `ml815_model4.yaml` | Overlap-DDP                              | Uses communication/computation overlap to reduce synchronization stalls.   |
| **Model 5** | `ml815_model5.yaml` | High Gradient Accumulation               | Simulates large batch sizes via gradient accumulation.                     |
| **Model 6** | `ml815_model6.yaml` | ZeRO-0                                   | Functionally identical to baseline DDP; not included in results.           |
| **Model 7** | `ml815_model7.yaml` | ZeRO-2 with Gradient Compression         | Quantizes gradients during communication to reduce bandwidth.              |
| **Model 8** | `ml815_model8.yaml` | ZeRO-2 with CPU Offloading               | Moves parameters and optimizer states to CPU RAM, reducing GPU VRAM usage. |

Only **six models** provide distinct methodological comparisons (Models 1, 2, 3, 4, 5, 7, and 8).

---

If you'd like, I can also generate the remaining sections (slides overview, diagram-ready descriptions of each method, or a more detailed methodology section) in the same clean public style.


## TL;DR: Which metrics come from which tool?
| Metric | LLaMA-Factory| Megatron-LM | Manual |
|--|- | --| -- |
Throughput |	✔ logs | ✔ logs	| —
Time-to-loss |	✔ logs | ✔ logs | combine timestamps
Memory usage |	via callbacks or nvidia-smi | printed | optional
Speedup	| —	| — | ✔ compute
Parallel efficiency	| — | — | ✔ compute
Statistical efficiency | —	| — | ✔ compute using losses
Goodput | — | — | ✔ compute from throughput × quality

## Summarizing exactly what to extract from trainer_log.jsonl
| Metric | Extracted from log? | Notes |
|--|--|--|
Loss vs Step | ✔ yes | used for statistical efficiency & convergence
Elapsed time | ✔ yes | used for time-to-loss & goodput
Throughput | ✔ indirectly | computed manually from timestamps
Speedup | ❌ derived | compute using throughput numbers
Parallel efficiency | ❌ derived | speedup / #GPUs
Statistical efficiency | ✔ derived	| steps-to-loss from logs
Goodput | ✔ derived | tokens/time from logs
Memory usage | ❌ NEEDS manual logging | nvidia-smi or torch

## Metrics derived by `parse_trainer_log.py`

The file `parse_trainer_log.py` returns:
- A CSV (metrics.csv) with both step-based and sample-based throughput and goodput columns.
- A summary JSON (metrics_summary.json) with run-level throughput, loss, and memory metrics.

The input files used are:
- `all_results.json`
- `memory_usage.txt`
- `trainer_log.jsonl`
- `README.md` (this is a model card found within each subfolder i.e. `ddp`, `zero`, `zero2`)

To run the file:
```
python logs\parse_trainer_log.py logs\ddp\trainer_log.jsonl logs/ddp/metrics.csv --summary-json logs/ddp/all_results.json --memory-log logs/ddp/memory_usage.txt
```

### Calculations Summary

- **Throughput (steps/second)**  
	- **Source:** `trainer_log.jsonl` (`current_steps`, `elapsed_time`).  
	- **Calculation:** For each record: parse `elapsed_time` into seconds → `elapsed_seconds`; then `throughput_steps_per_s = current_steps / elapsed_seconds`.  
	- **Assumptions:** None beyond correct timestamps.

- **Throughput (samples/second)**  
	- **Source:** primarily `trainer_log.jsonl` (`current_steps`, optional per-step `batch_size`/`global_batch_size`/`samples_per_step`); default/override from CLI arg `--samples-per-step` or default `32` (from training card `total_train_batch_size`).  
	- **Calculation (per step):** `samples_per_step =` (per-log field) or (CLI arg) or `32`; then `throughput_samples_per_s = (current_steps * samples_per_step) / elapsed_seconds`.  
	- **Assumptions:** Global batch per optimizer step is constant and equal to the configured/default `samples_per_step`.

- **Time-to-loss**  
	- **Source:** `trainer_log.jsonl` (`loss`, `elapsed_time`).  
	- **Calculation:** Convert `elapsed_time` to `elapsed_seconds`. For each distinct loss value (rounded to 4 decimals), record the first `elapsed_seconds` when it appears and store as `time_to_loss_seconds` per record.  
	- **Assumptions:** Monotonic progress in time; no assumption on monotonic loss.

- **Statistical efficiency (convergence behaviour)**  
	- **Source:** `trainer_log.jsonl` (`current_steps`, `loss`, `elapsed_time`).  
	- **Derived from:** loss vs step curve `loss(current_steps)` and time-to-loss values (`time_to_loss_seconds` for given loss thresholds).  
	- **Usage:** Compare how many steps or how much time are needed to reach specific loss levels across methods.  
	- **Assumptions:** Same loss definition and task across runs.

- **Goodput (step-based)**  
	- **Source:** `trainer_log.jsonl` (`current_steps`, `elapsed_time`, `loss`).  
	- **Calculation (per step):** use `throughput_steps_per_s` as above; then `step_goodput = throughput_steps_per_s / loss` (only if `loss > 0`).  
	- **Assumptions:** Lower loss = better quality; dividing by loss is a reasonable quality adjustment.

- **Goodput (sample-based)**  
	- **Source:** same as throughput (samples/sec) plus `loss`.  
	- **Calculation (per step):** `sample_goodput = throughput_samples_per_s / loss` (only if `loss > 0`).  
	- **Run-level:** from `all_results.json`, `run_sample_goodput = train_samples_per_second / train_loss`.  
	- **Assumptions:** Same as step-based goodput plus constant `samples_per_step`.

- **Run-level throughput and runtime**  
	- **Source:** preferred: `all_results.json` (`train_samples_per_second`, `train_steps_per_second`, `train_runtime`, `train_loss`); fallback: first/last (`current_steps`, `elapsed_time`) in `trainer_log.jsonl`.  
	- **Calculation:** from summary, direct copy of `train_samples_per_second`, `train_steps_per_second`, `train_runtime`, `train_loss`; fallback steps/sec ≈ `(last_step - first_step) / (last_time - first_time)` and `train_runtime_seconds ≈ last_time - first_time`.  
	- **Assumptions:** Summary JSON is authoritative when present; otherwise assume linear progress between first and last logged steps.

- **Speedup vs baseline**  
	- **Source:** `trainer_log.jsonl` (if it contains a baseline throughput field like `baseline_throughput` or `ddp_throughput`, plus optional world size).  
	- **Calculation (per step when possible):** `speedup_vs_baseline = throughput_samples_per_s / baseline_throughput`.  
	- **Assumptions:** Baseline throughput is measured under comparable conditions (same task/model/batch).

- **Parallel efficiency**  
	- **Source:** same as speedup plus `world_size` (e.g., `num_gpus`).  
	- **Calculation:** `parallel_efficiency = speedup_vs_baseline / world_size`.  
	- **Assumptions:** World size reflects total GPUs used; baseline is single-GPU or another agreed reference.

- **Memory usage (peak GPU memory)**  
	- **Source:** `memory_usage.txt`-style log (nvidia-smi output).  
	- **Calculation:** for each line like `gpu_id, used MiB, total MiB, percent`, track the maximum `used MiB` per GPU across all timestamps; report `memory_peak_per_gpu_mib` (GPU → peak MiB), plus `memory_peak_max_mib`, `memory_peak_min_mib`, and `memory_peak_avg_mib`.  
	- **Assumptions:** Memory log covers the full duration of the run; maximum over samples approximates peak memory.


## Charts

Use the script `plot_metrics.py`.

- Inputs:
  - `metrics_csv`: path to `metrics.csv` (from `parse_trainer_log.py`).
  - `--summary-json`: optional path to `metrics_summary.json` (defaults to a file with that name next to the CSV).
  - `--out-dir`: optional output directory (defaults to charts/ next to the CSV).
- From `metrics.csv` it plots (only if the needed columns exist):
  - `loss` vs `step`.
  - `loss` vs `elapsed_seconds`.
  - `throughput_steps_per_s` vs `step`.
  - `throughput_samples_per_s` vs `step`.
  - `step_goodput` vs `step`.
  - `sample_goodput` vs `step`.
  - `time_to_loss_seconds` vs `loss` (scatter, using only rows where it’s defined).
  - `memory_metric` vs `step` (if available).
- From `metrics_summary.json` it creates bar charts for:
  - Run-level throughput: train_samples_per_second, `train_steps_per_second`.
  - Runtime and final loss: `train_runtime_seconds`, `final_train_loss`.
  - Peak memory: `memory_peak_max_mib`, `memory_peak_min_mib`, `memory_peak_avg_mib` (if present).
  - All charts are saved as PNGs in the chosen output directory.

Dependencies: You’ll need pandas, matplotlib, and seaborn installed in the environment where you run this:

```
python logs\plot_metrics.py logs\ddp\metrics.csv --summary-json logs\ddp\metrics_summary.json --out-dir logs\ddp\charts
```