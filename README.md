ML815 Project – Megatron-DeepSpeed Distributed Training
=======================================================

## 1. Project Overview

This repository contains the code and artefacts for the **ML815 course project**. The goal is to **train and evaluate a large language model (LLM) using Megatron-DeepSpeed**, and to **compare three distributed data‑parallel training methods on 2 GPUs across 2 nodes**:

1. **Data Parallelism (ZeRO stage 0)** – PyTorch DDP baseline; full copy of weights, gradients, and optimizer states on each GPU.
2. **ZeRO‑1** – Shards optimizer states across GPUs; weights and gradients remain replicated.
3. **ZeRO‑2** – Shards optimizer states and gradients across GPUs; weights remain replicated.

The project focuses on understanding **performance, memory, and convergence trade‑offs** between these methods in a realistic HPC setting, using the provided dataset and the Megatron‑DeepSpeed codebase.

For grading and formal instructions, see the PDF files in `docs/`.

---

## 2. Objectives and Research Questions

### 2.1 Main Objectives

- Implement and run **three distributed training configurations** (DP / ZeRO‑1 / ZeRO‑2) on the cluster.
- Measure and compare **throughput, statistical efficiency, goodput, memory usage**, and **communication overhead** across the three methods.
- Train a GPT‑style LLM using **Megatron-DeepSpeed** on the provided dataset.
- Produce a **reproducible experimental pipeline** (data preprocessing → training → metrics extraction → comparison).

### 2.2 Key Research Questions

- For a fixed model and batch size, how much **GPU memory** is required per method?
- How does **throughput (samples/second)** differ across DP, ZeRO‑1, and ZeRO‑2?
- How quickly does each method **converge** (loss trajectory, final loss, and any downstream metrics)?
- What is the **goodput** of each method when combining throughput and convergence quality?
- What additional **communication overhead** is introduced by ZeRO‑1 and ZeRO‑2 compared to baseline DP?
- Which method is most suitable for this task and hardware under the ML815 project constraints?

---

## 3. Repository Structure

High‑level layout (omitting some subfolders for brevity):

```text
.
├── .github/
│   └── copilot-instructions.md    # Repo‑level guidance and project spec for tools
├── data/                          # Provided dataset (CSV + metadata)
├── docs/                          # Project instructions, grading rubric, slides
├── Megatron-DeepSpeed/            # Upstream Megatron-DeepSpeed framework
├── ML815_Labs/                    # Course lab materials (reference only)
├── model/                         # Saved model checkpoints (not tracked on GitHub)
├── report/                        # Final project report(s)
└── src/                           # Project source code (see below)
```

### 3.1 Expected `src/` Layout

All new code should live under `src/` in the following structure.

```text
src/
├── data_preprocessing/
│   ├── csv_to_json.py
│   ├── create_indexed_dataset.py
│   └── vocab_utils.py
│
├── training/
│   ├── train_dp.sh
│   ├── train_zero1.sh
│   ├── train_zero2.sh
│   ├── ds_config_dp.json
│   ├── ds_config_zero1.json
│   ├── ds_config_zero2.json
│   └── hostfile_template.txt
│
├── evaluation/
│   ├── extract_metrics.py
│   ├── calculate_throughput.py
│   ├── analyze_memory.py
│   └── compare_methods.py
│
├── models/
│   ├── network_classifier.py
│   └── model_config.py
│
├── utils/
│   ├── logging_utils.py
│   ├── checkpoint_utils.py
│   └── cluster_utils.py
│
└── experiments/
		├── experiment_runner.py
		└── results_aggregation.py
```

This is the **target** structure; some files may be added progressively as the project is implemented.

---

## 4. Dataset and Preprocessing

### 4.1 Raw Data

The `data/` directory contains the provided training and test splits and metadata, for example:

```text
data/
├── metadata.json
├── X_train.csv
├── y_train.csv
├── X_test.csv
└── y_test.csv
```

`metadata.json` describes the dataset (feature count, label mapping, etc.).

### 4.2 Preprocessing Pipeline

Megatron-DeepSpeed expects data in a particular **indexed binary format**. The preprocessing pipeline will:

1. **Convert CSV to JSON‑lines**
	 - Script: `src/data_preprocessing/csv_to_json.py`.
	 - Input: `X_train.csv`, `y_train.csv` (and similarly for test/val if needed).
	 - Output: `data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl` (one JSON object per line).

2. **Create Megatron indexed datasets**
	 - Script: `src/data_preprocessing/create_indexed_dataset.py` (wrapper around `Megatron-DeepSpeed/tools/preprocess_data.py`).
	 - Input: JSONL files + tokenizer/vocab settings.
	 - Output (example names):
		 - `data/network_traffic_text_document.bin`
		 - `data/network_traffic_text_document.idx`

3. **Configure data paths for training**
	 - The training scripts (see Section 6) should point Megatron to the generated indexed datasets via `--data-path` and other required flags, following the patterns in the ML815 lab examples.

---

## 5. Metrics to Track and Report

All three methods (DP / ZeRO‑1 / ZeRO‑2) must produce logs that allow automatic computation of the following metrics. Log parsing is handled by scripts in `src/evaluation/`.

### 5.1 Throughput

- **Definition**: Number of training samples processed per second.
- **Source**: Per‑iteration timing logs from Megatron‑DeepSpeed.
- **Requirements**:
	- Run training with `--log-interval 1` and `--timing-log-level 2`.
	- Ignore iteration 0/1 as warm‑up.
- **Computation** (for iteration *i*):

	- Let `T_i` = elapsed time per iteration in seconds.
	- Let `B_global` = global batch size (total samples per iteration across all GPUs).
	- Then **throughput** at iteration *i* is:

		```text
		throughput_i = B_global / T_i   # samples / second
		```

Scripts in `src/evaluation/calculate_throughput.py` should compute per‑iteration throughput and summary statistics (mean, std, percentiles).

### 5.2 Statistical Efficiency

- **Definition**: How effectively each method converts gradient steps into progress toward convergence.
- **Source**: Loss values printed per iteration (and any available validation metrics).
- **To capture**:
	- Loss vs. iteration curves for all three methods.
	- Final loss at a fixed iteration budget (e.g., 800 iterations) for fair comparison.
	- Any task‑specific metrics (accuracy, F1, etc.) if implemented.

Scripts in `src/evaluation/extract_metrics.py` should parse loss values from logs and output per‑iteration metrics and summaries.

### 5.3 Goodput

- **Intuition**: Not all throughput is equally useful—if a method trains many samples per second but converges poorly, its *effective* progress is low. Goodput combines both.
- **Definition (project‑specific)**: A derived quantity defined in code (e.g., throughput multiplied by a normalized improvement in loss or accuracy over a baseline).
- **Implementation**:
	- Define a consistent formula in `src/evaluation/compare_methods.py` and document it in the report.
	- Apply the same definition to all methods for apples‑to‑apples comparison.

### 5.4 Memory Consumption

- **Definition**: Peak GPU memory usage per GPU during training.
- **Expectations**:
	- DP (ZeRO‑0) uses the most memory.
	- ZeRO‑1 reduces optimizer memory footprint.
	- ZeRO‑2 further reduces gradient memory usage.
- **Collection**:
	- Preferably read from framework logs if available (e.g., lines reporting reserved/allocated memory).
	- Optionally sample `nvidia-smi` output during training.
- **Analysis**:
	- Implement parsing and summarisation in `src/evaluation/analyze_memory.py`.

### 5.5 Communication Overhead

- **Definition**: Time spent in communication (e.g., all‑reduce, parameter sharding) per iteration.
- **Source**: `--wall_clock_breakdown` logs from DeepSpeed/Megatron.
- **To capture**:
	- Breakdown of total iteration time into forward, backward, and communication segments.
	- Change in communication time from DP → ZeRO‑1 → ZeRO‑2.

The `extract_metrics.py` and `compare_methods.py` scripts should aggregate this information and output tables suitable for inclusion in the report.

---

## 6. Training Configurations and Scripts

### 6.1 Shared Hyperparameters (Typical Example)

The exact hyperparameters may be tuned, but a typical configuration (mirroring the labs) might include:

- Model:
	- `--num-layers 12`
	- `--hidden-size 512`
	- `--num-attention-heads 8`
	- `--seq-length 2048`
	- `--max-position-embeddings 2048`

- Optimisation:
	- `--lr 6.0e-5`, `--min-lr 6.0e-6`
	- `--lr-decay-style cosine`, `--lr-warmup-fraction 0.01`
	- `--adam-beta1 0.9`, `--adam-beta2 0.95`, `--weight-decay 0.1`
	- `--clip-grad 1.0`

- Batching:
	- `--micro-batch-size` = 2 (per GPU)
	- `--global-batch-size` = 40 (total)

- Precision and memory:
	- `--fp16`
	- `--checkpoint-activations`
	- `--deepspeed-activation-checkpointing`

- Logging and analysis:
	- `--log-interval 1`
	- `--timing-log-level 2`
	- `--wall_clock_breakdown`

These flags are passed to `Megatron-DeepSpeed/pretrain_gpt.py` via the training scripts.

### 6.2 Training Scripts in `src/training/`

Each of the following scripts will be a **shell script** that you run from the master node inside an `salloc` session. All scripts should:

- Activate the `megatron` conda environment.
- Set required environment variables (e.g., `PYTHONPATH`, `CUDA_DEVICE_MAX_CONNECTIONS`, `NCCL_DEBUG`).
- Generate or read a hostfile with the master and worker node names.
- Launch `deepspeed` with `--num_nodes 2`, `--num_gpus 1`, and appropriate `--node_rank`.
- Point to the correct DeepSpeed config JSON.
- Set output directories (e.g., under `output/dp/`, `output/zero1/`, `output/zero2/`).

#### 6.2.1 `train_dp.sh`

Runs the **baseline data parallel (ZeRO‑0)** configuration:

- DeepSpeed config: `ds_config_dp.json` with `"zero_optimization": { "stage": 0 }`.
- ZeRO stage: 0 (standard DDP‑style behaviour).

#### 6.2.2 `train_zero1.sh`

Runs **ZeRO‑1**:

- DeepSpeed config: `ds_config_zero1.json` with `"zero_optimization": { "stage": 1 }`.
- Optimizer states sharded across both GPUs.

#### 6.2.3 `train_zero2.sh`

Runs **ZeRO‑2**:

- DeepSpeed config: `ds_config_zero2.json` with `"zero_optimization": { "stage": 2 }`.
- Optimizer states and gradients sharded across GPUs.

Refer closely to the `run_deepspeed_example.sh` and related scripts in `ML815_Labs/Week07` and `Week08` when writing these files.

---

## 7. Cluster Usage (Two Nodes via `salloc`)

The typical workflow on the ML815 cluster is:

1. **Master node allocation**

	 ```bash
	 ssh kadri.mufti@login-student-lab.mbzu.ae
	 salloc -N1 -n12 --mem=24G -w ws-l4-001
	 ```

2. **Worker node allocation (in a second terminal)**

	 ```bash
	 ssh kadri.mufti@login-student-lab.mbzu.ae
	 salloc -N1 -n12 --mem=24G -w ws-l4-002
	 ```

3. **On both nodes**

	 ```bash
	 conda activate megatron
	 cd /path/to/ML815_Project
	 ```

4. **Launch the experiment**

	 - On the **master node**, run one of:

		 ```bash
		 bash src/training/train_dp.sh
		 bash src/training/train_zero1.sh
		 bash src/training/train_zero2.sh
		 ```

	 - On the **worker node**, follow the instructions encoded in the script (often a second `deepspeed` launch with `--node_rank 1` or a passive role depending on configuration), mirroring the patterns from the Week07/Week08 lab scripts.

The exact node names (`ws-l4-001`, `ws-l4-002`, etc.) may change; the hostfile and scripts should be written so that they can be parameterised easily.

---

## 8. Automated Log Parsing and Evaluation

The `src/evaluation/` package is responsible for **automated log parsing** and **metric computation**. A typical flow is:

1. Run the three training scripts to produce log files under `output/`.
2. Use `extract_metrics.py` to parse raw logs into structured per‑iteration data (loss, timing, memory, communication breakdown).
3. Use `calculate_throughput.py` to compute throughput statistics.
4. Use `analyze_memory.py` to summarise GPU memory usage.
5. Use `compare_methods.py` to join the results and generate tables/plots (e.g., saved in `report/` or `output/plots/`).

The final written report should include these tables/plots and discuss the trade‑offs between DP, ZeRO‑1, and ZeRO‑2.

---

## 9. Environment Setup (Summary)

The course environment provides a ready‑made conda environment named `megatron`.

```bash
conda activate megatron
```

This environment includes (see the ML815 lab guides for exact versions):

- Python (via Miniconda3)
- PyTorch with CUDA support
- DeepSpeed (with ZeRO)
- Megatron-DeepSpeed dependencies (Apex, FlashAttention, etc.)

You may still need to set environment variables before training, as shown in the lab `run_deepspeed_example.sh` scripts (e.g., `PYTHONPATH`, `CUDA_DEVICE_MAX_CONNECTIONS`, `NCCL_DEBUG`).

---

## 10. Deliverables Checklist

For the ML815 project, ensure the following are completed:

- [ ] Data preprocessing scripts implemented and tested (`src/data_preprocessing/`).
- [ ] DeepSpeed configs for DP, ZeRO‑1, ZeRO‑2 in `src/training/`.
- [ ] Training scripts for DP, ZeRO‑1, ZeRO‑2 implemented and tested on the cluster.
- [ ] At least one full run for each method (DP / ZeRO‑1 / ZeRO‑2) with consistent hyperparameters and iteration budget.
- [ ] Logs collected and stored under `output/` (or similar).
- [ ] Automated log parsing scripts implemented and validated (`src/evaluation/`).
- [ ] Throughput, statistical efficiency, goodput, memory usage, and communication overhead computed for each method.
- [ ] Comparison figures/tables generated and saved.
- [ ] Final report in `report/` summarising methodology, results, and conclusions.

This `README.md` is intended to serve as a practical guide for working with the repository and as a high‑level specification of what needs to be implemented and measured for the ML815 project.

