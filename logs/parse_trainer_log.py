import argparse
import csv
import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple


LIKELY_STEP_KEYS = ["step", "steps", "global_step", "current_steps"]
LIKELY_TOTAL_STEPS_KEYS = ["total_steps", "max_steps"]
LIKELY_LOSS_KEYS = ["loss", "train_loss"]
LIKELY_LR_KEYS = ["lr", "learning_rate"]
LIKELY_ELAPSED_KEYS = ["elapsed_time", "elapsed", "time_elapsed"]
LIKELY_REMAINING_KEYS = ["remaining_time", "eta"]
LIKELY_TOKENS_KEYS = ["tokens", "tokens_processed", "num_tokens"]
LIKELY_SAMPLES_PER_STEP_KEYS = ["batch_size", "global_batch_size", "samples_per_step"]
LIKELY_WORLD_SIZE_KEYS = ["world_size", "num_gpus", "n_gpus", "ngpu"]
LIKELY_BASELINE_THROUGHPUT_KEYS = ["baseline_throughput", "ddp_throughput"]
LIKELY_MEMORY_KEYS = [
    "max_memory_allocated",
    "max_memory_reserved",
    "gpu_memory_gb",
    "memory_usage",
]


def parse_hms_string(value: str) -> Optional[float]:
    """Parse a H:MM:SS or M:SS style string into seconds."""
    try:
        # Support H:MM:SS or M:SS
        parts = value.split(":")
        parts = [int(p) for p in parts]
        if len(parts) == 3:
            td = timedelta(hours=parts[0], minutes=parts[1], seconds=parts[2])
        elif len(parts) == 2:
            td = timedelta(minutes=parts[0], seconds=parts[1])
        else:
            # Fall back: maybe it's seconds as a number
            return float(value)
        return td.total_seconds()
    except Exception:
        return None


def first_key(d: Dict[str, Any], candidates: List[str]) -> Optional[str]:
    for k in candidates:
        if k in d:
            return k
    return None


def infer_keys(sample: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Infer which keys are present in this log format."""
    return {
        "step": first_key(sample, LIKELY_STEP_KEYS),
        "total_steps": first_key(sample, LIKELY_TOTAL_STEPS_KEYS),
        "loss": first_key(sample, LIKELY_LOSS_KEYS),
        "lr": first_key(sample, LIKELY_LR_KEYS),
        "elapsed": first_key(sample, LIKELY_ELAPSED_KEYS),
        "remaining": first_key(sample, LIKELY_REMAINING_KEYS),
        "tokens": first_key(sample, LIKELY_TOKENS_KEYS),
        "samples_per_step": first_key(sample, LIKELY_SAMPLES_PER_STEP_KEYS),
        "world_size": first_key(sample, LIKELY_WORLD_SIZE_KEYS),
        "baseline_throughput": first_key(sample, LIKELY_BASELINE_THROUGHPUT_KEYS),
        "memory": first_key(sample, LIKELY_MEMORY_KEYS),
    }


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip malformed lines
                continue
    return records


def read_trainer_summary(path: Optional[str]) -> Dict[str, Any]:
    """Read an optional all_results.json summary from Hugging Face / LLaMA-Factory."""
    if not path:
        return {}
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def parse_memory_log(path: Optional[str]) -> Dict[str, Any]:
    """Parse a GPU memory usage log for peak stats and time series.

    Supports two formats:
    1) Old nvidia-smi-style CSV lines per sample:
         "0, 37671 MiB, 49140 MiB, 100 %"
    2) New ROCm SMI-style text blocks, e.g.:
         "===== Sun Nov 23 08:32:25 UTC 2025 =====" followed by
         "GPU[0]\t\t: VRAM Total Used Memory (B): 48681037824" lines.

    Returns a dict with peak stats and an optional "series" list of
    {"timestamp": float seconds_since_start, "avg_used_mib": float}.
    """
    if not path or not os.path.isfile(path):
        return {}

    peak_by_gpu: Dict[int, int] = {}
    series: List[Dict[str, float]] = []

    # For ROCm format we track per-snapshot used MiB per GPU and a timestamp.
    current_timestamp: Optional[float] = None
    first_abs_time: Optional[datetime] = None
    snapshot_used_mib: Dict[int, int] = {}

    def flush_snapshot() -> None:
        nonlocal snapshot_used_mib, current_timestamp
        if current_timestamp is None or not snapshot_used_mib:
            snapshot_used_mib = {}
            return
        # Average across GPUs for a single scalar memory metric per snapshot
        avg = sum(snapshot_used_mib.values()) / len(snapshot_used_mib)
        series.append({"timestamp": current_timestamp, "avg_used_mib": avg})
        snapshot_used_mib = {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n")
                stripped = line.strip()

                if not stripped:
                    continue

                # --- ROCm timestamp line ---
                # Example: "===== Sun Nov 23 08:32:25 UTC 2025 ====="
                if stripped.startswith("=====") and "UTC" in stripped:
                    # When we hit a new timestamp, flush previous snapshot
                    flush_snapshot()
                    try:
                        # Extract the datetime substring between the first and last '='
                        # e.g. " Sun Nov 23 08:32:25 UTC 2025 "
                        inner = stripped.strip("=").strip()
                        # Parse ignoring the leading day name if present
                        # Format: "Sun Nov 23 08:32:25 UTC 2025"
                        dt = datetime.strptime(inner, "%a %b %d %H:%M:%S UTC %Y")
                        if first_abs_time is None:
                            first_abs_time = dt
                            current_timestamp = 0.0
                        else:
                            assert first_abs_time is not None
                            current_timestamp = (dt - first_abs_time).total_seconds()
                    except Exception:
                        # If parsing fails, we skip timestamp but keep scanning
                        current_timestamp = None
                    continue

                # --- ROCm SMI-style memory line ---
                if stripped.startswith("GPU[") and "VRAM Total Used Memory" in stripped:
                    try:
                        id_start = stripped.find("[") + 1
                        id_end = stripped.find("]", id_start)
                        gpu_id = int(stripped[id_start:id_end])

                        last_colon = stripped.rfind(":")
                        value_str = stripped[last_colon + 1 :].strip()
                        used_bytes = int(value_str)
                        used_mib = used_bytes // (1024 * 1024)
                    except Exception:
                        continue

                    prev = peak_by_gpu.get(gpu_id, 0)
                    if used_mib > prev:
                        peak_by_gpu[gpu_id] = used_mib

                    snapshot_used_mib[gpu_id] = used_mib
                    continue

                # --- Fallback: old comma-separated nvidia-smi-style line ---
                if stripped.startswith("-") or stripped.startswith("("):
                    # Skip separators and shell prompts
                    continue

                parts = [p.strip() for p in stripped.split(",")]
                if len(parts) < 3:
                    continue
                try:
                    gpu_id = int(parts[0])
                    used_str = parts[1].split()[0]
                    used_mib = int(used_str)
                except Exception:
                    continue

                prev = peak_by_gpu.get(gpu_id, 0)
                if used_mib > prev:
                    peak_by_gpu[gpu_id] = used_mib
    except Exception:
        return {}

    # Flush last snapshot (if any)
    flush_snapshot()

    if not peak_by_gpu:
        return {}

    peak_values = list(peak_by_gpu.values())
    peak_max = max(peak_values)
    peak_min = min(peak_values)
    peak_avg = sum(peak_values) / len(peak_values)

    result: Dict[str, Any] = {
        "memory_peak_per_gpu_mib": peak_by_gpu,
        "memory_peak_max_mib": peak_max,
        "memory_peak_min_mib": peak_min,
        "memory_peak_avg_mib": peak_avg,
    }

    if series:
        result["series"] = series

    return result


def compute_per_step_metrics(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
    default_samples_per_step: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not records:
        return [], {}

    keymap = infer_keys(records[0])

    step_k = keymap["step"]
    total_steps_k = keymap["total_steps"]
    loss_k = keymap["loss"]
    elapsed_k = keymap["elapsed"]
    tokens_k = keymap["tokens"]
    samples_per_step_k = keymap["samples_per_step"]
    world_size_k = keymap["world_size"]
    baseline_tp_k = keymap["baseline_throughput"]
    memory_k = keymap["memory"]

    # Derived global constants (if any)
    world_size: Optional[float] = None
    baseline_throughput: Optional[float] = None

    if world_size_k is not None:
        try:
            val = records[0].get(world_size_k)
            if val is None:
                world_size = None
            else:
                world_size = float(val)
        except (TypeError, ValueError):
            world_size = None

    if baseline_tp_k is not None:
        try:
            val = records[0].get(baseline_tp_k)
            if val is None:
                baseline_throughput = None
            else:
                baseline_throughput = float(val)
        except (TypeError, ValueError):
            baseline_throughput = None

    # If we don't have elapsed time and some notion of work per step, throughput and timing metrics
    # cannot be computed, but we still emit per-step rows with whatever is available.

    rows: List[Dict[str, Any]] = []

    # For time-to-loss we want a global reference of first occurrence
    first_time_per_loss: Dict[float, float] = {}

    first_step: Optional[float] = None
    last_step: Optional[float] = None
    first_time: Optional[float] = None
    last_time: Optional[float] = None

    prev_loss_f: Optional[float] = None
    prev_step_f: Optional[float] = None

    for rec in records:
        row: Dict[str, Any] = {}

        # Basic fields
        step = rec.get(step_k) if step_k is not None else None
        loss = rec.get(loss_k) if loss_k is not None else None
        elapsed_raw = rec.get(elapsed_k) if elapsed_k is not None else None
        tokens = rec.get(tokens_k) if tokens_k is not None else None
        samples_per_step = rec.get(samples_per_step_k) if samples_per_step_k is not None else None
        memory = rec.get(memory_k) if memory_k is not None else None

        # Normalize types
        try:
            step_f = float(step) if step is not None else None
        except (TypeError, ValueError):
            step_f = None

        try:
            loss_f = float(loss) if loss is not None else None
        except (TypeError, ValueError):
            loss_f = None

        elapsed_s: Optional[float] = None
        if isinstance(elapsed_raw, (int, float)):
            elapsed_s = float(elapsed_raw)
        elif isinstance(elapsed_raw, str):
            elapsed_s = parse_hms_string(elapsed_raw)

        try:
            tokens_f = float(tokens) if tokens is not None else None
        except (TypeError, ValueError):
            tokens_f = None

        try:
            samples_per_step_f = float(samples_per_step) if samples_per_step is not None else None
        except (TypeError, ValueError):
            samples_per_step_f = None

        # If log doesn't specify samples_per_step, fall back to default (e.g., total_train_batch_size)
        if samples_per_step_f is None and default_samples_per_step is not None:
            samples_per_step_f = default_samples_per_step

        try:
            memory_f = float(memory) if memory is not None else None
        except (TypeError, ValueError):
            memory_f = None

        row["step"] = step_f
        row["loss"] = loss_f
        row["elapsed_seconds"] = elapsed_s

        # Track global first/last for aggregate time-to-loss and throughput over run
        if step_f is not None and elapsed_s is not None:
            if first_step is None or step_f < first_step:
                first_step = step_f
                first_time = elapsed_s
            if last_step is None or step_f > last_step:
                last_step = step_f
                last_time = elapsed_s

        # --- Throughput (steps/second and samples/second) ---
        throughput_steps: Optional[float] = None
        throughput_samples: Optional[float] = None
        if elapsed_s is not None and step_f is not None and elapsed_s > 0:
            throughput_steps = step_f / elapsed_s

        # Prefer direct tokens if available, otherwise use samples_per_step if provided
        if elapsed_s is not None and elapsed_s > 0:
            if tokens_f is not None:
                throughput_samples = tokens_f / elapsed_s
            elif step_f is not None and samples_per_step_f is not None:
                throughput_samples = (step_f * samples_per_step_f) / elapsed_s

        row["throughput_steps_per_s"] = throughput_steps
        row["throughput_samples_per_s"] = throughput_samples

        # --- Time-to-loss ---
        # Time-to-loss: first elapsed_seconds at or below a given loss value.
        time_to_loss: Optional[float] = None
        if loss_f is not None and elapsed_s is not None:
            # Record first time we see this (rounded) loss level
            key_loss = round(loss_f, 4)
            if key_loss not in first_time_per_loss:
                first_time_per_loss[key_loss] = elapsed_s
            time_to_loss = first_time_per_loss[key_loss]
        row["time_to_loss_seconds"] = time_to_loss

        # --- Statistical efficiency SE(t, 1) ---
        # SE(t, 1) = |L(A_t) - L(A_{t-1})| / (1 * samples_per_step)
        # Approximated here using samples_per_step_f (global samples per iteration).
        se_1: Optional[float] = None
        if (
            loss_f is not None
            and prev_loss_f is not None
            and samples_per_step_f is not None
            and samples_per_step_f > 0
        ):
            se_1 = abs(loss_f - prev_loss_f) / samples_per_step_f
        row["stat_eff_se_1"] = se_1

        prev_loss_f = loss_f
        prev_step_f = step_f

        # --- Speedup and parallel efficiency ---
        speedup: Optional[float] = None
        parallel_eff: Optional[float] = None

        if (
            throughput_samples is not None
            and baseline_throughput is not None
            and baseline_throughput > 0
        ):
            speedup = throughput_samples / baseline_throughput
            if world_size is not None and world_size > 0:
                parallel_eff = speedup / world_size
        row["speedup_vs_baseline"] = speedup
        row["parallel_efficiency"] = parallel_eff

        # --- Goodput ---
        # Redefine goodput as statistical efficiency SE(t,1) multiplied by throughput.
        # That is, how much loss change per sample, scaled by throughput.
        step_goodput: Optional[float] = None
        sample_goodput: Optional[float] = None
        se_1_val = row.get("stat_eff_se_1")
        if se_1_val is not None:
            if throughput_steps is not None:
                step_goodput = se_1_val * throughput_steps
            if throughput_samples is not None:
                sample_goodput = se_1_val * throughput_samples
        row["step_goodput"] = step_goodput
        row["sample_goodput"] = sample_goodput

        # --- Memory usage (if present) ---
        row["memory_metric"] = memory_f

        rows.append(row)

    # Aggregate metrics over the whole run
    aggregates: Dict[str, Any] = {}

    # Use summary from all_results.json when available
    if summary:
        if "train_runtime" in summary:
            aggregates["train_runtime_seconds"] = summary["train_runtime"]
        if "train_samples_per_second" in summary:
            aggregates["train_samples_per_second"] = summary["train_samples_per_second"]
        if "train_steps_per_second" in summary:
            aggregates["train_steps_per_second"] = summary["train_steps_per_second"]
        if "train_loss" in summary:
            aggregates["final_train_loss"] = summary["train_loss"]

    # If no explicit throughput in summary, approximate from first/last records
    if "train_steps_per_second" not in aggregates:
        if first_step is not None and last_step is not None and first_time is not None and last_time is not None:
            total_steps = last_step - first_step
            total_time = last_time - first_time
            if total_time > 0:
                aggregates["train_steps_per_second"] = total_steps / total_time
                aggregates["train_runtime_seconds"] = total_time

    return rows, aggregates


def resolve_output_path(out_arg: str, default_basename: str = "metrics.csv") -> str:
    # If the user points to a directory, append default name.
    if out_arg.endswith(os.sep) or os.path.isdir(out_arg):
        return os.path.join(out_arg, default_basename)
    # If it ends with .csv, treat as full filename.
    base, ext = os.path.splitext(out_arg)
    if ext.lower() == ".csv":
        return out_arg
    # Otherwise, treat as directory if it exists, else create parent dirs and append default name.
    if os.path.isdir(out_arg):
        return os.path.join(out_arg, default_basename)
    parent = os.path.dirname(out_arg)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    if ext == "":
        # No extension: treat as directory-like or base path; append default name.
        return os.path.join(out_arg, default_basename)
    # Some other extension: keep as is.
    return out_arg


def write_csv(rows: List[Dict[str, Any]], out_path: str) -> None:
    if not rows:
        # Still create an empty file with headers for consistency.
        fieldnames = [
            "step",
            "loss",
            "elapsed_seconds",
            "throughput_samples_per_s",
            "time_to_loss_seconds",
            "speedup_vs_baseline",
            "parallel_efficiency",
            "goodput",
            "memory_metric",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return

    # Collect all keys across rows in case some metrics appear conditionally.
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Parse a JSONL training log and compute available metrics "
            "(throughput, time-to-loss, speedup, parallel efficiency, goodput, memory, etc.)."
        )
    )
    parser.add_argument(
        "input_log",
        type=str,
        help="Path to input JSONL log file (e.g., logs/ddp/trainer_log.jsonl)",
    )
    parser.add_argument(
        "output_path",
        type=str,
        help=(
            "Output path. If it ends with .csv, it is used as the filename; "
            "if it is a directory or does not exist, metrics.csv is created inside it."
        ),
    )

    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help=(
            "Optional path to all_results.json (HF/LLaMA-Factory summary) to enrich "
            "throughput and final loss metrics."
        ),
    )

    parser.add_argument(
        "--memory-log",
        type=str,
        default=None,
        help=(
            "Optional path to a memory_usage.txt-style log to derive peak GPU memory "
            "usage statistics."
        ),
    )

    parser.add_argument(
        "--samples-per-step",
        type=float,
        default=None,
        help=(
            "Global number of samples processed per optimizer step. If not provided, "
            "the script may fall back to a known default such as total_train_batch_size "
            "from the training card (e.g., 32)."
        ),
    )

    args = parser.parse_args()

    records = read_jsonl(args.input_log)
    summary = read_trainer_summary(args.summary_json)

    # Default samples_per_step: if user provided, use that;
    # otherwise, fall back to 32 (from logs/ddp/README.md total_train_batch_size).
    default_samples_per_step: Optional[float] = args.samples_per_step
    if default_samples_per_step is None:
        default_samples_per_step = 32.0

    # Optionally augment aggregate metrics with memory statistics and time series
    mem_stats = parse_memory_log(args.memory_log)

    rows, aggregates = compute_per_step_metrics(
        records,
        summary,
        default_samples_per_step=default_samples_per_step,
    )

    # If we have a memory time series and elapsed_seconds, align by time so that
    # each step row gets a "memory_metric" value interpolated from the closest
    # memory snapshot (average used MiB across GPUs).
    series = mem_stats.get("series") if isinstance(mem_stats, dict) else None
    if series and rows:
        # Sort series by timestamp just in case
        series_sorted = sorted(series, key=lambda s: s.get("timestamp", 0.0))
        ts = [float(s["timestamp"]) for s in series_sorted]
        vals = [float(s["avg_used_mib"]) for s in series_sorted]

        def nearest_memory(t: float) -> Optional[float]:
            # Find value at closest timestamp
            if not ts:
                return None
            # Simple linear scan is fine for small series
            best_idx = 0
            best_dist = abs(ts[0] - t)
            for i in range(1, len(ts)):
                d = abs(ts[i] - t)
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            return vals[best_idx]

        for r in rows:
            t = r.get("elapsed_seconds")
            if isinstance(t, (int, float)):
                r["memory_metric"] = nearest_memory(float(t))

        # Remove the series from aggregates; keep only peak stats there
        if "series" in mem_stats:
            mem_stats = {k: v for k, v in mem_stats.items() if k != "series"}

    aggregates.update(mem_stats if isinstance(mem_stats, dict) else {})

    out_path = resolve_output_path(args.output_path)
    write_csv(rows, out_path)

    # Additionally, save aggregate metrics next to the CSV (same stem + _summary.json)
    summary_path_base, summary_ext = os.path.splitext(out_path)
    summary_out = summary_path_base + "_summary.json"
    try:
        with open(summary_out, "w", encoding="utf-8") as f:
            json.dump(aggregates, f, indent=2)
    except Exception:
        # Non-fatal; main output is the CSV
        pass


if __name__ == "__main__":
    main()
