import json
import argparse
import os
import csv
from statistics import mean


MODELS = ["model1", "model2", "model3", "model4", "model5", "model7", "model8"]


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_mean(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return mean(vals)


def collect_stats_for_model(logs_root, model_name):
    model_dir = os.path.join(logs_root, model_name)

    metrics_summary_path = os.path.join(model_dir, "metrics_summary.json")
    all_results_path = os.path.join(model_dir, "all_results.json")
    metrics_csv_path = os.path.join(model_dir, "metrics.csv")

    metrics_summary = load_json(metrics_summary_path) or {}
    all_results = load_json(all_results_path) or {}

    # Prefer metrics_summary values; fall back to all_results if missing
    train_runtime = metrics_summary.get("train_runtime_seconds") or all_results.get("train_runtime")
    train_samples_per_second = metrics_summary.get("train_samples_per_second") or all_results.get("train_samples_per_second")
    train_steps_per_second = metrics_summary.get("train_steps_per_second") or all_results.get("train_steps_per_second")
    final_train_loss = metrics_summary.get("final_train_loss") or all_results.get("train_loss")

    # Memory stats
    mem_max = metrics_summary.get("memory_peak_max_mib")
    mem_min = metrics_summary.get("memory_peak_min_mib")
    mem_avg = metrics_summary.get("memory_peak_avg_mib")

    # Additional per-step averages from metrics.csv (goodput, loss, memory)
    avg_step_goodput = None
    avg_sample_goodput = None
    avg_loss = None
    avg_memory_metric = None

    if os.path.exists(metrics_csv_path):
        with open(metrics_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            step_goodputs = []
            sample_goodputs = []
            losses = []
            memories = []
            for row in reader:
                # Goodput columns may be missing depending on parser version
                sg = row.get("step_goodput")
                if sg not in (None, ""):
                    try:
                        step_goodputs.append(float(sg))
                    except ValueError:
                        pass
                sg_samp = row.get("sample_goodput")
                if sg_samp not in (None, ""):
                    try:
                        sample_goodputs.append(float(sg_samp))
                    except ValueError:
                        pass
                loss = row.get("loss")
                if loss not in (None, ""):
                    try:
                        losses.append(float(loss))
                    except ValueError:
                        pass
                mem = row.get("memory_metric")
                if mem not in (None, ""):
                    try:
                        memories.append(float(mem))
                    except ValueError:
                        pass

            avg_step_goodput = safe_mean(step_goodputs)
            avg_sample_goodput = safe_mean(sample_goodputs)
            avg_loss = safe_mean(losses)
            avg_memory_metric = safe_mean(memories)

    return {
        "experiment": model_name,
        "train_runtime_seconds": train_runtime,
        "train_samples_per_second": train_samples_per_second,
        "train_steps_per_second": train_steps_per_second,
        "final_train_loss": final_train_loss,
        "memory_peak_max_mib": mem_max,
        "memory_peak_min_mib": mem_min,
        "memory_peak_avg_mib": mem_avg,
        "avg_step_goodput": avg_step_goodput,
        "avg_sample_goodput": avg_sample_goodput,
        "avg_loss_over_run": avg_loss,
        "avg_memory_metric_mib": avg_memory_metric,
    }


def build_experiments_table(logs_root, output_csv):
    rows = []
    for model in MODELS:
        stats = collect_stats_for_model(logs_root, model)
        rows.append(stats)

    fieldnames = [
        "experiment",
        "train_runtime_seconds",
        "train_samples_per_second",
        "train_steps_per_second",
        "final_train_loss",
        "memory_peak_max_mib",
        "memory_peak_min_mib",
        "memory_peak_avg_mib",
        "avg_step_goodput",
        "avg_sample_goodput",
        "avg_loss_over_run",
        "avg_memory_metric_mib",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Build experiments summary table from model logs.")
    parser.add_argument("--logs-root", type=str, default="logs", help="Root logs directory containing model subfolders.")
    parser.add_argument("--output", type=str, default="experiments_summary.csv", help="Output CSV path.")

    args = parser.parse_args()

    logs_root = args.logs_root
    output_path = args.output

    # If output is not an absolute path, place it under logs_root
    if not os.path.isabs(output_path):
        output_path = os.path.join(logs_root, output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    build_experiments_table(logs_root, output_path)


if __name__ == "__main__":
    main()
