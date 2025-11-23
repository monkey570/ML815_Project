import argparse
import json
import os
from pathlib import Path
from typing import Optional, Dict, Any, List

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_summary(summary_path: Optional[str]) -> Dict[str, Any]:
    if summary_path is None:
        return {}
    path = Path(summary_path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}


def ensure_out_dir(path: str) -> Path:
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def plot_line(df: pd.DataFrame, x: str, y: str, out_dir: Path, title: Optional[str] = None) -> None:
    if x not in df.columns or y not in df.columns:
        return
    if df.empty:
        return

    sns.set(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=df, x=x, y=y, ax=ax)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title if title is not None else f"{y} vs {x}")
    fig.tight_layout()

    filename = f"{y}_vs_{x}.png".replace("/", "_").replace(" ", "_")
    fig.savefig(os.fspath(out_dir / filename), dpi=150)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, x: str, y: str, out_dir: Path, title: Optional[str] = None) -> None:
    if x not in df.columns or y not in df.columns:
        return
    if df.empty:
        return

    sns.set(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x=x, y=y, ax=ax)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title if title is not None else f"{y} vs {x}")
    fig.tight_layout()

    filename = f"scatter_{y}_vs_{x}.png".replace("/", "_").replace(" ", "_")
    fig.savefig(os.fspath(out_dir / filename), dpi=150)
    plt.close(fig)


def plot_bar_from_summary(summary: Dict[str, Any], keys: List[str], out_dir: Path, title: str, filename: str) -> None:
    if not summary:
        return
    data = {k: summary.get(k) for k in keys if k in summary and summary.get(k) is not None}
    if not data:
        return

    sns.set(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(data.keys())
    values = [data[k] for k in labels]

    # Make bars thinner by specifying width via barplot kwargs.
    # Also explicitly set the tick positions to avoid matplotlib warnings.
    bar_width = 0.4
    sns.barplot(x=labels, y=values, ax=ax, width=bar_width)
    ax.set_xticks(range(len(labels)))
    ax.set_ylabel("value")
    ax.set_title(title)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig.tight_layout()

    fig.savefig(os.fspath(out_dir / filename), dpi=150)
    plt.close(fig)


def generate_charts(metrics_csv: str, summary_json: Optional[str], out_dir: str) -> None:
    csv_path = Path(metrics_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"metrics CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    # Try to coerce numeric columns where possible
    df = df.apply(pd.to_numeric, errors="ignore")

    summary = load_summary(summary_json)
    out_dir_path = ensure_out_dir(out_dir)

    # Common x axes we might have
    step_col = "step" if "step" in df.columns else None
    time_col = "elapsed_seconds" if "elapsed_seconds" in df.columns else None

    # Loss curves
    if step_col and "loss" in df.columns:
        plot_line(df, step_col, "loss", out_dir_path, title="Loss vs Step")
    if time_col and "loss" in df.columns:
        plot_line(df, time_col, "loss", out_dir_path, title="Loss vs Time (seconds)")

    # Throughput curves
    if step_col and "throughput_steps_per_s" in df.columns:
        plot_line(df, step_col, "throughput_steps_per_s", out_dir_path, title="Throughput (steps/s) vs Step")
    if step_col and "throughput_samples_per_s" in df.columns:
        plot_line(df, step_col, "throughput_samples_per_s", out_dir_path, title="Throughput (samples/s) vs Step")

    # Goodput curves
    if step_col and "step_goodput" in df.columns:
        plot_line(df, step_col, "step_goodput", out_dir_path, title="Step Goodput vs Step")
    if step_col and "sample_goodput" in df.columns:
        plot_line(df, step_col, "sample_goodput", out_dir_path, title="Sample Goodput vs Step")

    # Statistical efficiency curves (SE(t, 1))
    if step_col and "stat_eff_se_1" in df.columns:
        plot_line(df, step_col, "stat_eff_se_1", out_dir_path, title="Statistical Efficiency SE(t,1) vs Step")

    # Time-to-loss scatter (where defined)
    if "time_to_loss_seconds" in df.columns and "loss" in df.columns:
        subset = df.dropna(subset=["time_to_loss_seconds", "loss"])
        if not subset.empty:
            plot_scatter(subset, "loss", "time_to_loss_seconds", out_dir_path, title="Time-to-loss (seconds) vs Loss")

    # Memory per step, if present
    if step_col and "memory_metric" in df.columns:
        plot_line(df, step_col, "memory_metric", out_dir_path, title="Per-step Memory Metric vs Step")

    # Summary bar charts
    if summary:
        plot_bar_from_summary(
            summary,
            keys=["train_samples_per_second", "train_steps_per_second"],
            out_dir=out_dir_path,
            title="Run-level Throughput",
            filename="run_level_throughput.png",
        )

        # Plot runtime and loss separately since they are on different scales
        plot_bar_from_summary(
            summary,
            keys=["train_runtime_seconds"],
            out_dir=out_dir_path,
            title="Training Runtime (seconds)",
            filename="runtime_seconds.png",
        )

        plot_bar_from_summary(
            summary,
            keys=["final_train_loss"],
            out_dir=out_dir_path,
            title="Final Training Loss",
            filename="final_train_loss.png",
        )

        # Memory peaks, if available
        plot_bar_from_summary(
            summary,
            keys=["memory_peak_max_mib", "memory_peak_min_mib", "memory_peak_avg_mib"],
            out_dir=out_dir_path,
            title="Peak GPU Memory (MiB)",
            filename="memory_peaks.png",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate charts from metrics CSV and summary JSON.")
    parser.add_argument("metrics_csv", help="Path to metrics.csv produced by parse_trainer_log.py")
    parser.add_argument(
        "--summary-json",
        dest="summary_json",
        default=None,
        help="Optional path to metrics_summary.json (defaults to metrics_summary.json next to CSV)",
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        default=None,
        help="Output directory for charts (defaults to 'charts' next to CSV)",
    )

    args = parser.parse_args()

    csv_path = Path(args.metrics_csv)
    if args.summary_json is None:
        summary_json = csv_path.with_name("metrics_summary.json")
    else:
        summary_json = Path(args.summary_json)

    if args.out_dir is None:
        out_dir = csv_path.parent / "charts"
    else:
        out_dir = Path(args.out_dir)

    generate_charts(str(csv_path), str(summary_json), str(out_dir))


if __name__ == "__main__":
    main()
