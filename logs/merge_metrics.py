import argparse
import os
from pathlib import Path
from typing import List

import pandas as pd


MODEL_DIR_PATTERN = "model{}"  # logs/model1, logs/model2, ...


def load_metrics_for_models(root: Path, model_indices: List[int]) -> dict:
    data = {}
    for i in model_indices:
        model_dir = root / MODEL_DIR_PATTERN.format(i)
        csv_path = model_dir / "metrics.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        # Ensure numeric types where possible
        df = df.apply(pd.to_numeric, errors="ignore")
        # Rename columns we care about with model suffix
        suffix = f"_m{i}"
        renamed = {}
        for col in ["throughput_steps_per_s", "throughput_samples_per_s", "loss", "step_goodput", "sample_goodput"]:
            if col in df.columns:
                renamed[col] = col + suffix
        df = df.rename(columns=renamed)
        data[i] = df
    return data


def merge_on_step(model_data: dict) -> pd.DataFrame:
    merged = None
    for i, df in model_data.items():
        # We require a 'step' column to align
        if "step" not in df.columns:
            continue
        sub = df[[c for c in df.columns if c == "step" or c.endswith(f"_m{i}")]]
        if merged is None:
            merged = sub
        else:
            merged = pd.merge(merged, sub, on="step", how="outer")
    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("step").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge per-model metrics.csv files (models 1-8) into aligned CSVs "
            "for throughput, loss, and goodput."
        )
    )
    parser.add_argument(
        "--logs-root",
        type=str,
        default=".",
        help="Root logs directory containing model1..model8 subfolders (default: current directory)",
    )
    parser.add_argument(
        "--models",
        type=int,
        nargs="*",
        default=list(range(1, 9)),
        help="Model indices to include (default: 1 2 3 4 5 6 7 8)",
    )

    args = parser.parse_args()

    root = Path(args.logs_root)
    model_data = load_metrics_for_models(root, args.models)
    if not model_data:
        raise SystemExit("No metrics.csv files found for the requested models.")

    merged = merge_on_step(model_data)
    if merged.empty:
        raise SystemExit("No common 'step' data to merge.")

    # Throughput CSV
    throughput_cols = ["step"] + [c for c in merged.columns if c.startswith("throughput_")]
    throughput_df = merged[throughput_cols]
    throughput_df.to_csv(root / "throughput_merged.csv", index=False)

    # Loss CSV (one loss column per model)
    loss_cols = ["step"] + [c for c in merged.columns if c.startswith("loss_m")]
    loss_df = merged[loss_cols]
    loss_df.to_csv(root / "loss_merged.csv", index=False)

    # Goodput CSV (step_goodput and sample_goodput per model)
    goodput_cols = ["step"] + [c for c in merged.columns if c.startswith("step_goodput_m") or c.startswith("sample_goodput_m")]
    goodput_df = merged[goodput_cols]
    goodput_df.to_csv(root / "goodput_merged.csv", index=False)


if __name__ == "__main__":
    main()
