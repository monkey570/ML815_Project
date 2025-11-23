import argparse
from pathlib import Path
from typing import List, Dict

import pandas as pd


MODEL_DIR_PATTERN = "model{}"  # logs/model1, logs/model2, ...


def load_speedup_for_models(root: Path, model_indices: List[int]) -> pd.DataFrame:
    """Load metrics for models and compute speedup/parallel efficiency vs model1.

    Assumes each logs/modelX/metrics.csv contains at least:
      - step
      - throughput_samples_per_s

    We compute run-level baseline throughput from model1's max throughput_samples_per_s,
    then define per-step speedup for model i as:
        speedup_i(step) = throughput_samples_per_s_i(step) / baseline_tp
    and parallel efficiency as speedup_i / world_size (if world_size column exists),
    otherwise leave efficiency as NaN.
    """
    baseline_idx = 1
    # Always treat model1 as baseline, but we will NOT emit columns for it.
    if baseline_idx not in model_indices:
        model_indices = [baseline_idx] + [i for i in model_indices if i != baseline_idx]

    baseline_tp: float | None = None
    # First pass: determine baseline throughput from model1
    baseline_dir = root / MODEL_DIR_PATTERN.format(baseline_idx)
    baseline_csv = baseline_dir / "metrics.csv"
    if baseline_csv.is_file():
        b_df = pd.read_csv(baseline_csv)
        b_df = b_df.apply(pd.to_numeric, errors="ignore")
        if "throughput_samples_per_s" in b_df.columns:
            baseline_tp = float(b_df["throughput_samples_per_s"].max())

    merged = None
    for i in model_indices:
        # Skip emitting columns for the baseline model itself; it only defines baseline_tp.
        if i == baseline_idx:
            continue
        model_dir = root / MODEL_DIR_PATTERN.format(i)
        csv_path = model_dir / "metrics.csv"
        if not csv_path.is_file():
            continue
        df = pd.read_csv(csv_path)
        df = df.apply(pd.to_numeric, errors="ignore")

        # Ensure we have step and throughput
        if "step" not in df.columns or "throughput_samples_per_s" not in df.columns:
            continue

        # Determine effective baseline throughput for this model
        eff_baseline_tp = baseline_tp
        if eff_baseline_tp is None:
            # Fallback: use this model's own max throughput as baseline
            eff_baseline_tp = float(df["throughput_samples_per_s"].max())

        # Compute speedup and, if world_size available, parallel efficiency
        speed_col = df["throughput_samples_per_s"] / eff_baseline_tp if eff_baseline_tp > 0 else float("nan")
        df["speedup_vs_baseline"] = speed_col

        if "world_size" in df.columns:
            with pd.option_context("mode.use_inf_as_na", True):
                df["parallel_efficiency"] = df["speedup_vs_baseline"] / df["world_size"]
        else:
            df["parallel_efficiency"] = float("nan")

        # Rename columns with model suffix
        suffix = f"_m{i}"
        cols_to_keep = {
            "speedup_vs_baseline": f"speedup_vs_baseline{suffix}",
            "parallel_efficiency": f"parallel_efficiency{suffix}",
        }
        sub_cols = ["step"]
        for src in cols_to_keep.keys():
            if src in df.columns:
                sub_cols.append(src)

        rename_map: Dict[str, str] = {}
        for src, dst in cols_to_keep.items():
            if src in df.columns:
                rename_map[src] = dst

        sub = df[sub_cols].rename(columns=rename_map)  # type: ignore[arg-type]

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
            "Summarize speedup_vs_baseline and parallel_efficiency across models 1-8, "
            "using model1 as the baseline."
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
    merged = load_speedup_for_models(root, args.models)
    if merged.empty:
        raise SystemExit("No speedup/efficiency data could be constructed from metrics.csv files.")

    out_path = root / "speedup_parallel_efficiency.csv"
    merged.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
