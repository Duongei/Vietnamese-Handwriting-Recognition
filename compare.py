import argparse
import json
from pathlib import Path

import pandas as pd


TASK2_METRICS = ["R²", "NSE", "MAE", "RMSE"]
TASK3_METRICS = ["cer", "wer", "line_accuracy", "cer_no_diacritics"]


def task2_comparison(root):
    dot_summary = pd.read_csv(root / "task2/gru_dot/test_mean_std.csv", index_col=0)
    no_attention_summary = pd.read_csv(
        root / "task2/gru_none/test_mean_std.csv", index_col=0
    )
    baseline_path = root / "task2/persistence/test_metrics.csv"
    baseline = pd.read_csv(baseline_path)
    baseline = baseline.loc[
        (baseline["model"] == "Persistence") & (baseline["lead"] == "Pooled")
    ].iloc[0]

    rows = []
    for metric in TASK2_METRICS:
        rows.append({
            "metric": metric,
            "gru_dot_mean": dot_summary.loc[metric, "mean"],
            "gru_dot_std": dot_summary.loc[metric, "std"],
            "gru_none_mean": no_attention_summary.loc[metric, "mean"],
            "gru_none_std": no_attention_summary.loc[metric, "std"],
            "persistence": baseline[metric],
        })
    return pd.DataFrame(rows)


def task3_comparison(root):
    models = {
        "Bahdanau": root / "task3/bahdanau",
        "No attention": root / "task3/none",
    }
    rows = []
    for name, folder in models.items():
        row = {"model": name}
        for split in ("val", "test"):
            metrics = json.loads((folder / f"{split}_metrics.json").read_text(encoding="utf-8"))
            row.update({f"{split}_{key}": metrics[key] for key in TASK3_METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def has_saved_results(root):
    paths = [
        root / "task2/gru_dot/test_mean_std.csv",
        root / "task2/gru_none/test_mean_std.csv",
        root / "task2/persistence/test_metrics.csv",
        root / "task3/bahdanau/val_metrics.json",
        root / "task3/bahdanau/test_metrics.json",
        root / "task3/none/val_metrics.json",
        root / "task3/none/test_metrics.json",
    ]
    return all(path.is_file() for path in paths)


def write_markdown(task2_path, task3_path, task2, task3):
    task2_rows = [
        "| Metric | GRU + dot attention (mean ± SD, 3 seeds) | GRU without attention (mean ± SD, 3 seeds) | Persistence |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in task2.itertuples(index=False):
        mean = row.gru_dot_mean
        std = row.gru_dot_std
        no_attention_mean = row.gru_none_mean
        no_attention_std = row.gru_none_std
        baseline = row.persistence
        digits = 2 if row.metric in {"MAE", "RMSE"} else 3
        task2_rows.append(
            f"| {row.metric} | {mean:.{digits}f} ± {std:.{digits}f} | "
            f"{no_attention_mean:.{digits}f} ± {no_attention_std:.{digits}f} | "
            f"{baseline:.{digits}f} |"
        )

    task3_rows = [
        "| Model | Validation CER | Validation WER | Test CER | Test WER | Test line accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in task3.itertuples(index=False):
        task3_rows.append(
            f"| {row.model} | {row.val_cer:.2%} | {row.val_wer:.2%} | "
            f"{row.test_cer:.2%} | {row.test_wer:.2%} | {row.test_line_accuracy:.2%} |"
        )
    task2_content = [
        "# Task 2: five-hour PM2.5 forecast",
        "",
        *task2_rows,
        "",
    ]
    task3_content = [
        "# Task 3: Vietnamese handwriting recognition",
        "",
        *task3_rows,
        "",
    ]
    task2_path.write_text("\n".join(task2_content), encoding="utf-8")
    task3_path.write_text("\n".join(task3_content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Summarize the model comparisons in the report.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    root = parser.parse_args().output_dir
    root.mkdir(parents=True, exist_ok=True)

    if has_saved_results(root):
        task2 = task2_comparison(root)
        task3 = task3_comparison(root)
    else:
        print("Saved evaluation metrics not found; using tracked result snapshots.")
        results = Path(__file__).resolve().parent / "results"
        task2 = pd.read_csv(results / "task2/comparison.csv")
        task3 = pd.read_csv(results / "task3/comparison.csv")

    task2_dir, task3_dir = root / "task2", root / "task3"
    task2_dir.mkdir(parents=True, exist_ok=True)
    task3_dir.mkdir(parents=True, exist_ok=True)
    task2.to_csv(task2_dir / "comparison.csv", index=False)
    task3.to_csv(task3_dir / "comparison.csv", index=False)
    write_markdown(
        task2_dir / "comparison.md",
        task3_dir / "comparison.md",
        task2,
        task3,
    )
    print(task2.to_string(index=False))
    print()
    print(task3.to_string(index=False))


if __name__ == "__main__":
    main()
