"""Compare prediction inputs with train reference; optional shift is explicitly simulated."""
import argparse
import json
from pathlib import Path
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from src.features.transforms import transform


def run(reference_path="data/processed/reference.parquet", log_path="logs/predictions.jsonl", simulate_shift=False):
    reference = pd.read_parquet(reference_path)
    records = [json.loads(line)["features"] for line in Path(log_path).read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError("No prediction records")
    current = transform(pd.DataFrame(records))
    if simulate_shift:
        current["MonthlyCharges"] = current["MonthlyCharges"] + 30
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    Path("reports").mkdir(exist_ok=True)
    suffix = "simulated" if simulate_shift else "observed"
    path = f"reports/drift_{suffix}.html"
    report.save_html(path)
    print(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/processed/reference.parquet")
    parser.add_argument("--logs", default="logs/predictions.jsonl")
    parser.add_argument("--simulate-shift", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.logs, args.simulate_shift)
