"""Statistical drift report for offline environments without Evidently."""
import argparse
import json
from pathlib import Path
import pandas as pd
from scipy.stats import ks_2samp
from src.features.transforms import CATEGORICAL, NUMERIC, transform


def run(simulate_shift=False):
    reference = pd.read_parquet("data/processed/reference_local.parquet")
    records = [json.loads(line)["features"] for line in Path("logs/replay_test.jsonl").read_text().splitlines() if line.strip()]
    current = transform(pd.DataFrame(records))
    if simulate_shift:
        current["MonthlyCharges"] += 30
    result = {"source": "held-out Kaggle replay through local API", "simulated_shift": simulate_shift,
              "reference_rows": len(reference), "current_rows": len(current), "numeric": {}, "categorical": {}}
    for column in NUMERIC:
        a, b = reference[column].dropna(), current[column].dropna()
        statistic, pvalue = ks_2samp(a, b)
        result["numeric"][column] = {"ks_statistic": float(statistic), "p_value": float(pvalue),
                                      "reference_mean": float(a.mean()), "current_mean": float(b.mean())}
    for column in CATEGORICAL:
        a, b = reference[column].value_counts(normalize=True), current[column].value_counts(normalize=True)
        categories = a.index.union(b.index)
        result["categorical"][column] = {"total_variation_distance": float((a.reindex(categories, fill_value=0) - b.reindex(categories, fill_value=0)).abs().sum() / 2)}
    output = Path("reports/local_drift_simulated.json" if simulate_shift else "reports/local_drift_observed.json")
    output.write_text(json.dumps(result, indent=2))
    print(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-shift", action="store_true")
    run(parser.parse_args().simulate_shift)
