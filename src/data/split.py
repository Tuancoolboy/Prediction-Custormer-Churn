"""Persist a fixed, stratified 70/15/15 customer split."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def create_splits(data: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    if data.customerID.isna().any() or data.customerID.duplicated().any():
        raise ValueError("customerID must be non-null and unique")
    if set(data.target.unique()) != {0, 1}:
        raise ValueError("target must contain 0 and 1")
    train_ids, rest_ids = train_test_split(data.index, test_size=.30, stratify=data.target, random_state=seed)
    val_ids, test_ids = train_test_split(rest_ids, test_size=.50, stratify=data.loc[rest_ids, "target"], random_state=seed)
    result = pd.DataFrame({"customerID": data.customerID, "split": "train"})
    result.loc[val_ids, "split"] = "validation"
    result.loc[test_ids, "split"] = "test"
    return result.sort_values("customerID").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/telco")
    parser.add_argument("--output", default="data/processed/splits.csv")
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    splits = create_splits(frame)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.output, index=False)
    print(splits.split.value_counts().to_dict())
