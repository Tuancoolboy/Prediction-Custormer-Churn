import pandas as pd
import pytest
from src.data.split import create_splits
from src.features.transforms import CATEGORICAL, FEATURES, transform
from src.serving.schemas import Customer


def sample(n=100):
    rows = []
    for i in range(n):
        row = {k: "No" for k in CATEGORICAL}
        row.update(customerID=f"C{i:04}", target=i % 2, tenure=i % 24, MonthlyCharges=50 + i,
                   TotalCharges=" " if i == 0 else str((50 + i) * (i % 24)), SeniorCitizen=i % 2,
                   gender="Male", InternetService="DSL", Contract="Month-to-month", PaymentMethod="Electronic check")
        rows.append(row)
    return pd.DataFrame(rows)


def test_split_reproducible_and_disjoint():
    data = sample()
    a = create_splits(data)
    b = create_splits(data)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == len(data)
    assert a.customerID.is_unique
    assert set(a.split) == {"train", "validation", "test"}
    assert a.split.value_counts().to_dict() == {"train": 70, "validation": 15, "test": 15}


def test_feature_transform_handles_empty_total_and_zero_tenure():
    row = sample(1).drop(columns=["customerID", "target"])
    result = transform(row)
    assert list(result.columns) == FEATURES
    assert pd.isna(result.loc[0, "TotalCharges"])
    assert pd.isna(result.loc[0, "avg_charge_per_month"])


def test_invalid_api_payload_is_rejected():
    row = sample(1).drop(columns=["customerID", "target"]).iloc[0].to_dict()
    row["tenure"] = -1
    with pytest.raises(Exception):
        Customer.model_validate(row)
