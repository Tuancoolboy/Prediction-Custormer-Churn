"""Download the requested Kaggle IBM Telco Customer Churn CSV."""
from pathlib import Path
import shutil
import kagglehub

DATASET = "blastchar/telco-customer-churn"
FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def download(output="data/raw/telco.csv"):
    source_dir = Path(kagglehub.dataset_download(DATASET))
    source = source_dir / FILENAME
    if not source.is_file():
        matches = list(source_dir.rglob(FILENAME))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected {FILENAME} inside {source_dir}")
        source = matches[0]
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    print(f"Downloaded {DATASET}: {destination} ({destination.stat().st_size} bytes)")
    return destination


if __name__ == "__main__":
    download()
