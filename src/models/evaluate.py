"""Display the immutable report written by training's one-time test evaluation."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.parse_args()
    print(json.dumps(json.loads(Path("reports/evaluation.json").read_text()), indent=2))
