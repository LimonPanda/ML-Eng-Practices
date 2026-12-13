"""Evaluate the trained pipeline on the held-out Bank Marketing partition."""

import json
import pickle

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.pipeline_config import METRICS, MODEL, SPLITS, stage_params


def main() -> None:
    threshold = stage_params("evaluate")["threshold"]
    if not isinstance(threshold, (float, int)) or not 0 <= threshold <= 1:
        raise SystemExit("evaluate.threshold must be a number between 0 and 1")

    test = pd.read_csv(SPLITS / "test.csv")
    target = test.pop("y")
    with MODEL.open("rb") as source:
        model = pickle.load(source)
    probabilities = model.predict_proba(test)[:, 1]
    predictions = probabilities > threshold
    metrics = {
        "average_precision": average_precision_score(target, probabilities),
        "roc_auc": roc_auc_score(target, probabilities),
        "f1": f1_score(target, predictions, zero_division=0),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
    }
    result = json.dumps(metrics, indent=2, allow_nan=False)
    METRICS.write_text(result + "\n", encoding="utf-8")
    print(f"Evaluated on {len(test):,} rows with threshold={threshold}")
    print(result)


if __name__ == "__main__":
    main()
