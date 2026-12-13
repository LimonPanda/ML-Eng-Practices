"""Fit the selected Bank Marketing model on the training partition."""

import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.pipeline_config import MODEL, SPLITS, stage_params
from src.train import build_pipeline


def main() -> None:
    train = pd.read_csv(SPLITS / "train.csv")
    target = train.pop("y")
    params = stage_params("train")
    try:
        model = build_pipeline(RandomForestClassifier(**params), train)
        model.fit(train, target)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"train failed: {error}") from None

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with MODEL.open("wb") as output:
        pickle.dump(model, output, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Trained RandomForest on {len(train):,} rows with max_depth={params['max_depth']}")


if __name__ == "__main__":
    main()
