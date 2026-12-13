"""Create the stratified train and test files used by the downstream stages."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.pipeline_config import SPLITS, stage_params
from src.prepare import PROCESSED_PATH


def main() -> None:
    data = pd.read_csv(PROCESSED_PATH)
    train, test = train_test_split(data, stratify=data["y"], **stage_params("split"))
    SPLITS.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLITS / "train.csv", index=False, lineterminator="\n")
    test.to_csv(SPLITS / "test.csv", index=False, lineterminator="\n")
    print(f"Stratified split: {len(train):,} train rows, {len(test):,} test rows")


if __name__ == "__main__":
    main()
