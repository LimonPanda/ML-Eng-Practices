"""Prepare the Bank Marketing dataset for use before the current call."""

import pandas as pd

from src.get_data import DATA_PATH, ROOT

PROCESSED_PATH = ROOT / "data" / "processed" / "bank.csv"


def main() -> None:
    data = pd.read_csv(DATA_PATH, sep=";").drop(columns="duration")
    data["y"] = data["y"].map({"no": 0, "yes": 1}).astype("int8")
    previously_contacted = data["pdays"].ne(-1).astype("int8")
    data.insert(len(data.columns) - 1, "previously_contacted", previously_contacted)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_PATH, index=False, lineterminator="\n")
    print(f"Saved {len(data):,} rows to {PROCESSED_PATH.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
