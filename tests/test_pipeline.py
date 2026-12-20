"""Exercise the actual DVC stage entry points with isolated CSVs and models."""

import json
import pickle

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src import evaluate, prepare, split, train_forest


def test_prepare_data(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    processed = tmp_path / "processed.csv"
    raw.write_text("duration;pdays;y\n30;-1;no\n60;0;yes\n10;7;no\n", encoding="utf-8")
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(prepare, "DATA_PATH", raw)
    monkeypatch.setattr(prepare, "PROCESSED_PATH", processed)
    prepare.main()

    data = pd.read_csv(processed)
    assert "duration" not in data
    assert data["y"].tolist() == [0, 1, 0]
    assert data["previously_contacted"].tolist() == [0, 1, 1]


def test_split(tmp_path, monkeypatch):
    source = tmp_path / "bank.csv"
    rows = pd.DataFrame({"id": range(50), "y": [0] * 40 + [1] * 10})
    rows.to_csv(source, index=False)
    monkeypatch.setattr(split, "PROCESSED_PATH", source)
    monkeypatch.setattr(split, "SPLITS", tmp_path)
    monkeypatch.setattr(split, "stage_params", lambda _: {"test_size": 0.2, "random_state": 42})
    split.main()

    train = pd.read_csv(tmp_path / "train.csv")
    test = pd.read_csv(tmp_path / "test.csv")
    assert (len(train), len(test)) == (40, 10)
    assert (train["y"].sum(), test["y"].sum()) == (8, 2)
    assert set(train["id"]).isdisjoint(test["id"])
    assert set(train["id"]) | set(test["id"]) == set(rows["id"])


def test_train(tmp_path, monkeypatch):
    train = pd.DataFrame({"age": [20, 60] * 20, "job": ["a", "b"] * 20, "y": [0, 1] * 20})
    train.to_csv(tmp_path / "train.csv", index=False)
    monkeypatch.setattr(train_forest, "SPLITS", tmp_path)
    monkeypatch.setattr(train_forest, "MODEL", tmp_path / "model.pkl")
    train_forest.main()

    with train_forest.MODEL.open("rb") as source:
        model = pickle.load(source)
    assert list(model.feature_names_in_) == ["age", "job"]
    features = pd.DataFrame({"age": [20, 60, 40], "job": ["a", "b", "unseen"]})
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (3, 2)
    assert probabilities.sum(axis=1) == pytest.approx([1, 1, 1])
    assert probabilities[0, 1] < 0.5 < probabilities[1, 1]


def test_evaluate(tmp_path, monkeypatch):
    # A single positive prediction is correct. The other positive ranks third.
    features = pd.DataFrame({"x": [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4})
    target = [0] * 4 + [1, 0, 0, 0] + [1, 1, 0, 0] + [1] * 4
    model = DecisionTreeClassifier(random_state=42).fit(features, target)
    monkeypatch.setattr(evaluate, "SPLITS", tmp_path)
    monkeypatch.setattr(evaluate, "MODEL", tmp_path / "model.pkl")
    monkeypatch.setattr(evaluate, "METRICS", tmp_path / "metrics.json")
    monkeypatch.setattr(evaluate, "stage_params", lambda _: {"threshold": 0.5})
    with evaluate.MODEL.open("wb") as output:
        pickle.dump(model, output)
    pd.DataFrame({"x": [0, 1, 2, 3], "y": [0, 1, 0, 1]}).to_csv(tmp_path / "test.csv", index=False)
    evaluate.main()

    assert json.loads(evaluate.METRICS.read_text()) == pytest.approx(
        {"average_precision": 5 / 6, "roc_auc": 0.75, "f1": 2 / 3, "precision": 1, "recall": 0.5}
    )
