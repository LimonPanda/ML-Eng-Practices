"""Compare three classifiers on the tracked Bank Marketing data-v2 snapshot."""

import subprocess
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.get_data import ROOT
from src.prepare import PROCESSED_PATH
from src.train import ARTIFACTS, RANDOM_STATE, TEST_SIZE, build_pipeline

DATA_VERSION = "data-v2"
# MD5 of the processed output recorded in dvc.lock at the data-v2 tag.
DATA_MD5 = "369f75e4bef60d5e68b032eb5fb47a97"
EXPERIMENT_NAME = "Bank Marketing HW3"
TRACKING_DIR = ARTIFACTS / "mlflow"


def load_data() -> pd.DataFrame:
    try:
        csv_bytes = PROCESSED_PATH.read_bytes()
    except FileNotFoundError:
        raise SystemExit("Prepared data is missing. Run: uv run --locked dvc repro") from None

    actual_md5 = md5(csv_bytes, usedforsecurity=False).hexdigest()
    if actual_md5 != DATA_MD5:
        raise SystemExit(
            f"Expected {DATA_VERSION} (MD5 {DATA_MD5}), found MD5 {actual_md5}. "
            "Run: uv run --locked dvc repro"
        )
    return pd.read_csv(BytesIO(csv_bytes))


def get_git_tags() -> dict[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.PIPE
        ).strip()
        status = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.PIPE,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit("Run from a Git checkout to record the training commit.") from None
    return {"git_commit": commit, "git_dirty": str(bool(status)).lower()}


def configure_tracking(experiment_name: str = EXPERIMENT_NAME) -> str:
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(TRACKING_DIR / 'tracking.db').as_posix()}")
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None:
        return experiment.experiment_id
    try:
        return client.create_experiment(experiment_name, (TRACKING_DIR / "runs").as_uri())
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        # A concurrent invocation may have created the experiment after the lookup.
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise
        return experiment.experiment_id


def save_model(pipeline: Pipeline, features: pd.DataFrame, model_path: Path) -> None:
    sample = features.head()
    signature = infer_signature(sample, pipeline.predict(sample))
    # The forest is fitted locally above; allow only its scikit-learn tree representation.
    trusted_types = (
        ["sklearn.tree._tree.Tree"] if isinstance(pipeline[-1], RandomForestClassifier) else None
    )
    mlflow.sklearn.save_model(
        pipeline,
        str(model_path),
        signature=signature,
        serialization_format="skops",
        skops_trusted_types=trusted_types,
    )


def log_model(pipeline: Pipeline, features: pd.DataFrame) -> None:
    with TemporaryDirectory() as output:
        model_path = Path(output) / "model"
        save_model(pipeline, features, model_path)
        mlflow.log_artifacts(str(model_path), artifact_path="model")


def main() -> None:
    data = load_data()
    git_tags = get_git_tags()
    features = data.drop(columns="y")
    target = data["y"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )
    tags = {
        "data_version": DATA_VERSION,
        "data_md5": DATA_MD5,
        "split_sha256": sha256(x_test.index.to_numpy(dtype="<i8").tobytes()).hexdigest(),
        "batch_id": uuid4().hex,
        **git_tags,
    }
    classifiers = (
        ("baseline", LogisticRegression(max_iter=1000)),
        ("logreg_balanced", LogisticRegression(max_iter=1000, class_weight="balanced")),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    )
    experiment_id = configure_tracking()
    print(f"Experiment {EXPERIMENT_NAME!r}, batch {tags['batch_id']}", flush=True)
    for name, classifier in classifiers:
        with mlflow.start_run(experiment_id=experiment_id, run_name=name, tags=tags) as run:
            mlflow.log_params(
                {
                    "model_type": type(classifier).__name__,
                    "test_size": TEST_SIZE,
                    "split_seed": RANDOM_STATE,
                    "decision_threshold": 0.5,
                    "train_rows": len(x_train),
                    "test_rows": len(x_test),
                    **classifier.get_params(deep=False),
                }
            )
            model = build_pipeline(classifier, x_train).fit(x_train, y_train)
            probabilities = model.predict_proba(x_test)[:, 1]
            predictions = probabilities > 0.5
            metrics = {
                "average_precision": average_precision_score(y_test, probabilities),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
            }
            mlflow.log_metrics(metrics)
            log_model(model, x_test)
        print(f"{name} ({run.info.run_id}): average_precision={metrics['average_precision']:.6f}")


if __name__ == "__main__":
    main()
