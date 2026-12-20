"""Record the DVC result in MLflow and publish the selected forest on GitLab."""

import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.experiments import (
    DATA_MD5,
    DATA_VERSION,
    configure_tracking,
    get_git_tags,
    load_data,
    save_model,
)
from src.pipeline_config import METRICS, MODEL, SPLITS, stage_params

EXPERIMENT = "bank-marketing-ci"
MODEL_NAME = "bank-marketing-random-forest"
VERSION = "0.1.0"


def gitlab_tracking() -> bool:
    """Only publish from the default branch, where protected variables are available."""
    if (
        not os.getenv("GITLAB_CI")
        or os.getenv("CI_COMMIT_BRANCH") != os.environ["CI_DEFAULT_BRANCH"]
    ):
        return False
    uri = os.getenv("MLFLOW_TRACKING_URI", "").rstrip("/")
    expected = f"{os.environ['CI_API_V4_URL']}/projects/{os.environ['CI_PROJECT_ID']}/ml/mlflow"
    if uri != expected or not os.getenv("MLFLOW_TRACKING_TOKEN"):
        raise SystemExit("Check MLFLOW_TRACKING_URI and MLFLOW_TRACKING_TOKEN in GitLab CI/CD.")
    mlflow.set_tracking_uri(uri)
    return True


def register_model(client: MlflowClient, source_id: str, package: Path, metrics: dict) -> None:
    """GitLab assigns the version its own run, separate from the experiment run."""
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(MODEL_NAME)

    try:
        version = client.get_model_version(MODEL_NAME, VERSION)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        version = client.create_model_version(
            MODEL_NAME,
            source="",
            tags={"gitlab.version": VERSION},
            description=(
                "UCI Bank Marketing, bank-full.csv (45,211 rows), data-v2. "
                "Target: term deposit subscription (y). Excludes duration and adds "
                "previously_contacted. Selected by average precision in HW3."
            ),
            await_creation_for=0,
        )

    run_id = version.run_id
    tags = client.get_run(run_id).data.tags
    if tags.get("source_run_id"):
        print(f"{MODEL_NAME} {VERSION} already published from {tags['source_run_id']}")
        return
    # A retry may need to finish uploading a partially written version.
    commit = os.environ["CI_COMMIT_SHA"]
    if tags.get("git_commit", commit) != commit:
        raise SystemExit(f"Retry the original pipeline to finish publishing {VERSION}.")
    client.set_tag(run_id, "git_commit", commit)
    client.set_tag(run_id, "data_version", DATA_VERSION)
    client.set_tag(run_id, "gitlab.CI_JOB_ID", os.environ["CI_JOB_ID"])
    for name, value in metrics.items():
        client.log_metric(run_id, name, value)
    client.log_artifacts(run_id, str(package))
    client.set_tag(run_id, "source_run_id", source_id)
    print(f"Published {MODEL_NAME} {VERSION} from {source_id}")


def main() -> None:
    publish = gitlab_tracking()
    data = load_data()  # Verify the data-v2 checksum before tagging the run.
    test = pd.read_csv(SPLITS / "test.csv")
    features = test.drop(columns="y")
    split = stage_params("split")
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    with MODEL.open("rb") as source:
        pipeline = pickle.load(source)
    if publish:
        experiment_id = mlflow.set_experiment(EXPERIMENT).experiment_id
    else:
        experiment_id = configure_tracking(EXPERIMENT)

    with TemporaryDirectory() as output:
        package = Path(output) / "model"
        save_model(pipeline, features, package)
        with mlflow.start_run(experiment_id=experiment_id, run_name="random_forest") as run:
            mlflow.set_tags({"data_version": DATA_VERSION, "data_md5": DATA_MD5, **get_git_tags()})
            if publish:
                mlflow.set_tag("gitlab.CI_JOB_ID", os.environ["CI_JOB_ID"])
                mlflow.set_tag("pipeline_url", os.environ["CI_PIPELINE_URL"])
            mlflow.log_params(
                {
                    "model_type": type(pipeline[-1]).__name__,
                    **pipeline[-1].get_params(deep=False),
                    "split_seed": split["random_state"],
                    "test_size": split["test_size"],
                    "decision_threshold": stage_params("evaluate")["threshold"],
                    "train_rows": len(data) - len(test),
                    "test_rows": len(test),
                }
            )
            mlflow.log_metrics(metrics)
            # GitLab accepts flat files at the root of the run.
            mlflow.log_artifacts(str(package))
            mlflow.log_artifact(str(METRICS))
        print(
            f"Experiment {EXPERIMENT}, run {run.info.run_id}, AP={metrics['average_precision']:.6f}"
        )
        if publish:
            register_model(MlflowClient(), run.info.run_id, package, metrics)


if __name__ == "__main__":
    main()
