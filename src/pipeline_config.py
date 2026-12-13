"""Shared paths and stage configuration for the DVC pipeline."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "split"
MODEL = ROOT / "artifacts" / "hw-4" / "model.pkl"
METRICS = MODEL.with_name("metrics.json")


def stage_params(stage: str) -> dict:
    with (ROOT / "params.yaml").open(encoding="utf-8") as source:
        return yaml.safe_load(source)[stage]
