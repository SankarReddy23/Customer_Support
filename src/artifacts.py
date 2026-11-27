"""Version immutable model bundles and atomically switch the serving pointer."""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .common import MODELS


def active() -> tuple:
    """Load the trusted local pipeline and its matching metadata."""
    version = (MODELS / "ACTIVE").read_text().strip()
    folder = MODELS / version
    return joblib.load(folder / f"{version}.joblib"), json.loads((folder / "metrics.json").read_text())


def publish(model: Pipeline, report: dict, train: pd.DataFrame, test: pd.DataFrame) -> Path:
    """Write all files before exposing the new version to readers."""
    version = datetime.now(timezone.utc).strftime("v1-%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    folder = MODELS / version
    folder.mkdir(parents=True)
    report.update(version=version, train_size=len(train), test_size=len(test),
                  holdout_ids=test.index.tolist(),
                  distribution=train["product"].value_counts(normalize=True).to_dict())
    joblib.dump(model, folder / f"{version}.joblib", compress=3)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    card = (f"# {report['selected']} model card\n\n"
            f"Version {version}. Trained on {len(train)} labeled complaints and evaluated "
            f"on {len(test)} reserved complaints. Holdout macro-F1 "
            f"{report['final']['macro_f1']:.4f}. Baseline {report['baseline']['macro_f1']:.4f}.\n\n"
            "Use for suggested product routing with human review. Historical product names overlap. "
            "Class caps change empirical priors. Confidence is uncalibrated. "
            "See metrics.json for per-class results and the confusion matrix.\n")
    (folder / "model_card.md").write_text(card)
    pointer = MODELS / f".{version}.tmp"
    pointer.write_text(version)
    pointer.replace(MODELS / "ACTIVE")
    return folder
