"""Reusable training partitions and holdout evaluation."""
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .common import CFG, database
from .features import vectorizer


def tickets() -> pd.DataFrame:
    """Read a stable ordering of all independently labeled tickets."""
    with database() as db:
        return pd.read_sql_query("SELECT * FROM tickets ORDER BY id", db).set_index("id")


def partition(rows: pd.DataFrame) -> tuple:
    """Reserve a stratified holdout before fitting any vocabulary."""
    return train_test_split(rows, stratify=rows["product"], test_size=CFG["holdout"],
                            random_state=CFG["seed"])


def pipeline(estimator: BaseEstimator | None = None) -> Pipeline:
    """Build a sparse text classifier, defaulting to Naive Bayes."""
    if estimator is None:
        estimator = MultinomialNB()
    return Pipeline([("text", vectorizer()), ("model", estimator)])


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict:
    """Measure macro-F1 and label-ordered per-class and confusion statistics."""
    pred = model.predict(test.text)
    labels = model.classes_.tolist()
    return {"macro_f1": f1_score(test["product"], pred, average="macro"),
            "labels": labels,
            "report": classification_report(test["product"], pred, labels=labels,
                                            output_dict=True, zero_division=0),
            "matrix": confusion_matrix(test["product"], pred, labels=labels).tolist()}
