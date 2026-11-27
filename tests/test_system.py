"""Offline regression tests with a disposable database and fitted pipeline."""
import io

import pandas as pd
import pytest

from src.api import create_app
from src.baseline import pipeline
from src.common import database
from src.features import vectorizer
from src.ingestion import COLUMNS, clean
from src.monitor import divergence, shifted


def test_clean():
    rows = [[1, " loan denied ", "Loan", "2020-01-01"],
            [1, " loan denied ", "Loan", "2020-01-01"],
            [2, None, "Loan", "2020-01-01"], [3, "  ", "Loan", "2020-01-01"],
            [4, "loan denied", "Loan", "2020-01-02"]]
    result = clean(pd.DataFrame(rows, columns=COLUMNS))
    assert result.text.tolist() == ["loan denied"]


def test_features():
    tfidf = vectorizer().fit(["credit card", "student loan"])
    assert tfidf.transform(["unknown", "loan"]).shape == (2, 4)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKET_DB", str(tmp_path / "test.db"))
    model = pipeline().fit(["loan payment", "credit report", "card fee"], ["Loan", "Report", "Card"])
    return create_app((model, {"version": "fixture"})).test_client()


def test_predict(client):
    result = client.post("/predict", json={"text": "loan"}).get_json()
    assert set(result) == {"category", "confidence", "top_3"}
    assert result["category"] == result["top_3"][0]["category"]
    assert len(result["top_3"]) == 3 and 0 <= result["confidence"] <= 1
    with database() as db:
        assert len(db.execute("SELECT hash FROM predictions").fetchone()[0]) == 64


@pytest.mark.parametrize("body", [{"text": ""}, {"text": " "}, [], {"text": 2}])
def test_bad_request(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_batch(client):
    response = client.post("/batch", data={"file": (io.BytesIO(b"text\nloan\ncard\n"), "x.csv")})
    assert response.status_code == 200 and len(response.data.splitlines()) == 3
    invalid = client.post("/batch", data={"file": (io.BytesIO(b"other\nloan\n"), "x.csv")})
    assert invalid.status_code == 400


def test_drift():
    assert shifted({"card": 1}, {"loan": 1}, 0.1)
    assert divergence({"card": 1}, {"loan": 1}) == pytest.approx(1)
    assert not shifted({"card": 1}, {"card": 4}, 0.1)
