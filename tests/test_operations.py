"""Regression coverage for window idempotency and strict promotion rules."""
import pandas as pd
import pytest

from src import monitor, retrain
from src.common import database, initialize


def test_monitor_window(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKET_DB", str(tmp_path / "ops.db"))
    monkeypatch.setitem(monitor.CFG, "window", 2)
    meta = {"version": "test", "distribution": {"Loan": 1}}
    monkeypatch.setattr(monitor, "active", lambda: (None, meta))
    initialize()
    assert monitor.monitor()["status"] == "insufficient data"
    with database() as db:
        db.executemany("INSERT INTO predictions(hash,category,confidence,version) VALUES (?,?,?,?)",
                       [("a", "Card", 1, "test"), ("b", "Card", 1, "test")])
    assert monitor.monitor()["flagged"]
    assert monitor.monitor()["flagged"]
    with database() as db:
        assert db.execute("SELECT count(*) FROM drift").fetchone()[0] == 1


@pytest.mark.parametrize("score,should_promote", [(0.7, True), (0.6, False), (0.5, False)])
def test_retrain_gate(tmp_path, monkeypatch, score, should_promote):
    monkeypatch.setenv("TICKET_DB", str(tmp_path / "ops.db"))
    initialize()
    with database() as db:
        db.execute("INSERT INTO drift(version,end_id,divergence,flagged) VALUES ('old',2,1,1)")
    meta = {"version": "old", "holdout_ids": ["held"]}
    monkeypatch.setattr(retrain, "active", lambda: ("old-model", meta))
    monkeypatch.setattr(retrain, "tickets", lambda: pd.DataFrame(index=["held", "original", "new"]))
    monkeypatch.setattr(retrain, "evaluate", lambda model, test: {"macro_f1": 0.6})
    published = []

    def compare(train, holdout):
        assert set(train.index) == {"original", "new"}
        assert holdout.index.tolist() == ["held"]
        return "new-model", {"final": {"macro_f1": score}}

    monkeypatch.setattr(retrain, "compare", compare)
    monkeypatch.setattr(retrain, "publish", lambda *args: published.append(args))
    retrain.retrain()
    assert bool(published) == should_promote
    assert retrain.retrain() == "No pending drift flag."
