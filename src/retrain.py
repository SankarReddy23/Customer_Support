"""Process outstanding drift decisions using verified labels and a fixed holdout."""
import os

from .artifacts import active, publish
from .baseline import evaluate, tickets
from .common import database
from .train import compare


def retrain() -> str:
    """Promote only a strict improvement over the incumbent on identical tickets."""
    with database() as db:
        if os.getenv("PGHOST"):
            db.execute("SELECT pg_advisory_xact_lock(821092)")
        else:
            db.execute("BEGIN IMMEDIATE")
        incumbent, meta = active()
        pending = db.execute("SELECT max(id) FROM drift WHERE version=? AND flagged=1 "
                             "AND handled=0", (meta["version"],)).fetchone()[0]
        if pending is None:
            return "No pending drift flag."
        rows = tickets()
        holdout = rows.loc[meta["holdout_ids"]]
        train = rows.drop(index=holdout.index)
        model, report = compare(train, holdout)
        old = evaluate(incumbent, holdout)["macro_f1"]
        promoted = report["final"]["macro_f1"] > old
        if promoted:
            publish(model, report, train, holdout)
        db.execute("UPDATE drift SET handled=1 WHERE version=? AND id<=?",
                   (meta["version"], pending))
        return "Promoted new model." if promoted else "Retained incumbent."


if __name__ == "__main__":
    print(retrain())
