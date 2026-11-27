"""Export Power BI aggregates, optionally replaying the holdout as demo traffic."""
import argparse

import pandas as pd

from .artifacts import active
from .baseline import tickets
from .common import ROOT, database
from .predict import predict


def export(replay_holdout: bool = False) -> None:
    """Save monthly category counts, cluster sizes and confidence histograms."""
    if replay_holdout:
        model, meta = active()
        rows = tickets().loc[meta["holdout_ids"]]
        predict(model, meta["version"], rows.text.tolist())
    bins = " ".join(f"WHEN confidence < {i / 10} THEN {i - 1}" for i in range(1, 10))
    queries = {
        "category_volume_by_month": (
            "SELECT substr(received,1,7) AS month, product, count(*) AS tickets "
            "FROM tickets GROUP BY 1,2 ORDER BY 1,2"),
        "cluster_sizes": (
            "SELECT cluster,name,count(*) AS tickets FROM clusters GROUP BY 1,2 ORDER BY 1"),
        "prediction_confidence": (
            f"SELECT version, CASE {bins} ELSE 9 END AS bin, "
            "count(*) AS predictions FROM predictions GROUP BY 1,2 ORDER BY 1,2")}
    out = ROOT / "reports/powerbi"
    out.mkdir(parents=True, exist_ok=True)
    with database() as db:
        for name, query in queries.items():
            cursor = db.execute(query)
            frame = pd.DataFrame.from_records(cursor.fetchall(),
                                              columns=[c[0] for c in cursor.description])
            if name == "prediction_confidence":
                frame["lower_bound"] = frame.bin / 10
                frame["upper_bound"] = (frame.bin + 1) / 10
            frame.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-holdout", action="store_true")
    export(parser.parse_args().replay_holdout)
