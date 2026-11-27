"""Download a bounded historical CFPB cohort or import another labeled CSV."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from .common import CFG, ROOT, database, initialize

COLUMNS = {"Complaint ID": "id", "Consumer complaint narrative": "text",
           "Product": "product", "Date received": "received"}


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep unique labeled narratives with valid dates and complaint IDs."""
    frame = frame.rename(columns=lambda key: key.replace("_", " "))
    rows = frame[list(COLUMNS)].rename(columns=COLUMNS).dropna().copy()
    for col in rows:
        rows[col] = rows[col].astype(str).str.strip()
    rows = rows.loc[rows.ne("").all(axis=1)].copy()
    rows["received"] = pd.to_datetime(rows.received, errors="coerce").dt.strftime("%Y-%m-%d")
    return rows.dropna().drop_duplicates("id").drop_duplicates("text")


def ingest(path: Path) -> int:
    """Load eligible rows idempotently. Preserve the deployed class vocabulary."""
    initialize()
    rows = clean(pd.read_csv(path, dtype=str))
    with database() as db:
        products = [r[0] for r in db.execute("SELECT DISTINCT product FROM tickets")]
        if not products:
            products = rows["product"].value_counts().head(CFG["categories"]).index
        rows = rows[rows["product"].isin(products)]
        if path.resolve() == (ROOT / CFG["raw"]).resolve():
            rows = pd.concat([group.sample(min(len(group), CFG["per_class_cap"]),
                                           random_state=CFG["seed"])
                              for _, group in rows.groupby("product")])
        cursor = db.executemany("INSERT INTO tickets VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                                rows.itertuples(index=False, name=None))
        return cursor.rowcount


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    raw = args.csv or ROOT / CFG["raw"]
    if not raw.exists() and args.csv is None:
        raw.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(CFG["archive"], timeout=180) as response:
            payload = response.read()
        temp = raw.with_suffix(".part")
        temp.write_bytes(payload)
        clean(pd.read_csv(temp, nrows=2))
        temp.replace(raw)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    if args.csv is None and digest != CFG["archive_sha256"]:
        raise ValueError("Archive checksum differs from the pinned training snapshot.")
    print("SHA256", digest)
    print("Inserted", ingest(raw))
