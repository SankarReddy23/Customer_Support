"""Shared configuration, artifact locations and database access."""
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.yaml").read_text())
MODELS = ROOT / CFG["models"]


@contextmanager
def database() -> Iterator[sqlite3.Connection]:
    """Commit successful operations and always close the connection."""
    if os.getenv("PGHOST"):
        import psycopg
        from .postgres import Postgres

        with psycopg.connect() as conn:
            yield Postgres(conn)
        return
    db = sqlite3.connect(os.getenv("TICKET_DB", ROOT / CFG["db"]), timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize() -> None:
    """Create persistent storage shared by the offline and serving jobs."""
    with database() as db:
        serial = "BIGSERIAL" if os.getenv("PGHOST") else "INTEGER"
        schema = f"""
            CREATE TABLE IF NOT EXISTS tickets (
                id TEXT PRIMARY KEY, text TEXT NOT NULL,
                product TEXT NOT NULL, received TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS predictions (
                id {serial} PRIMARY KEY, hash TEXT NOT NULL, category TEXT NOT NULL,
                confidence REAL NOT NULL, version TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS clusters (
                ticket_id TEXT PRIMARY KEY, cluster INTEGER, name TEXT);
            CREATE TABLE IF NOT EXISTS drift (
                id {serial} PRIMARY KEY, version TEXT, end_id INTEGER,
                divergence REAL, flagged INTEGER, handled INTEGER DEFAULT 0,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, UNIQUE(version,end_id));
        """
        for query in schema.split(";"):
            if query.strip():
                db.execute(query)
        expression = "md5(text)" if os.getenv("PGHOST") else "text"
        db.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ticket_text ON tickets ({expression})")
