"""SQLite storage. One file, committed back to the repo by the daily job."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    date        TEXT PRIMARY KEY,
    temp_mean   REAL,
    temp_max    REAL,
    temp_min    REAL,
    precip      REAL,
    wind_max    REAL,
    source      TEXT,
    fetched_at  TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    target_date    TEXT,
    model_version  TEXT,
    predicted      REAL,
    persistence    REAL,
    made_at        TEXT,
    PRIMARY KEY (target_date, model_version)
);
CREATE TABLE IF NOT EXISTS models (
    version           TEXT PRIMARY KEY,
    trained_at        TEXT,
    algorithm         TEXT,
    train_end         TEXT,
    n_train_rows      INTEGER,
    holdout_mae       REAL,
    persistence_mae   REAL,
    climatology_mae   REAL,
    promoted          INTEGER,
    reason            TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_at          TEXT,
    rows_ingested   INTEGER,
    live_mae        REAL,
    retrain_reason  TEXT,
    action          TEXT,
    notes           TEXT
);
"""


@contextmanager
def connect(path: Path | None = None):
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_observations(conn, df: pd.DataFrame) -> int:
    rows = df[["date", "temp_mean", "temp_max", "temp_min", "precip",
               "wind_max", "source", "fetched_at"]].itertuples(index=False)
    conn.executemany(
        "INSERT OR REPLACE INTO observations VALUES (?,?,?,?,?,?,?,?)",
        [tuple(r) for r in rows],
    )
    return len(df)


def read_observations(conn) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM observations ORDER BY date", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df


def champion(conn) -> dict | None:
    row = conn.execute(
        "SELECT version, holdout_mae, trained_at FROM models "
        "WHERE promoted = 1 ORDER BY trained_at DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    return {"version": row[0], "holdout_mae": row[1], "trained_at": row[2]}
