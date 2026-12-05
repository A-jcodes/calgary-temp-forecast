"""Score past predictions against what actually happened, and decide whether
the live model needs replacing."""

from datetime import datetime, timezone

import pandas as pd

from . import config


def scored_predictions(conn) -> pd.DataFrame:
    """Every prediction whose day has now been observed, with its error."""
    df = pd.read_sql(
        """
        SELECT p.target_date, p.model_version, p.predicted, p.persistence,
               o.temp_mean AS actual
        FROM predictions p JOIN observations o ON o.date = p.target_date
        ORDER BY p.target_date
        """,
        conn,
    )
    df["target_date"] = pd.to_datetime(df["target_date"])
    df["model_error"] = (df["predicted"] - df["actual"]).abs()
    df["persistence_error"] = (df["persistence"] - df["actual"]).abs()
    return df


def live_mae(conn, version: str) -> tuple[float | None, int]:
    """MAE of one model over the recent window, and how many days that covers."""
    df = scored_predictions(conn)
    df = df[df["model_version"] == version].tail(config.DRIFT_WINDOW_DAYS)
    if df.empty:
        return None, 0
    return float(df["model_error"].mean()), int(len(df))


def retrain_reason(conn, champ: dict | None, now: datetime | None = None) -> str | None:
    """Return why we should retrain, or None if the live model is fine."""
    if champ is None:
        return "no model yet"

    now = now or datetime.now(timezone.utc)
    age = (now - datetime.fromisoformat(champ["trained_at"])).days
    if age >= config.MAX_MODEL_AGE_DAYS:
        return f"model is {age} days old"

    mae, n = live_mae(conn, champ["version"])
    if mae is not None and n >= config.DRIFT_MIN_SCORED:
        limit = config.DRIFT_RATIO * champ["holdout_mae"]
        if mae > limit:
            return f"drift: live MAE {mae:.2f} over {n} days > limit {limit:.2f}"
    return None
