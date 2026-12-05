"""Tests run on made up weather, so they need no internet."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from pipeline import config, db, features, monitor, run


def fake_weather(start: str, end: str, seed: int = 0, shift: float = 0.0) -> pd.DataFrame:
    """Seasonal cycle plus day to day memory, roughly like Calgary."""
    dates = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    season = 5 + 13 * np.sin(2 * np.pi * (dates.dayofyear - 105) / 365.25)
    noise = np.zeros(len(dates))
    for i in range(1, len(dates)):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 3)
    mean = season + noise + shift
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "temp_mean": mean.round(1),
        "temp_max": (mean + 5).round(1),
        "temp_min": (mean - 5).round(1),
        "precip": rng.gamma(0.5, 2, len(dates)).round(1),
        "wind_max": rng.uniform(5, 40, len(dates)).round(1),
        "source": "fake",
        "fetched_at": "2026-01-01T00:00:00+00:00",
    })


@pytest.fixture
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "weather.db")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    return tmp_path


def make_fetch(history: pd.DataFrame):
    def fetch(latest, today):
        upto = history[history["date"] < today.isoformat()]
        return upto if latest is None else upto[upto["date"] > latest]
    return fetch


def test_features_use_only_past_days():
    obs = fake_weather("2020-01-01", "2020-03-01")
    obs["date"] = pd.to_datetime(obs["date"])
    rows = features.build(obs)
    day = pd.Timestamp("2020-02-10")
    assert rows.loc[day, "lag1"] == obs.set_index("date").loc[day - pd.Timedelta(days=1), "temp_mean"]
    # Today's own temperature must not appear in its features
    assert rows.loc[day, "temp_mean"] not in rows.loc[day, features.FEATURES].to_numpy()


def test_features_respect_missing_days():
    obs = fake_weather("2020-01-01", "2020-01-20")
    obs = obs[obs["date"] != "2020-01-10"]
    obs["date"] = pd.to_datetime(obs["date"])
    rows = features.build(obs)
    assert np.isnan(rows.loc[pd.Timestamp("2020-01-11"), "lag1"])


def test_first_run_trains_and_predicts(tmp_store):
    history = fake_weather("2015-01-01", "2026-12-31")
    summary = run.run(today=date(2026, 6, 1), fetch=make_fetch(history))
    assert summary["action"] == "retrained and promoted"
    assert summary["candidate"]["holdout_mae"] < summary["candidate"]["persistence_mae"]
    assert list(summary["predictions"]) == ["2026-06-01"]
    assert (tmp_store / "models" / "champion.json").exists()


def test_daily_runs_score_and_do_not_retrain_early(tmp_store):
    history = fake_weather("2015-01-01", "2026-12-31")
    fetch = make_fetch(history)
    run.run(today=date(2026, 6, 1), fetch=fetch)
    for offset in range(1, 6):
        summary = run.run(today=date(2026, 6, 1) + timedelta(days=offset), fetch=fetch)
        assert summary["retrain_reason"] is None
    with db.connect() as conn:
        scored = monitor.scored_predictions(conn)
    assert len(scored) == 5
    assert scored["model_error"].mean() < 6


def test_drift_triggers_retrain(tmp_store):
    with db.connect() as conn:
        champ = {"version": "v1", "holdout_mae": 1.0,
                 "trained_at": datetime.now(timezone.utc).isoformat()}
        days = pd.date_range("2026-05-01", periods=20).strftime("%Y-%m-%d")
        for d in days:
            conn.execute("INSERT INTO observations VALUES (?,10,15,5,0,10,'t','t')", (d,))
            conn.execute("INSERT INTO predictions VALUES (?, 'v1', 14, 10, 't')", (d,))
        reason = monitor.retrain_reason(conn, champ)
    assert reason and reason.startswith("drift")


def test_old_model_triggers_retrain(tmp_store):
    old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    with db.connect() as conn:
        reason = monitor.retrain_reason(conn, {"version": "v1", "holdout_mae": 1, "trained_at": old})
    assert reason == "model is 40 days old"
