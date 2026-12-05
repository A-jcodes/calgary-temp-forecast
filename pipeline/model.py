"""Train, test and store models.

Each model is tested on the newest year of data, which it never saw while
training, and compared with two simple baselines:

  persistence:  tomorrow's mean temperature = today's
  climatology:  tomorrow = the average for that calendar day in training years

Two algorithms compete: a linear model (ridge regression) and gradient boosted
trees. The one with the lower holdout error wins. It only goes live if it also
beats persistence by a clear margin. After it passes, it is refit on all the
data, including the test year, before saving.
"""

import json
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import FEATURES, TARGET


CANDIDATES = {
    "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "boosted_trees": lambda: HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.03, max_depth=3,
        min_samples_leaf=50, random_state=0,
    ),
}


def climatology(train: pd.DataFrame, test_index: pd.DatetimeIndex) -> np.ndarray:
    by_doy = train[TARGET].groupby(train.index.dayofyear).mean()
    return by_doy.reindex(test_index.dayofyear).fillna(train[TARGET].mean()).to_numpy()


def evaluate(rows: pd.DataFrame) -> dict:
    """Train on everything before the holdout year, score on the holdout year."""
    cutoff = rows.index.max() - pd.Timedelta(days=config.HOLDOUT_DAYS)
    train, test = rows[rows.index <= cutoff], rows[rows.index > cutoff]
    if len(train) < config.MIN_TRAIN_ROWS or len(test) < 30:
        raise ValueError(f"Not enough data: {len(train)} train rows, {len(test)} test rows")

    y = test[TARGET].to_numpy()
    maes = {
        name: float(mean_absolute_error(
            y, build().fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])))
        for name, build in CANDIDATES.items()
    }
    best = min(maes, key=maes.get)
    return {
        "algorithm": best,
        "holdout_mae": maes[best],
        "all_candidates": {k: round(v, 3) for k, v in maes.items()},
        "persistence_mae": float(mean_absolute_error(y, test["lag1"])),
        "climatology_mae": float(mean_absolute_error(y, climatology(train, test.index))),
        "holdout_start": str(test.index.min().date()),
    }


def train_candidate(rows: pd.DataFrame):
    scores = evaluate(rows)
    gain = scores["persistence_mae"] - scores["holdout_mae"]
    scores["passed_gate"] = bool(gain >= config.MIN_GAIN_OVER_PERSISTENCE)
    final = CANDIDATES[scores["algorithm"]]().fit(rows[FEATURES], rows[TARGET])
    scores["n_train_rows"] = int(len(rows))
    scores["train_end"] = str(rows.index.max().date())
    return final, scores


def save(model, scores: dict, reason: str, conn) -> str:
    now = datetime.now(timezone.utc)
    version = now.strftime("v%Y%m%d_%H%M%S")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    promoted = int(scores["passed_gate"])
    if promoted:
        with open(config.MODEL_DIR / f"{version}.pkl", "wb") as f:
            pickle.dump(model, f)
        (config.MODEL_DIR / "champion.json").write_text(
            json.dumps({"version": version, **scores}, indent=2) + "\n"
        )
    conn.execute(
        "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?)",
        (version, now.isoformat(timespec="seconds"), scores["algorithm"], scores["train_end"],
         scores["n_train_rows"], scores["holdout_mae"], scores["persistence_mae"],
         scores["climatology_mae"], promoted, reason),
    )
    return version


def load(version: str):
    with open(config.MODEL_DIR / f"{version}.pkl", "rb") as f:
        return pickle.load(f)
