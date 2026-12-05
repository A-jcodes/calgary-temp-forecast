"""Turn the daily weather table into one row per day to predict.

The row for day T only uses weather up to day T-1, so nothing from the day
being predicted leaks into its own features.
"""

import numpy as np
import pandas as pd

FEATURES = [
    "lag1", "lag2", "lag3", "lag7",
    "max_lag1", "min_lag1", "range_lag1",
    "precip_lag1", "wind_lag1",
    "change_1d", "mean_3d", "mean_7d", "mean_30d",
    "doy_sin", "doy_cos",
]
TARGET = "temp_mean"


def make_daily_index(obs: pd.DataFrame) -> pd.DataFrame:
    """Reindex to one row per calendar day so shifts mean 'days', not 'rows'."""
    obs = obs.set_index("date").sort_index()
    full = pd.date_range(obs.index.min(), obs.index.max(), freq="D")
    return obs.reindex(full)


def build(obs: pd.DataFrame, extra_days: int = 0) -> pd.DataFrame:
    """Feature table indexed by the date being predicted.

    extra_days adds rows past the last observation (with no target yet), which
    is how we get the feature row for tomorrow's forecast.
    """
    d = make_daily_index(obs)
    if extra_days:
        future = pd.date_range(d.index.max() + pd.Timedelta(days=1), periods=extra_days)
        d = pd.concat([d, pd.DataFrame(index=future)])

    t = d["temp_mean"]
    out = pd.DataFrame(index=d.index)
    out["lag1"] = t.shift(1)
    out["lag2"] = t.shift(2)
    out["lag3"] = t.shift(3)
    out["lag7"] = t.shift(7)
    out["max_lag1"] = d["temp_max"].shift(1)
    out["min_lag1"] = d["temp_min"].shift(1)
    out["range_lag1"] = out["max_lag1"] - out["min_lag1"]
    out["precip_lag1"] = d["precip"].shift(1)
    out["wind_lag1"] = d["wind_max"].shift(1)
    out["change_1d"] = out["lag1"] - out["lag2"]
    out["mean_3d"] = t.shift(1).rolling(3, min_periods=3).mean()
    out["mean_7d"] = t.shift(1).rolling(7, min_periods=5).mean()
    out["mean_30d"] = t.shift(1).rolling(30, min_periods=20).mean()
    doy = out.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out[TARGET] = t
    return out


def training_rows(obs: pd.DataFrame) -> pd.DataFrame:
    """Rows with complete features and a known answer."""
    return build(obs).dropna(subset=FEATURES + [TARGET])
