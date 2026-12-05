"""Live dashboard for the Calgary temperature pipeline.

Run:  streamlit run dashboard/app.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import config  # noqa: E402

st.set_page_config(page_title="Calgary Temperature Forecast", layout="wide")
st.title("Calgary daily temperature forecast")
st.caption(
    "A model retrained automatically by a scheduled GitHub Actions job. "
    "Every morning it pulls yesterday's weather, scores its last forecast, "
    "checks for drift and predicts today's mean temperature."
)

if not config.DB_PATH.exists():
    st.warning("No data yet. The first scheduled run creates the database.")
    st.stop()

conn = sqlite3.connect(config.DB_PATH)
preds = pd.read_sql(
    """
    SELECT p.target_date, p.model_version, p.predicted, p.persistence, o.temp_mean AS actual
    FROM predictions p LEFT JOIN observations o ON o.date = p.target_date
    ORDER BY p.target_date
    """,
    conn,
    parse_dates=["target_date"],
)
models = pd.read_sql("SELECT * FROM models ORDER BY trained_at DESC", conn)
runs = pd.read_sql("SELECT * FROM runs ORDER BY run_at DESC LIMIT 30", conn)
obs = pd.read_sql("SELECT date, temp_mean FROM observations ORDER BY date", conn,
                  parse_dates=["date"])
conn.close()

latest = preds.iloc[-1] if not preds.empty else None
champ = models[models["promoted"] == 1].head(1)
scored = preds.dropna(subset=["actual"]).copy()
scored["model_error"] = (scored["predicted"] - scored["actual"]).abs()
scored["persistence_error"] = (scored["persistence"] - scored["actual"]).abs()

c1, c2, c3, c4 = st.columns(4)
if latest is not None:
    c1.metric(f"Forecast for {latest['target_date']:%a %d %b}", f"{latest['predicted']:.1f} °C")
if not scored.empty:
    recent = scored.tail(config.DRIFT_WINDOW_DAYS)
    c2.metric(f"Live MAE, last {len(recent)} days", f"{recent['model_error'].mean():.2f} °C")
    c3.metric("Persistence MAE, same days", f"{recent['persistence_error'].mean():.2f} °C")
if not champ.empty:
    row = champ.iloc[0]
    c4.metric("Live model", row["algorithm"], help=row["version"])

st.subheader("Forecast vs actual")
if scored.empty:
    st.info("Forecasts get scored the day after they're made. Check back tomorrow.")
else:
    chart = scored.set_index("target_date")[["actual", "predicted", "persistence"]].tail(120)
    st.line_chart(chart)

    st.subheader("Rolling error")
    roll = scored.set_index("target_date")[["model_error", "persistence_error"]]
    roll = roll.rolling(config.DRIFT_WINDOW_DAYS, min_periods=3).mean()
    if not champ.empty:
        roll["drift limit"] = config.DRIFT_RATIO * champ.iloc[0]["holdout_mae"]
    st.line_chart(roll)
    st.caption(
        f"If the model's {config.DRIFT_WINDOW_DAYS} day error crosses the drift limit "
        f"({config.DRIFT_RATIO} times its test error), the next run retrains it."
    )

st.subheader("Model history")
st.dataframe(
    models[["version", "trained_at", "algorithm", "holdout_mae", "persistence_mae",
            "climatology_mae", "promoted", "reason"]].round(3),
    hide_index=True, width="stretch",
)

st.subheader("Recent runs")
st.dataframe(runs, hide_index=True, width="stretch")

with st.expander("Raw history"):
    st.line_chart(obs.set_index("date")["temp_mean"].tail(730))
    st.caption(f"{len(obs):,} days stored, {obs['date'].min():%Y-%m-%d} to {obs['date'].max():%Y-%m-%d}.")
