# Calgary daily temperature forecast

A small machine learning system that runs itself. Every night a scheduled GitHub Actions job:

1. **Ingests** yesterday's Calgary weather from the free [Open-Meteo](https://open-meteo.com) API
2. **Scores** the forecast it made yesterday against what actually happened
3. **Checks for drift**: is the live model getting worse than it was in testing?
4. **Retrains** when needed, and only puts a new model live if it passes a quality gate
5. **Predicts** today's mean temperature and saves the prediction
6. **Commits** the updated database and models back to this repo

A Streamlit dashboard reads the same database and shows forecasts against actuals, rolling error, model history and every run.

The point is not to beat Environment Canada. Their forecasts use physics models and far more data. The point is to show the parts most portfolio projects skip: scheduled data, honest testing against baselines, monitoring and retraining without a human in the loop.

## How it fits together

```
 GitHub Actions (cron, 08:30 UTC daily)
            │
            ▼
 ┌──────────────────┐   Open-Meteo archive (first run: 2010 to now)
 │ pipeline/ingest  │◄─ Open-Meteo forecast API (last 10 days, every run)
 └────────┬─────────┘
          ▼
 ┌──────────────────┐
 │ data/weather.db  │  SQLite: observations, predictions, models, runs
 └────────┬─────────┘
          ▼
 ┌──────────────────┐   live error over the last 21 days
 │ pipeline/monitor │── vs error the model had in testing
 └────────┬─────────┘
          │ retrain?  (no model / model 30+ days old / drift)
          ▼
 ┌──────────────────┐   ridge vs boosted trees, tested on newest year,
 │ pipeline/model   │── must beat persistence by 0.1 °C MAE to go live
 └────────┬─────────┘
          ▼
   prediction for today ──► dashboard/app.py (Streamlit)
```

## Design decisions, and why

**The target.** Today's mean temperature, predicted from weather up to and including yesterday. The job runs at about 1:30 am Calgary time, so yesterday is complete and nothing from the day being predicted can leak into its own features. `tests/test_pipeline.py` checks this.

**Baselines first.** A model's error means nothing on its own. Every model is compared with two dumb forecasts:
* *persistence*: today will be the same as yesterday
* *climatology*: today will be the long run average for this date

Persistence is hard to beat for next day temperature, because weather has memory. Chinooks make Calgary harder still. If the model can't beat persistence, it doesn't ship.

**Testing on the future, not a random split.** The newest 365 days are held back. A random split would let the model train on days after the ones it's tested on, which flatters the score. Weather data is a time series, so the test set has to come after the training set.

**Two algorithms compete.** Ridge regression and gradient boosted trees are both trained and tested each time. The lower holdout error wins. Ridge often wins on this kind of data, which is a useful lesson: the fancier model is not automatically better.

**Refit after testing.** Once a model passes the gate, it is refit on every row, including the test year, so the live model has seen the most recent weather.

**When to retrain.** Three triggers, in `pipeline/monitor.py`:
* there is no live model yet
* the live model is 30 or more days old
* *drift*: over the last 21 scored days, the live MAE is more than 1.3 times the MAE it had in testing (needs at least 14 scored days to judge)

Every retrain is logged with its reason in the `models` table, whether the new model was promoted or rejected.

**SQLite committed to git.** Simple and free, with no secrets to manage, and the whole history is versioned. It would not scale to millions of rows or many writers. The next step up would be Postgres (Supabase or Neon free tier) with the connection string stored as a GitHub secret.

**Late data.** Every run pulls the last 10 days again and overwrites them, so if the source corrects a value, the database picks it up. If the job misses several days, the gap is filled from the archive.

## Run it yourself

```bash
pip install -r requirements.txt
pytest                          # runs on made up weather, no internet needed
python -m pipeline.run          # one daily run (first run downloads history)
python -m pipeline.run --retrain
streamlit run dashboard/app.py
```

To trigger the job on GitHub without waiting for the schedule: **Actions → daily pipeline → Run workflow**.

## Project layout

| Path | What it does |
|---|---|
| `pipeline/config.py` | Every setting: location, schedule rules, thresholds |
| `pipeline/ingest.py` | Pulls data from Open-Meteo, with retries |
| `pipeline/db.py` | SQLite schema and helpers |
| `pipeline/features.py` | Lags, rolling means, season; only past days |
| `pipeline/model.py` | Train, test against baselines, gate, save |
| `pipeline/monitor.py` | Score past forecasts, decide whether to retrain |
| `pipeline/run.py` | The daily job, step by step |
| `dashboard/app.py` | Streamlit dashboard |
| `tests/` | Leakage, missing days, full runs, drift and age triggers |
| `.github/workflows/daily.yml` | The schedule |

## Ideas for extending it

* Predict 3 days ahead instead of 1, and see how fast the error grows
* Add Environment Canada's own forecast as a feature or a third baseline
* Track input drift too (are the features themselves shifting?), not only the error
* Send a Slack or email alert when a candidate model is rejected
