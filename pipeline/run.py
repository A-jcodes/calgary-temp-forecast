"""Daily job: ingest, score, check drift, retrain if needed, predict today.

Run:  python -m pipeline.run
"""

import argparse
import logging
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from . import config, db, features, ingest, model, monitor

log = logging.getLogger("pipeline")


def local_today() -> date:
    return datetime.now(ZoneInfo(config.TIMEZONE)).date()


def run(today: date | None = None, fetch=ingest.pull, force_retrain: bool = False) -> dict:
    today = today or local_today()
    summary = {"today": today.isoformat()}

    with db.connect() as conn:
        # 1. Ingest
        latest = conn.execute("SELECT MAX(date) FROM observations").fetchone()[0]
        new = fetch(latest, today)
        summary["rows_ingested"] = db.upsert_observations(conn, new)
        log.info("Ingested %s rows (latest stored was %s)", summary["rows_ingested"], latest)

        obs = db.read_observations(conn)
        last_obs = obs["date"].max().date()

        # 2 and 3. Score the live model and decide whether to retrain
        champ = db.champion(conn)
        reason = "manual retrain" if force_retrain else monitor.retrain_reason(conn, champ)
        if champ:
            summary["live_mae"], summary["scored_days"] = monitor.live_mae(conn, champ["version"])
        summary["retrain_reason"] = reason

        # 4. Retrain
        action = "predicted"
        if reason:
            log.info("Retraining: %s", reason)
            candidate, scores = model.train_candidate(features.training_rows(obs))
            version = model.save(candidate, scores, reason, conn)
            log.info("Candidate %s: MAE %.2f vs persistence %.2f, passed=%s",
                     version, scores["holdout_mae"], scores["persistence_mae"],
                     scores["passed_gate"])
            summary["candidate"] = {"version": version, **scores}
            if scores["passed_gate"]:
                action = "retrained and promoted"
                champ = db.champion(conn)
            else:
                action = "retrained, candidate rejected"

        # 5. Predict every day from the last observation through today
        if champ is None:
            raise RuntimeError("No model passed the gate; nothing to predict with.")
        live = model.load(champ["version"])
        ahead = (today - last_obs).days
        rows = features.build(obs, extra_days=max(ahead, 1)).tail(max(ahead, 1))
        rows = rows.dropna(subset=["lag1"])  # a day needs yesterday's weather
        made_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        preds = live.predict(rows[features.FEATURES].fillna(rows[features.FEATURES].mean()))
        for target, pred, persist in zip(rows.index, preds, rows["lag1"]):
            conn.execute(
                "INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?)",
                (str(target.date()), champ["version"], round(float(pred), 2),
                 float(persist), made_at),
            )
        summary["predictions"] = {str(t.date()): round(float(p), 1) for t, p in zip(rows.index, preds)}
        summary["model"] = champ["version"]

        conn.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?)",
            (made_at, summary["rows_ingested"], summary.get("live_mae"),
             reason, action, f"model {champ['version']}"),
        )
        summary["action"] = action

    log.info("Done: %s", summary)
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="force a retrain")
    args = parser.parse_args()
    run(force_retrain=args.retrain)


if __name__ == "__main__":
    main()
