"""Every setting the pipeline uses, in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "weather.db"
MODEL_DIR = ROOT / "models"

# Calgary city centre
LATITUDE = 51.0447
LONGITUDE = -114.0719
TIMEZONE = "America/Edmonton"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]
HISTORY_START = "2010-01-01"   # first day pulled on the very first run
RECENT_DAYS = 10               # days re-pulled every run, so late corrections land

# Model training
HOLDOUT_DAYS = 365             # newest days kept back to test a new model
MIN_TRAIN_ROWS = 730

# Retraining rules
MAX_MODEL_AGE_DAYS = 30        # retrain at least this often
DRIFT_WINDOW_DAYS = 21         # live error is measured over this many recent days
DRIFT_MIN_SCORED = 14          # need at least this many scored days to judge drift
DRIFT_RATIO = 1.3              # retrain if live MAE > 1.3 x the MAE seen in testing

# Promotion gate: a new model must beat "tomorrow = today" by at least this
# many degrees of MAE on the holdout year, or it is rejected.
MIN_GAIN_OVER_PERSISTENCE = 0.1
