"""Central configuration for RestockIQ."""

from pathlib import Path

# Repo root (this file lives in app/)
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"

RAW_CALENDAR = RAW_DIR / "calendar.csv"
RAW_PRICES = RAW_DIR / "sell_prices.csv"
RAW_SALES = RAW_DIR / "sales_train_evaluation.csv"

FEATURES_PARQUET = DATA_DIR / "features.parquet"          # intermediate, gitignored
SALES_WIDE_NPY = DATA_DIR / "sales_wide.npy"              # intermediate, gitignored
SERIES_META_PARQUET = DATA_DIR / "series_meta.parquet"    # intermediate, gitignored
DAY_MAP_PARQUET = DATA_DIR / "day_map.parquet"            # intermediate, gitignored
FORECASTS_PARQUET = DATA_DIR / "forecasts.parquet"        # shipped with the app
BACKTEST_SUMMARY_JSON = DATA_DIR / "backtest_summary.json"  # shipped with the app
BACKTEST_PER_SKU_PARQUET = DATA_DIR / "backtest_per_sku.parquet"  # shipped with the app

# M5 dimensions
N_DAYS = 1941                 # d_1 .. d_1941 in sales_train_evaluation.csv
HOLDOUT_DAYS = 28             # final 28 days = validation + backtest window
TRAIN_END_D = N_DAYS - HOLDOUT_DAYS  # last training day: d_1913

# Feature windows
LAGS = (7, 14, 28)
ROLL_MEAN_WINDOWS = (7, 28)
ROLL_STD_WINDOW = 28

# Training scope: first d_ index included in training rows. 1 = full history.
# If full-data training is too slow, 1000 is the documented fallback (see DECISIONS.md).
SCOPE_START_D = 1

# Reproducibility
RANDOM_SEED = 42

# Inventory assumptions (defaults; overridable per API request)
DEFAULT_SERVICE_LEVEL = 0.95
DEFAULT_LEAD_TIME_DAYS = 7
DEFAULT_CURRENT_INVENTORY = 0.0
