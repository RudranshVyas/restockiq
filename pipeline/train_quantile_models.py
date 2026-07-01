"""Train THREE global LightGBM quantile models (alpha = 0.1 / 0.5 / 0.9) across all
series at once, then produce a recursive 28-day P10/P50/P90 forecast for every series.

- Time-based split, explicitly asserted: training rows end at d_1913, the holdout is
  d_1914..d_1941. Never a random row split.
- Multi-step handling: recursive with P50 feedback — lag/rolling features inside the
  holdout are computed from the model's own P50 predictions, never from actual holdout
  sales (that would leak future information into the backtest).

Writes:
    models/lgbm_p10.txt / lgbm_p50.txt / lgbm_p90.txt
    data/forecasts.parquet   (store_id, item_id, d, date, p10, p50, p90, actual)
    data/quantile_metrics.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config as cfg

QUANTILES = (0.1, 0.5, 0.9)

CATEGORICAL_FEATURES = [
    "item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name", "event_type",
]
NUMERIC_FEATURES = [
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_28",
    "sell_price", "price_change", "snap", "day_of_week", "month",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LGB_PARAMS = dict(
    objective="quantile",
    metric="quantile",
    learning_rate=0.08,
    num_leaves=128,
    min_child_samples=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    seed=cfg.RANDOM_SEED,
    verbosity=-1,
    num_threads=os.cpu_count(),
    force_row_wise=True,
)
NUM_BOOST_ROUND = 400
EARLY_STOPPING_ROUNDS = 30


def encode_categoricals(x: pd.DataFrame) -> pd.DataFrame:
    """Category dtype -> int32 codes. The pandas-categorical path inside
    lgb.Dataset was pathologically slow on ~40M rows (observed single-threaded
    for hours); plain int codes take the fast numeric path. Code<->category
    mappings come from the shared parquet dtypes, so train and predict agree."""
    x = x.copy()
    for c in CATEGORICAL_FEATURES:
        x[c] = x[c].cat.codes.astype(np.int32)
    return x


def pinball_loss(actual: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    diff = actual - pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def load_training_frame(start_d: int) -> pd.DataFrame:
    print(f"Loading features (d >= {start_d}) ...")
    df = pd.read_parquet(cfg.FEATURES_PARQUET, filters=[("d", ">=", start_d)])
    print(f"  {len(df):,} rows")
    return df


CACHE_DIR = cfg.DATA_DIR / "train_cache"


def build_cache(start_d: int) -> None:
    """One-off: build encoded train/es matrices and store as .npy so each
    per-quantile training run (kept short to fit execution time limits) can
    skip the 27M-row parquet load and feature-frame build."""
    df = load_training_frame(start_d)
    df = df[df["d"] <= cfg.TRAIN_END_D]

    es_start = cfg.TRAIN_END_D - 28 + 1
    train_mask = df["d"] < es_start
    es_mask = (df["d"] >= es_start) & (df["d"] <= cfg.TRAIN_END_D)
    assert int(df.loc[train_mask, "d"].max()) < int(df.loc[es_mask, "d"].min()), \
        "time-based split violated: training days overlap validation days"
    assert int(df.loc[es_mask, "d"].max()) <= cfg.TRAIN_END_D, \
        "validation window leaks into the holdout"
    print(f"  time split OK: train d<= {int(df.loc[train_mask, 'd'].max())}, "
          f"early-stop window d {es_start}..{cfg.TRAIN_END_D}, "
          f"holdout starts {cfg.TRAIN_END_D + 1}", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, mask in (("train", train_mask), ("es", es_mask)):
        x = encode_categoricals(df.loc[mask, FEATURES]).to_numpy(dtype=np.float32)
        y = df.loc[mask, "sales"].to_numpy(dtype=np.float32)
        np.save(CACHE_DIR / f"x_{name}.npy", x)
        np.save(CACHE_DIR / f"y_{name}.npy", y)
        print(f"  cached {name}: {x.shape}", flush=True)


def load_cache() -> tuple[lgb.Dataset, lgb.Dataset]:
    x_train = np.load(CACHE_DIR / "x_train.npy")
    y_train = np.load(CACHE_DIR / "y_train.npy")
    x_es = np.load(CACHE_DIR / "x_es.npy")
    y_es = np.load(CACHE_DIR / "y_es.npy")
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    dtrain = lgb.Dataset(x_train, label=y_train, feature_name=FEATURES,
                         categorical_feature=cat_idx, free_raw_data=True)
    des = lgb.Dataset(x_es, label=y_es, reference=dtrain, free_raw_data=True)
    return dtrain, des


def train_one(alpha: float) -> None:
    path = cfg.MODELS_DIR / f"lgbm_p{int(alpha * 100)}.txt"
    dtrain, des = load_cache()
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    booster = lgb.train(
        dict(LGB_PARAMS, alpha=alpha), dtrain, num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[des], valid_names=["es"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                   lgb.log_evaluation(100)],
    )
    booster.save_model(path, num_iteration=booster.best_iteration)
    print(f"  alpha={alpha}: {booster.num_trees()} trees "
          f"(best iter {booster.best_iteration}), {time.time() - t0:.0f}s -> {path}",
          flush=True)


def train_models(df: pd.DataFrame) -> dict[float, lgb.Booster]:
    # time-based split: internal early-stopping window = last 28 days of training data
    es_start = cfg.TRAIN_END_D - 28 + 1
    train_mask = df["d"] < es_start
    es_mask = (df["d"] >= es_start) & (df["d"] <= cfg.TRAIN_END_D)

    # EXPLICIT time-split verification (Definition of Done): every training day must
    # precede every validation day, and nothing may touch the holdout.
    assert int(df.loc[train_mask, "d"].max()) < int(df.loc[es_mask, "d"].min()), \
        "time-based split violated: training days overlap validation days"
    assert int(df.loc[es_mask, "d"].max()) <= cfg.TRAIN_END_D, \
        "validation window leaks into the holdout"
    print(f"  time split OK: train d<= {int(df.loc[train_mask, 'd'].max())}, "
          f"early-stop window d {es_start}..{cfg.TRAIN_END_D}, holdout starts {cfg.TRAIN_END_D + 1}")

    t0 = time.time()
    x_train = encode_categoricals(df.loc[train_mask, FEATURES])
    y_train = df.loc[train_mask, "sales"].astype(np.float32)
    x_es = encode_categoricals(df.loc[es_mask, FEATURES])
    y_es = df.loc[es_mask, "sales"].astype(np.float32)
    print(f"  feature frames built ({len(x_train):,} train rows), {time.time() - t0:.0f}s",
          flush=True)

    t0 = time.time()
    dtrain = lgb.Dataset(x_train, label=y_train,
                         categorical_feature=CATEGORICAL_FEATURES, free_raw_data=True)
    des = lgb.Dataset(x_es, label=y_es, reference=dtrain, free_raw_data=True)
    dtrain.construct()
    print(f"  lgb.Dataset constructed, {time.time() - t0:.0f}s", flush=True)

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models: dict[float, lgb.Booster] = {}
    for alpha in QUANTILES:
        path = cfg.MODELS_DIR / f"lgbm_p{int(alpha * 100)}.txt"
        if path.exists():
            # resume support: a previous (interrupted) run already trained this one
            models[alpha] = lgb.Booster(model_file=str(path))
            print(f"  alpha={alpha}: reusing existing {path}", flush=True)
            continue
        t0 = time.time()
        params = dict(LGB_PARAMS, alpha=alpha)
        booster = lgb.train(
            params, dtrain, num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[des], valid_names=["es"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                       lgb.log_evaluation(100)],
        )
        models[alpha] = booster
        # checkpoint immediately so progress is observable and survives interruption
        booster.save_model(path, num_iteration=booster.best_iteration)
        print(f"  alpha={alpha}: {booster.num_trees()} trees "
              f"(best iter {booster.best_iteration}), {time.time() - t0:.0f}s -> {path}",
              flush=True)
    return models


def load_holdout_static(code_to_row: np.ndarray) -> dict[int, pd.DataFrame]:
    """Per holdout day: non-lag features for all series, aligned to wide-matrix row order."""
    static = pd.read_parquet(
        cfg.FEATURES_PARQUET,
        columns=["d", "id", "sell_price", "price_change", "snap", "day_of_week",
                 "month", "event_name", "event_type",
                 "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        filters=[("d", ">", cfg.TRAIN_END_D)],
    )
    static["row"] = code_to_row[static["id"].cat.codes.to_numpy()]
    return {int(d): g.sort_values("row").reset_index(drop=True)
            for d, g in static.groupby("d", observed=True)}


def recursive_forecast(
    models: dict[float, lgb.Booster], vals: np.ndarray, code_to_row: np.ndarray,
    n_series: int,
) -> dict[float, np.ndarray]:
    """(n_series, HOLDOUT_DAYS) forecast per quantile; P50 fed back into lags."""
    per_day_static = load_holdout_static(code_to_row)
    work = vals[:, : cfg.TRAIN_END_D].astype(np.float32).copy()
    preds = {q: np.zeros((n_series, cfg.HOLDOUT_DAYS), dtype=np.float32) for q in QUANTILES}

    for step in range(cfg.HOLDOUT_DAYS):
        d = cfg.TRAIN_END_D + 1 + step
        static = per_day_static[d]
        rows = static["row"].to_numpy()
        t = work.shape[1]  # 0-based index of the day being predicted

        feat = static.drop(columns=["d", "id", "row"]).copy()
        for k in cfg.LAGS:
            feat[f"lag_{k}"] = work[rows, t - k]
        for w in cfg.ROLL_MEAN_WINDOWS:
            feat[f"rolling_mean_{w}"] = work[rows, t - w : t].mean(axis=1)
        w = cfg.ROLL_STD_WINDOW
        feat[f"rolling_std_{w}"] = work[rows, t - w : t].std(axis=1)  # population std
        feat = feat[FEATURES]

        feat = encode_categoricals(feat)

        day_pred = {}
        for q, booster in models.items():
            p = booster.predict(feat).astype(np.float32)
            day_pred[q] = np.clip(p, 0.0, None)
        # enforce quantile monotonicity (independently trained models can cross)
        day_pred[0.1] = np.minimum(day_pred[0.1], day_pred[0.5])
        day_pred[0.9] = np.maximum(day_pred[0.9], day_pred[0.5])

        for q in QUANTILES:
            preds[q][rows, step] = day_pred[q]

        # feed P50 back as the "observed" value for future lags/rollings
        next_col = np.zeros((n_series, 1), dtype=np.float32)
        next_col[rows, 0] = day_pred[0.5]
        work = np.hstack([work, next_col])
        print(f"  day {step + 1}/{cfg.HOLDOUT_DAYS} (d_{d}) done", flush=True)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-d", type=int, default=cfg.SCOPE_START_D,
                        help="first d_ index used for training rows (fallback: 1000)")
    parser.add_argument("--stage", default="all",
                        choices=["cache", "p10", "p50", "p90", "forecast", "all"],
                        help="run one pipeline stage (keeps each run short) or 'all'")
    args = parser.parse_args()

    for p in (cfg.FEATURES_PARQUET, cfg.SALES_WIDE_NPY, cfg.SERIES_META_PARQUET,
              cfg.DAY_MAP_PARQUET):
        if not p.exists():
            print(f"Missing {p} — run pipeline/prepare_data.py first.")
            sys.exit(1)

    # training rows: need complete 28-day windows, so start no earlier than d_29
    start_d = max(args.start_d, cfg.ROLL_STD_WINDOW + 1)

    if args.stage == "cache":
        build_cache(start_d)
        return
    if args.stage in ("p10", "p50", "p90"):
        train_one(int(args.stage[1:]) / 100)
        return

    series_meta = pd.read_parquet(cfg.SERIES_META_PARQUET)
    day_map = pd.read_parquet(cfg.DAY_MAP_PARQUET)
    vals = np.load(cfg.SALES_WIDE_NPY)
    n_series = len(series_meta)

    # id categorical code -> wide-matrix row index
    codes = series_meta["id"].cat.codes.to_numpy()
    code_to_row = np.empty(n_series, dtype=np.int64)
    code_to_row[codes] = np.arange(n_series)

    if args.stage == "forecast":
        models = {}
        for q in QUANTILES:
            path = cfg.MODELS_DIR / f"lgbm_p{int(q * 100)}.txt"
            if not path.exists():
                print(f"Missing {path} — run the p10/p50/p90 stages first.")
                sys.exit(1)
            models[q] = lgb.Booster(model_file=str(path))
    else:  # all
        df = load_training_frame(start_d)
        df = df[df["d"] <= cfg.TRAIN_END_D]  # holdout rows never enter training
        print("Training 3 global quantile models ...")
        models = train_models(df)
        del df

    print("Recursive 28-day forecast (P50 feedback) ...", flush=True)
    preds = recursive_forecast(models, vals, code_to_row, n_series)

    actual = vals[:, cfg.TRAIN_END_D : cfg.N_DAYS]  # (n_series, 28)
    metrics = {
        "start_d": start_d,
        "holdout": f"d_{cfg.TRAIN_END_D + 1}..d_{cfg.N_DAYS}",
        "p50_wape": wape(actual.ravel(), preds[0.5].ravel()),
        "pinball": {str(q): pinball_loss(actual.ravel(), preds[q].ravel(), q)
                    for q in QUANTILES},
        "p10_p90_coverage": float(
            ((actual >= preds[0.1]) & (actual <= preds[0.9])).mean()
        ),
    }
    print(json.dumps(metrics, indent=2))
    (cfg.DATA_DIR / "quantile_metrics.json").write_text(json.dumps(metrics, indent=2))

    print("Writing forecasts.parquet ...")
    holdout_days = np.arange(cfg.TRAIN_END_D + 1, cfg.N_DAYS + 1, dtype=np.int16)
    date_of_d = day_map.set_index("d")["date"]
    out = pd.DataFrame(
        {
            "store_id": pd.Categorical(
                np.repeat(series_meta["store_id"].to_numpy(), cfg.HOLDOUT_DAYS)),
            "item_id": pd.Categorical(
                np.repeat(series_meta["item_id"].to_numpy(), cfg.HOLDOUT_DAYS)),
            "d": np.tile(holdout_days, n_series),
            "date": np.tile(date_of_d.loc[holdout_days].to_numpy(), n_series),
            "p10": preds[0.1].ravel(),
            "p50": preds[0.5].ravel(),
            "p90": preds[0.9].ravel(),
            "actual": actual.astype(np.int16).ravel(),
        }
    )
    out.to_parquet(cfg.FORECASTS_PARQUET, index=False)
    print(f"Done. {cfg.FORECASTS_PARQUET} rows={len(out):,}")


if __name__ == "__main__":
    main()
