"""Baselines: seasonal-naive on ALL series + Prophet on a sampled subset.

Seasonal-naive: forecast for holdout day t = actual sales on the same weekday of the
last training week (i.e. the final 7 training days tiled across the 28-day horizon).

Prophet: fitted per-series on ~12 sampled series (too slow for all 30,490 — that is the
point of the global-model comparison). Sampled from series with mean daily sales >= 1 so
the fit is on series where a per-SKU model is even plausible.

Metrics: WAPE (primary — well-defined with zero-sales days) and MAPE over nonzero-actual
days only (MAPE is undefined at zero actuals; reported for familiarity).

Writes data/baseline_metrics.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config as cfg


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.abs(actual).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / denom)


def mape_nonzero(actual: np.ndarray, forecast: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])))


def seasonal_naive_forecast(vals: np.ndarray) -> np.ndarray:
    """(n_series, HOLDOUT_DAYS) forecast: last 7 training days tiled across the horizon."""
    last_week = vals[:, cfg.TRAIN_END_D - 7 : cfg.TRAIN_END_D]  # (n, 7)
    reps = int(np.ceil(cfg.HOLDOUT_DAYS / 7))
    return np.tile(last_week, reps)[:, : cfg.HOLDOUT_DAYS]


def run_prophet(vals: np.ndarray, series_meta: pd.DataFrame, day_map: pd.DataFrame,
                sample_ids: np.ndarray) -> dict:
    from prophet import Prophet

    dates = day_map["date"].to_numpy()
    train_dates = dates[: cfg.TRAIN_END_D]
    results = {}
    for idx in sample_ids:
        sid = str(series_meta["id"].iloc[idx])
        y = vals[idx, : cfg.TRAIN_END_D]
        df = pd.DataFrame({"ds": train_dates, "y": y})
        m = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                    daily_seasonality=False)
        m.fit(df)
        future = pd.DataFrame({"ds": dates[cfg.TRAIN_END_D : cfg.N_DAYS]})
        fcst = np.clip(m.predict(future)["yhat"].to_numpy(), 0, None)
        actual = vals[idx, cfg.TRAIN_END_D : cfg.N_DAYS]
        results[sid] = {
            "wape": wape(actual, fcst),
            "mape_nonzero": mape_nonzero(actual, fcst),
        }
        print(f"  Prophet {sid}: WAPE={results[sid]['wape']:.3f}")
    return results


def main() -> None:
    for p in (cfg.SALES_WIDE_NPY, cfg.SERIES_META_PARQUET, cfg.DAY_MAP_PARQUET):
        if not p.exists():
            print(f"Missing {p} — run pipeline/prepare_data.py first.")
            sys.exit(1)

    vals = np.load(cfg.SALES_WIDE_NPY)
    series_meta = pd.read_parquet(cfg.SERIES_META_PARQUET)
    day_map = pd.read_parquet(cfg.DAY_MAP_PARQUET)
    actual = vals[:, cfg.TRAIN_END_D : cfg.N_DAYS]

    print("Seasonal-naive on all series ...")
    sn = seasonal_naive_forecast(vals)
    sn_overall_wape = wape(actual.ravel(), sn.ravel())
    sn_overall_mape = mape_nonzero(actual.ravel(), sn.ravel())
    print(f"  overall WAPE={sn_overall_wape:.4f}  MAPE(nonzero)={sn_overall_mape:.4f}")

    print("Prophet on sampled series ...")
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    train_mean = vals[:, : cfg.TRAIN_END_D].mean(axis=1)
    eligible = np.flatnonzero(train_mean >= 1.0)
    sample_ids = rng.choice(eligible, size=12, replace=False)
    prophet_results = run_prophet(vals, series_meta, day_map, sample_ids)

    # seasonal-naive on the same sampled series, for a like-for-like comparison
    sn_sampled = {
        str(series_meta["id"].iloc[idx]): {
            "wape": wape(actual[idx], sn[idx]),
            "mape_nonzero": mape_nonzero(actual[idx], sn[idx]),
        }
        for idx in sample_ids
    }

    out = {
        "holdout_days": cfg.HOLDOUT_DAYS,
        "seasonal_naive": {
            "overall_wape": sn_overall_wape,
            "overall_mape_nonzero": sn_overall_mape,
            "sampled_series": sn_sampled,
        },
        "prophet": {
            "n_sampled": len(sample_ids),
            "sampled_series": prophet_results,
            "mean_wape_sampled": float(np.nanmean([r["wape"] for r in prophet_results.values()])),
        },
        "prophet_vs_naive_same_sample": {
            "naive_mean_wape": float(np.nanmean([r["wape"] for r in sn_sampled.values()])),
            "prophet_mean_wape": float(np.nanmean([r["wape"] for r in prophet_results.values()])),
        },
    }
    out_path = cfg.DATA_DIR / "baseline_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
