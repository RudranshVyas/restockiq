"""Backtest: naive fixed-reorder policy vs the P10/P50/P90-driven policy, simulated
day-by-day over the 28-day holdout across ALL series.

Shared simulation mechanics (identical for both policies — only the reorder point
differs):
  - Daily review. Inventory position = on-hand + on-order.
  - If position <= reorder_point: order max(0, reorder_point - position), arriving
    lead_time_days later.
  - Demand = actual holdout sales. Unmet demand is lost (not backordered).
  - Both policies start at their own reorder point with nothing on order.

Policies:
  - Naive (user-confirmed definition): reorder_point = trailing 28-day historical mean
    daily sales x lead_time_days, ZERO safety stock. Static over the window.
  - Recommended: reorder_point recomputed each review day from the quantile forecasts
    over the next lead_time_days (window padded with the last forecast day near the
    horizon edge), safety stock = z * demand_std * sqrt(lead_time), with
    demand_std = mean((p90 - p50) / 1.2816) over the window.

Metrics:
  - stockout_rate: % of series-days where demand exceeded on-hand stock.
  - avg_holding_units: mean end-of-day on-hand inventory per series-day.

Writes data/backtest_summary.json + data/backtest_per_sku.parquet.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config as cfg
from app.inventory_math import Z_90, z_from_service_level


def rop_recommended(p50: np.ndarray, p90: np.ndarray, day: int, z: float,
                    lead: int) -> np.ndarray:
    """Reorder point per series for a review on `day` (0-based holdout index).

    Vectorized version of app.inventory_math.recommend (same formula, unit-tested
    there); the forecast window is padded by repeating the final day when the horizon
    runs out.
    """
    h = p50.shape[1]
    idx = np.minimum(np.arange(day, day + lead), h - 1)
    w50, w90 = p50[:, idx], p90[:, idx]
    avg_daily = w50.mean(axis=1)
    demand_std = np.clip((w90 - w50) / Z_90, 0.0, None).mean(axis=1)
    return avg_daily * lead + z * demand_std * math.sqrt(lead)


def simulate(rop_fn, demand: np.ndarray, lead: int) -> dict[str, np.ndarray]:
    """Simulate one policy. rop_fn(day) -> (n_series,) reorder points for that day."""
    n, horizon = demand.shape
    on_hand = rop_fn(0).astype(np.float64)  # start at the policy's own reorder point
    arrivals = np.zeros((n, horizon + lead + 1), dtype=np.float64)
    on_order = np.zeros(n, dtype=np.float64)

    stockout_days = np.zeros(n, dtype=np.int32)
    holding_sum = np.zeros(n, dtype=np.float64)

    for t in range(horizon):
        on_hand += arrivals[:, t]
        on_order -= arrivals[:, t]

        d = demand[:, t].astype(np.float64)
        unmet = np.maximum(0.0, d - on_hand)
        on_hand = np.maximum(0.0, on_hand - d)
        stockout_days += (unmet > 0).astype(np.int32)

        rop = rop_fn(t)
        position = on_hand + on_order
        order = np.where(position <= rop, np.maximum(0.0, rop - position), 0.0)
        arrivals[:, t + lead] += order
        on_order += order

        holding_sum += on_hand  # end-of-day on-hand

    return {"stockout_days": stockout_days, "holding_sum": holding_sum}


def main() -> None:
    for p in (cfg.FORECASTS_PARQUET, cfg.SALES_WIDE_NPY, cfg.SERIES_META_PARQUET):
        if not p.exists():
            print(f"Missing {p} — run the pipeline stages in order first.")
            sys.exit(1)

    lead = cfg.DEFAULT_LEAD_TIME_DAYS
    service_level = cfg.DEFAULT_SERVICE_LEVEL
    z = z_from_service_level(service_level)

    series_meta = pd.read_parquet(cfg.SERIES_META_PARQUET)
    vals = np.load(cfg.SALES_WIDE_NPY)
    n_series = len(series_meta)
    horizon = cfg.HOLDOUT_DAYS

    fc = pd.read_parquet(cfg.FORECASTS_PARQUET)
    # forecasts.parquet is written in series_meta order x holdout day order
    assert len(fc) == n_series * horizon, "forecast table size mismatch"
    p50 = fc["p50"].to_numpy().reshape(n_series, horizon)
    p90 = fc["p90"].to_numpy().reshape(n_series, horizon)
    demand = fc["actual"].to_numpy().reshape(n_series, horizon)

    hist_mean = vals[:, cfg.TRAIN_END_D - 28 : cfg.TRAIN_END_D].mean(axis=1)
    rop_naive_static = hist_mean * lead

    print(f"Simulating both policies over {horizon} days x {n_series} series "
          f"(lead={lead}d, service level={service_level}) ...")
    res_naive = simulate(lambda t: rop_naive_static, demand, lead)
    res_rec = simulate(lambda t: rop_recommended(p50, p90, t, z, lead), demand, lead)

    def aggregate(res: dict[str, np.ndarray]) -> dict[str, float]:
        return {
            "stockout_rate_pct": float(res["stockout_days"].sum() / (n_series * horizon) * 100),
            "avg_holding_units": float(res["holding_sum"].sum() / (n_series * horizon)),
        }

    summary = {
        "holdout": f"d_{cfg.TRAIN_END_D + 1}..d_{cfg.N_DAYS}",
        "n_series": n_series,
        "horizon_days": horizon,
        "lead_time_days": lead,
        "service_level": service_level,
        "policies": {
            "naive": {
                "definition": "reorder point = trailing 28-day historical mean x lead time, no safety stock",
                **aggregate(res_naive),
            },
            "recommended": {
                "definition": "quantile-forecast reorder point with z*std*sqrt(lead) safety stock",
                **aggregate(res_rec),
            },
        },
    }
    print(json.dumps(summary, indent=2))
    cfg.BACKTEST_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))

    per_sku = pd.DataFrame(
        {
            "store_id": series_meta["store_id"],
            "item_id": series_meta["item_id"],
            "total_demand": demand.sum(axis=1).astype(np.int32),
            "stockout_days_naive": res_naive["stockout_days"],
            "stockout_days_recommended": res_rec["stockout_days"],
            "avg_holding_naive": (res_naive["holding_sum"] / horizon).astype(np.float32),
            "avg_holding_recommended": (res_rec["holding_sum"] / horizon).astype(np.float32),
        }
    )
    per_sku.to_parquet(cfg.BACKTEST_PER_SKU_PARQUET, index=False)
    print(f"Wrote {cfg.BACKTEST_SUMMARY_JSON} and {cfg.BACKTEST_PER_SKU_PARQUET}")

    # last 56 pre-holdout days of actuals, shipped so the dashboard chart can show
    # trailing history before the forecast band (the wide matrix itself isn't shipped)
    tail_days = 56
    day_map = pd.read_parquet(cfg.DAY_MAP_PARQUET)
    tail_d = np.arange(cfg.TRAIN_END_D - tail_days + 1, cfg.TRAIN_END_D + 1, dtype=np.int16)
    date_of_d = day_map.set_index("d")["date"]
    history = pd.DataFrame(
        {
            "store_id": pd.Categorical(
                np.repeat(series_meta["store_id"].to_numpy(), tail_days)),
            "item_id": pd.Categorical(
                np.repeat(series_meta["item_id"].to_numpy(), tail_days)),
            "d": np.tile(tail_d, n_series),
            "date": np.tile(date_of_d.loc[tail_d].to_numpy(), n_series),
            "actual": vals[:, cfg.TRAIN_END_D - tail_days : cfg.TRAIN_END_D]
            .astype(np.int16).ravel(),
        }
    )
    history.to_parquet(cfg.DATA_DIR / "history_tail.parquet", index=False)
    print(f"Wrote {cfg.DATA_DIR / 'history_tail.parquet'}")


if __name__ == "__main__":
    main()
