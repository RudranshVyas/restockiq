"""RestockIQ FastAPI app: serves the precomputed forecasts, reorder recommendations,
and the offline backtest comparison. Nothing is trained at request time — LightGBM
outputs are precomputed into data/forecasts.parquet by the pipeline.
"""

import json

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config as cfg
from app.inventory_math import recommend

app = FastAPI(title="RestockIQ", version="1.0")

# ---- data loaded once at startup (small, precomputed) ----------------------------

_forecasts: pd.DataFrame | None = None
_history: pd.DataFrame | None = None
_backtest_summary: dict | None = None
_per_sku: pd.DataFrame | None = None


@app.on_event("startup")
def load_data() -> None:
    global _forecasts, _history, _backtest_summary, _per_sku
    _forecasts = pd.read_parquet(cfg.FORECASTS_PARQUET)
    _forecasts = _forecasts.set_index(["store_id", "item_id"]).sort_index()
    history_path = cfg.DATA_DIR / "history_tail.parquet"
    if history_path.exists():
        _history = pd.read_parquet(history_path)
        _history = _history.set_index(["store_id", "item_id"]).sort_index()
    if cfg.BACKTEST_SUMMARY_JSON.exists():
        _backtest_summary = json.loads(cfg.BACKTEST_SUMMARY_JSON.read_text())
    if cfg.BACKTEST_PER_SKU_PARQUET.exists():
        _per_sku = pd.read_parquet(cfg.BACKTEST_PER_SKU_PARQUET)


def _series_or_404(store: str, item: str) -> pd.DataFrame:
    try:
        rows = _forecasts.loc[(store, item)]
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown series {store}/{item}")
    return rows.sort_values("d")


# ---- API ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/skus")
def skus() -> dict:
    """Available (store, item) pairs. M5 is a full cross product, so the dropdowns are
    served as separate store and item lists; every combination is valid."""
    idx = _forecasts.index
    return {
        "stores": sorted(idx.get_level_values(0).unique().tolist()),
        "items": sorted(idx.get_level_values(1).unique().tolist()),
    }


@app.get("/api/forecast/{store}/{item}")
def forecast(store: str, item: str) -> dict:
    rows = _series_or_404(store, item)
    out = {
        "dates": rows["date"].dt.strftime("%Y-%m-%d").tolist(),
        "p10": [round(float(v), 3) for v in rows["p10"]],
        "p50": [round(float(v), 3) for v in rows["p50"]],
        "p90": [round(float(v), 3) for v in rows["p90"]],
        "actual": [int(v) for v in rows["actual"]],
    }
    if _history is not None:
        try:
            h = _history.loc[(store, item)].sort_values("d")
            out["history_dates"] = h["date"].dt.strftime("%Y-%m-%d").tolist()
            out["history_actual"] = [int(v) for v in h["actual"]]
        except KeyError:
            pass
    return out


@app.get("/api/recommendation/{store}/{item}")
def recommendation(
    store: str,
    item: str,
    current_inventory: float = Query(
        cfg.DEFAULT_CURRENT_INVENTORY, ge=0,
        description="Illustrative on-hand inventory (dataset has no real inventory column). Default 0.",
    ),
    service_level: float = Query(
        cfg.DEFAULT_SERVICE_LEVEL, gt=0, lt=1,
        description="Target cycle service level. Default 0.95.",
    ),
    lead_time_days: int = Query(
        cfg.DEFAULT_LEAD_TIME_DAYS, ge=1, le=cfg.HOLDOUT_DAYS,
        description="Assumed replenishment lead time in days. Default 7.",
    ),
) -> dict:
    rows = _series_or_404(store, item)
    rec = recommend(
        p50=rows["p50"].tolist(),
        p90=rows["p90"].tolist(),
        current_inventory=current_inventory,
        service_level=service_level,
        lead_time_days=lead_time_days,
    )
    return {
        "reorder_point": round(rec.reorder_point, 2),
        "safety_stock": round(rec.safety_stock, 2),
        "suggested_order_qty": round(rec.suggested_order_qty, 2),
        "service_level": rec.service_level,
        "avg_daily_demand": round(rec.avg_daily_demand, 3),
        "demand_std": round(rec.demand_std, 3),
        "lead_time_days": rec.lead_time_days,
        "current_inventory": rec.current_inventory,
    }


@app.get("/api/backtest_summary")
def backtest_summary() -> dict:
    if _backtest_summary is None:
        raise HTTPException(status_code=503, detail="backtest not computed yet")
    out = dict(_backtest_summary)
    if _per_sku is not None:
        top = _per_sku.sort_values("total_demand", ascending=False).head(20)
        out["top_skus"] = top.to_dict(orient="records")
    return out


# ---- static frontend (mounted last so /api and /health win) -----------------------

@app.get("/")
def index() -> FileResponse:
    return FileResponse(cfg.ROOT / "app" / "static" / "index.html")


app.mount("/", StaticFiles(directory=cfg.ROOT / "app" / "static"), name="static")
