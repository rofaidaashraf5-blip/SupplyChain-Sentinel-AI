"""Module 3 - demand forecasting and inventory risk (REAL demand series).

Demand comes from DataCo order lines aggregated to product x week (real).
Inventory levels do not exist in DataCo, so stockout risk is computed against
the labelled-synthetic inventory snapshots.

Evaluation is chronological: the last 12 weeks of each series are held out and
every model forecasts the whole 12-week window. Metrics: MAE, RMSE, WAPE,
reported per model and per product, never on the training window.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("demand")
warnings.filterwarnings("ignore")
HORIZON = 12
TOP_N = 40
DEMAND_END = "2017-09-30"  # volume collapses afterwards; documented in DATA_AUDIT.md


# --------------------------------------------------------------------------- data
def load_weekly(top_n: int = TOP_N) -> pd.DataFrame:
    from src.data.db import read_sql

    d = read_sql("SELECT product_card_id, demand_date, units FROM demand_history")
    d["demand_date"] = pd.to_datetime(d["demand_date"])
    d = d[d["demand_date"] <= pd.Timestamp(DEMAND_END)]
    wide = (d.pivot_table(index="demand_date", columns="product_card_id", values="units", aggfunc="sum")
             .resample("W-MON").sum().fillna(0))
    top = d.groupby("product_card_id")["units"].sum().nlargest(top_n).index
    return wide[top]


# --------------------------------------------------------------------------- features
def lag_frame(series: pd.Series, lags=(1, 2, 3, 4, 8, 13, 26)) -> pd.DataFrame:
    df = pd.DataFrame({"y": series.values}, index=series.index)
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    for win in (4, 8, 13):
        df[f"roll_mean_{win}"] = df["y"].shift(1).rolling(win).mean()
        df[f"roll_std_{win}"] = df["y"].shift(1).rolling(win).std()
    df["week_of_year"] = df.index.isocalendar().week.astype(int)
    df["month"] = df.index.month
    return df


FEATURES = [f"lag_{l}" for l in (1, 2, 3, 4, 8, 13, 26)] + \
           [f"roll_mean_{w}" for w in (4, 8, 13)] + [f"roll_std_{w}" for w in (4, 8, 13)] + \
           ["week_of_year", "month"]


# --------------------------------------------------------------------------- models
def _naive(train: pd.Series, h: int) -> np.ndarray:
    return np.repeat(train.iloc[-1], h)


def _seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    period = 52 if len(train) > 52 else 4
    tail = train.iloc[-period:].values
    return np.array([tail[i % period] for i in range(h)], dtype=float)


def _moving_average(train: pd.Series, h: int) -> np.ndarray:
    return np.repeat(train.iloc[-4:].mean(), h)


def _exp_smoothing(train: pd.Series, h: int) -> np.ndarray:
    try:
        if len(train) >= 104:
            fit = ExponentialSmoothing(train, trend=None, seasonal="add", seasonal_periods=52,
                                       initialization_method="estimated").fit()
        else:
            fit = SimpleExpSmoothing(train, initialization_method="estimated").fit()
        return np.asarray(fit.forecast(h), dtype=float)
    except Exception:
        return _moving_average(train, h)


def _arima(train: pd.Series, h: int) -> np.ndarray:
    try:
        return np.asarray(ARIMA(train, order=(1, 1, 1)).fit().forecast(h), dtype=float)
    except Exception:
        return _moving_average(train, h)


def _ml_forecast(model, series: pd.Series, h: int) -> np.ndarray:
    """Recursive multi-step forecast from the pooled gradient-boosting model."""
    work = series.copy()
    out = []
    for _ in range(h):
        row = lag_frame(work).iloc[[-1]][FEATURES]
        if row.isna().any(axis=1).iloc[0]:
            out.append(float(work.iloc[-4:].mean()))
        else:
            out.append(float(model.predict(row)[0]))
        idx = work.index[-1] + pd.Timedelta(weeks=1)
        work = pd.concat([work, pd.Series([out[-1]], index=[idx])])
    return np.maximum(np.array(out, dtype=float), 0.0)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    denom = float(np.abs(actual).sum())
    wape = float(np.abs(actual - pred).sum() / denom) if denom else float("nan")
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "wape": round(wape, 4)}


def main() -> dict:
    wide = load_weekly()
    log.info("weekly demand: %s weeks x %s products (%s..%s)", len(wide), wide.shape[1],
             wide.index.min().date(), wide.index.max().date())

    train_all, test_all = wide.iloc[:-HORIZON], wide.iloc[-HORIZON:]

    # pooled ML model on all products (one-step targets, chronological)
    frames = []
    for pid in wide.columns:
        f = lag_frame(wide[pid].iloc[:-HORIZON]).dropna()
        f["product"] = pid
        frames.append(f)
    pooled = pd.concat(frames)
    ml = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                   subsample=0.9, random_state=42).fit(pooled[FEATURES], pooled["y"])
    log.info("pooled ML trained on %s rows", len(pooled))

    rows, forecasts = [], {}
    for pid in wide.columns:
        train, test = train_all[pid], test_all[pid].values
        preds = {
            "naive_last_value": _naive(train, HORIZON),
            "seasonal_naive": _seasonal_naive(train, HORIZON),
            "moving_average_4w": _moving_average(train, HORIZON),
            "exponential_smoothing": _exp_smoothing(train, HORIZON),
            "arima_111": _arima(train, HORIZON),
            "gradient_boosting_recursive": _ml_forecast(ml, train, HORIZON),
        }
        forecasts[int(pid)] = {k: [round(float(x), 2) for x in np.maximum(v, 0)] for k, v in preds.items()}
        for name, pred in preds.items():
            m = metrics(test, np.maximum(pred, 0))
            rows.append({"product_card_id": int(pid), "model": name, **m,
                         "holdout_units": float(np.abs(test).sum())})

    per_product = pd.DataFrame(rows)
    agg = (per_product.groupby("model")
           .agg(mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
                total_abs_error=("mae", "sum"), holdout_units=("holdout_units", "sum"))
           .reset_index())
    agg["pooled_wape"] = (agg["total_abs_error"] * len(per_product["product_card_id"].unique()) /
                          agg["holdout_units"]).round(4)
    agg = agg.sort_values("mean_mae")
    best = str(agg.iloc[0]["model"])
    log.info("aggregate MAE by model:\n%s", agg[["model", "mean_mae", "mean_rmse", "pooled_wape"]].to_string(index=False))

    # ---- stockout risk on the latest inventory snapshot using the best model's forecast
    from src.data.db import read_sql

    inv = read_sql("""
        SELECT i.*, p.name, p.category FROM inventory_snapshots i
        JOIN products p ON p.product_card_id = i.product_card_id
        WHERE i.snapshot_date = (SELECT MAX(snapshot_date) FROM inventory_snapshots)
    """)
    rmse_by_product = per_product[per_product.model == best].set_index("product_card_id")["rmse"].to_dict()
    risk_rows = []
    for _, r in inv.iterrows():
        pid = int(r["product_card_id"])
        fc = forecasts.get(pid, {}).get(best)
        if not fc:
            continue
        lt_weeks = max(1, int(round(r["lead_time_days"] / 7)))
        demand_lt = float(np.sum(fc[:lt_weeks]))
        sigma = max(1.0, float(rmse_by_product.get(pid, 5.0)) * np.sqrt(lt_weeks))
        z = (r["on_hand"] + r["in_transit"] - demand_lt) / sigma
        # normal-approximation probability that lead-time demand exceeds available stock
        from math import erf, sqrt
        stockout_prob = round(0.5 * (1 + erf(-z / sqrt(2))), 4)
        weekly_fc = float(np.mean(fc))
        coverage_weeks = round(float(r["on_hand"] / weekly_fc), 2) if weekly_fc > 0.5 else 99.0
        reorder_qty = int(max(0, np.ceil(demand_lt * 2 - r["on_hand"] - r["in_transit"]))) if demand_lt > 0 else 0
        risk_rows.append({
            "product_card_id": pid, "name": r["name"], "category": r["category"],
            "on_hand": int(r["on_hand"]), "in_transit": int(r["in_transit"]),
            "lead_time_days": int(r["lead_time_days"]),
            "forecast_lead_time_demand": round(demand_lt, 1),
            "stockout_probability": stockout_prob,
            "coverage_weeks": coverage_weeks,
            "recommended_reorder_units": reorder_qty,
            "coverage_below_lead_time": int(coverage_weeks < max(1, r["lead_time_days"] / 7)),
            "unit_cost": float(r["unit_cost"]),
        })
    stockout = pd.DataFrame(risk_rows).sort_values("stockout_probability", ascending=False)
    stockout.to_csv(settings.models_dir / "inventory_risk.csv", index=False)
    critical = int(((stockout["stockout_probability"] >= 0.35) | (stockout["coverage_below_lead_time"] == 1)).sum())
    log.info("inventory: %s products scored, %s critical (stockout prob >= 0.35 or cover < lead time)",
             len(stockout), critical)

    report = {
        "task": "demand_forecasting_and_inventory_risk",
        "data_source": "DataCo demand aggregated to product-week (real); inventory snapshots are labelled synthetic",
        "data_is_synthetic": False,
        "series": {"products": int(wide.shape[1]), "weeks": int(len(wide)), "demand_end_used": DEMAND_END,
                   "range": [str(wide.index.min().date()), str(wide.index.max().date())],
                   "horizon_weeks": HORIZON},
        "aggregate": agg.drop(columns=["total_abs_error"]).to_dict("records"),
        "best_model": best,
        "per_product_sample": per_product.head(30).to_dict("records"),
        "inventory": {"products_scored": int(len(stockout)), "critical_products": critical,
                      "critical_rule": "stockout_probability >= 0.35 OR weeks of cover < lead time weeks",
                      "median_stockout_probability": round(float(stockout["stockout_probability"].median()), 4)},
        "notes": [
            "All metrics are out-of-sample on the final 12 weeks of each product series.",
            "Demand is truncated at 2017-09-30: DataCo order volume collapses afterwards (2.1k units/month vs ~11k before), "
            "so those weeks are a degenerate holdout and are excluded.",
            "Naive/seasonal-naive/moving-average/ETS/ARIMA are per-series; the ML model is pooled across products and run recursively.",
            "Stockout probability uses a normal approximation on lead-time demand with the model's residual spread.",
            "WAPE is reported pooled across products; per-product MAE/RMSE are in per_product_sample.",
        ],
    }
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "demand_forecast.json").write_text(json.dumps(report, indent=2, default=str))
    (settings.models_dir / "forecast_next12w.json").write_text(json.dumps({str(k): v for k, v in forecasts.items()}, indent=2))

    import joblib
    joblib.dump({"model": ml, "features": FEATURES, "best_model": best}, settings.models_dir / "demand_forecast.joblib")
    from src.models.common import register_model
    best_row = agg.iloc[0]
    register_model("demand_forecast", "time_series", "v1",
                   {"best": best, "mean_mae": float(best_row["mean_mae"]),
                    "mean_rmse": float(best_row["mean_rmse"]), "pooled_wape": float(best_row["pooled_wape"])},
                   {"horizon": HORIZON, "candidates": list(agg["model"])},
                   str(settings.models_dir / "demand_forecast.joblib"), int(len(pooled)), False,
                   "Real weekly demand; chronological holdout.")
    print(json.dumps({"best_model": best, "aggregate": agg[["model", "mean_mae", "mean_rmse", "pooled_wape"]].to_dict("records"),
                      "critical_products": critical, "top_stockout": stockout.head(3).to_dict("records")}, indent=2))
    return report


if __name__ == "__main__":
    main()
