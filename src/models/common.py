"""Shared model-training utilities: metrics, splits, persistence, registry."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("models")


# --------------------------------------------------------------------------- metrics
def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out = {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "base_rate": round(float(y_true.mean()), 4),
        "n": int(len(y_true)),
    }
    return out


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.abs(y_true).sum()
    wape = float(np.abs(y_true - y_pred).sum() / denom) if denom else float("nan")
    return {
        "mae": round(float(mae), 4),
        "rmse": round(rmse, 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "wape": round(wape, 4),
        "n": int(len(y_true)),
    }


def best_threshold(y_true, y_prob, metric: str = "f1") -> tuple[float, float]:
    """Pick an operating threshold on validation data (never on test)."""
    best_t, best_v = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        if metric == "f1":
            v = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "recall_at_precision":
            p = precision_score(y_true, y_pred, zero_division=0)
            v = recall_score(y_true, y_pred, zero_division=0) if p >= 0.6 else -1.0
        else:
            raise ValueError(metric)
        if v > best_v:
            best_t, best_v = float(t), float(v)
    return round(best_t, 2), round(float(best_v), 4)


def precision_at_k(y_true, y_prob, fraction: float = 0.2) -> dict:
    """Business-oriented ranking metric: of the riskiest `fraction` of records,
    how many are actually late/disrupted, and how much of the positive class is caught."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    k = max(1, int(round(len(y_prob) * fraction)))
    idx = np.argsort(-y_prob)[:k]
    hits = int(y_true[idx].sum())
    positives = int(y_true.sum())
    return {
        "fraction": fraction,
        "k": k,
        "precision_at_k": round(hits / k, 4),
        "recall_at_k": round(hits / positives, 4) if positives else 0.0,
        "lift_vs_base": round((hits / k) / float(y_true.mean()), 3) if y_true.mean() else 0.0,
    }


def operating_point_at_rate(y_true, y_prob, target_rate: float = 0.2) -> float:
    """Threshold that flags roughly `target_rate` of records (an ops team can only
    review a fixed share). Chosen on validation, applied unchanged to test."""
    return round(float(np.quantile(np.asarray(y_prob, dtype=float), 1 - target_rate)), 4)


def reliability_table(y_true, y_prob, bins: int = 10) -> list[dict]:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    out = []
    for b, g in df.groupby("bin", observed=True):
        out.append({
            "bin": f"{b.left:.1f}-{b.right:.1f}",
            "count": int(len(g)),
            "mean_predicted": round(float(g["p"].mean()), 4),
            "observed_rate": round(float(g["y"].mean()), 4),
        })
    return out


# --------------------------------------------------------------------------- splits
def temporal_split(df: pd.DataFrame, date_col: str, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(df[date_col])
    cutoff_ts = pd.Timestamp(cutoff)
    return df[dates < cutoff_ts].copy(), df[dates >= cutoff_ts].copy()


def fit_calibrated(estimator, X_fit, y_fit, X_cal, y_cal):
    """Fit on the fitting slice, then isotonic-calibrate on a later validation slice."""
    est = clone(estimator).fit(X_fit, y_fit)
    try:
        from sklearn.frozen import FrozenEstimator

        cal = CalibratedClassifierCV(FrozenEstimator(est), method="sigmoid").fit(X_cal, y_cal)
        return est, cal
    except Exception as exc:  # pragma: no cover - older sklearn
        log.warning("calibration skipped: %s", exc)
        return est, est


# --------------------------------------------------------------------------- persistence
def save_artifact(obj, name: str) -> Path:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    path = settings.models_dir / f"{name}.joblib"
    joblib.dump(obj, path)
    return path


def load_artifact(name: str):
    return joblib.load(settings.models_dir / f"{name}.joblib")


def write_report(name: str, payload: dict) -> Path:
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), **payload}
    path = settings.reports_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    log.info("report written: %s", path)
    return path


def register_model(model_name: str, task: str, version: str, metrics: dict, params: dict,
                   artifact_path: str, rows: int, synthetic: bool, notes: str = "") -> None:
    """Insert a row into model_registry (best effort: never breaks training)."""
    try:
        from src.data.db import session_scope
        from src.data.schema import ModelRegistry

        with session_scope() as s:
            s.add(ModelRegistry(model_name=model_name, task=task, version=version, metrics=metrics,
                                params=params, artifact_path=str(artifact_path), training_rows=rows,
                                training_is_synthetic=synthetic, notes=notes))
    except Exception as exc:  # pragma: no cover
        log.warning("model registry insert failed: %s", exc)
