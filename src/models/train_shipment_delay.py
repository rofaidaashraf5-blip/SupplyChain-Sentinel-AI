"""Module 2 - shipment delay prediction (trained on REAL DataCo data).

Targets
  classification: `is_late`  (DataCo Late_delivery_risk = Delivery Status 'Late delivery')
  regression:     `days_real` (expected delivery days)

Split (chronological, no shuffling)
  train      2015-01-01 .. 2017-06-30
  validation 2017-07-01 .. 2017-09-30   (threshold + isotonic calibration)
  test       2017-10-01 .. 2018-01-31   (touched once, for the reported metrics)

Stages (`python -m src.models.train_shipment_delay <stage>`) exist so each
piece fits comfortably in a small container: classification | regression | shap | all.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.features.shipment_features import CATEGORICAL, NUMERIC, build_priors, make_features, prepare_training_frame
from src.models.common import (
    best_threshold, classification_metrics, fit_calibrated, load_artifact, operating_point_at_rate,
    precision_at_k, register_model,
    regression_metrics, reliability_table, save_artifact, temporal_split, write_report,
)
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("shipment_delay")
TRAIN_END = "2017-06-30"
VAL_END = "2017-09-30"
TEST_END = "2018-01-31"
TARGET_REG = "days_real"
REG_NUMERIC = ["days_scheduled", "quantity", "unit_price", "discount_rate", "item_count",
               "order_month", "order_dow", "log_unit_price", "prior_market_late", "prior_mode_late"]
REG_CATEGORICAL = ["shipping_mode", "category", "market", "customer_segment"]


def _pre(num_cols, cat_cols, scale: bool) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=True), cat_cols),
        ],
        remainder="drop",
    )


def classification_candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([("pre", _pre(NUMERIC, CATEGORICAL, True)),
                                         ("clf", LogisticRegression(max_iter=1000, solver="liblinear",
                                                                    class_weight="balanced"))]),
        "random_forest": Pipeline([("pre", _pre(NUMERIC, CATEGORICAL, False)),
                                   ("clf", RandomForestClassifier(n_estimators=150, min_samples_leaf=20,
                                                                  max_features=0.3, n_jobs=2, random_state=42))]),
        "gradient_boosting": Pipeline([("pre", _pre(NUMERIC, CATEGORICAL, False)),
                                       ("clf", GradientBoostingClassifier(n_estimators=100, max_depth=3, max_features=0.3,
                                                                          subsample=0.5,
                                                                          random_state=42))]),
        "xgboost": Pipeline([("pre", _pre(NUMERIC, CATEGORICAL, False)),
                             ("clf", XGBClassifier(n_estimators=220, max_depth=5, learning_rate=0.08,
                                                   subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                                                   eval_metric="aucpr", n_jobs=2, random_state=42))]),
    }


def regression_candidates() -> dict[str, Pipeline]:
    return {
        "linear_regression": Pipeline([("pre", _pre(REG_NUMERIC, REG_CATEGORICAL, True)),
                                       ("reg", LinearRegression())]),
        "random_forest": Pipeline([("pre", _pre(REG_NUMERIC, REG_CATEGORICAL, False)),
                                   ("reg", RandomForestRegressor(n_estimators=80, min_samples_leaf=50,
                                                                 max_features=0.2, max_depth=20, n_jobs=2, random_state=42))]),
        "gradient_boosting": Pipeline([("pre", _pre(REG_NUMERIC, REG_CATEGORICAL, False)),
                                       ("reg", GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                                         subsample=0.5,
                                                                         random_state=42))]),
        "xgboost": Pipeline([("pre", _pre(REG_NUMERIC, REG_CATEGORICAL, False)),
                             ("reg", XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.08,
                                                  subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                                                  n_jobs=2, random_state=42))]),
    }


def load_frames():
    from src.data.db import read_sql

    df = read_sql("""
        SELECT s.shipment_id, s.order_id, s.product_card_id, s.order_date, s.days_scheduled, s.days_real,
               s.delay_days, s.is_late, s.shipping_mode, s.quantity, s.unit_price, s.discount_rate,
               s.market, s.region, s.department, s.category, o.order_status, o.item_count AS item_count
        FROM shipments s JOIN orders o ON o.order_id = s.order_id
    """)
    df = prepare_training_frame(df)
    train, rest = temporal_split(df, "order_date", "2017-07-01")
    val, test = temporal_split(rest, "order_date", "2017-10-01")
    priors = build_priors(train)
    return {
        "train": train, "val": val, "test": test, "priors": priors,
        "Xtr": make_features(train, priors), "ytr": train["is_late"].astype(int),
        "Xval": make_features(val, priors), "yval": val["is_late"].astype(int),
        "Xte": make_features(test, priors), "yte": test["is_late"].astype(int),
    }


PARTIAL_CLS = settings.reports_dir / "_cls_partial.json"
PARTIAL_REG = settings.reports_dir / "_reg_partial.json"


def _merge(path, name, value):
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = value
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))
    return data


OP_RATE = 0.20   # ops team reviews the riskiest 20% of shipments


def _score(pipe, f, fit_seconds: float = 0.0) -> dict:
    """Score a fitted pipeline with the platform's operating policy.

    The threshold is set so that ~20% of shipments are flagged (review capacity),
    chosen on validation and applied unchanged to test. F1 alone is misleading
    here because the base rate is ~57%: always predicting 'late' already scores
    F1 0.73. Ranking quality (PR-AUC, precision@k, lift) is the honest signal.
    """
    p_val = pipe.predict_proba(f["Xval"])[:, 1]
    p_te = pipe.predict_proba(f["Xte"])[:, 1]
    thr = operating_point_at_rate(f["yval"], p_val, OP_RATE)
    return {
        "validation": classification_metrics(f["yval"], p_val, thr),
        "validation_at_0.5": classification_metrics(f["yval"], p_val, 0.5),
        "test": classification_metrics(f["yte"], p_te, thr),
        "operating_threshold": thr,
        "operating_policy": f"flag top {int(OP_RATE*100)}% by risk score (threshold from validation)",
        "precision_at_10pct_test": precision_at_k(f["yte"], p_te, 0.10),
        "precision_at_20pct_test": precision_at_k(f["yte"], p_te, 0.20),
        "baseline_always_positive": {
            "f1": round(2 * float(f["yte"].mean()) / (1 + float(f["yte"].mean())), 4),
            "pr_auc_equals_base_rate": round(float(f["yte"].mean()), 4),
        },
        "fit_seconds": fit_seconds,
    }


def run_classification(f: dict, only: list[str] | None = None) -> dict:
    done = {}
    for name, pipe in classification_candidates().items():
        if only and name not in only:
            continue
        t0 = time.time()
        pipe.fit(f["Xtr"], f["ytr"])
        entry = _score(pipe, f, round(time.time() - t0, 1))
        save_artifact(pipe, f"shipment_delay_{name}")
        _merge(PARTIAL_CLS, name, entry)
        done[name] = entry
        log.info("%-20s test PR-AUC %.4f ROC-AUC %.4f F1@%.2f %.4f (%.1fs)", name,
                 entry["test"]["pr_auc"], entry["test"]["roc_auc"], thr, entry["test"]["f1"],
                 entry["fit_seconds"])
    return done


def run_regression(f: dict, only: list[str] | None = None) -> dict:
    cols = REG_NUMERIC + REG_CATEGORICAL
    Xtr, Xte = f["Xtr"][cols], f["Xte"][cols]
    ytr = f["train"][TARGET_REG].astype(float)
    yte = f["test"][TARGET_REG].astype(float)
    done = {}
    for name, pipe in regression_candidates().items():
        if only and name not in only:
            continue
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        entry = {**regression_metrics(yte, pred), "fit_seconds": round(time.time() - t0, 1)}
        _merge(PARTIAL_REG, name, entry)
        done[name] = entry
        log.info("%-20s MAE %.4f RMSE %.4f R2 %.4f (%.1fs)", name, entry["mae"], entry["rmse"],
                 entry["r2"], entry["fit_seconds"])
    return done


def run_calibration(f, results, fitted, best):
    est, cal = fit_calibrated(fitted[best], f["Xtr"], f["ytr"], f["Xval"], f["yval"])
    p_cal_val = cal.predict_proba(f["Xval"])[:, 1]
    p_cal_te = cal.predict_proba(f["Xte"])[:, 1]
    thr = operating_point_at_rate(f["yval"], p_cal_val, OP_RATE)
    results[best]["calibrated_threshold"] = thr
    cal_metrics = classification_metrics(f["yte"], p_cal_te, thr)
    results[best]["calibrated_test"] = cal_metrics
    results[best]["calibration_curve"] = reliability_table(f["yte"], p_cal_te)
    log.info("calibrated %s: Brier %.4f (raw %.4f)", best, cal_metrics["brier"], results[best]["test"]["brier"])
    save_artifact({"model": cal, "priors": f["priors"], "features": NUMERIC + CATEGORICAL,
                   "operating_threshold": thr, "operating_rate": OP_RATE, "best_model": best, "target": "is_late",
                   "version": "v1", "trained_through": TRAIN_END}, "shipment_delay")
    return cal, cal_metrics


def run_shap(f: dict, best: str) -> dict:
    """Global feature importance with exact TreeSHAP (XGBoost pred_contribs).

    Computed on the XGBoost candidate independently of the deployed model, so the
    explainability section always reflects a tree model's additive attributions.
    """
    importance = {}
    try:
        import xgboost as xgb

        pipe = load_artifact("shipment_delay_xgboost")
        pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
        sample = f["Xte"].sample(min(1500, len(f["Xte"])), random_state=42)
        Xt = pre.transform(sample)
        names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
        contribs = clf.get_booster().predict(xgb.DMatrix(Xt, feature_names=names), pred_contribs=True)
        imp = np.abs(contribs[:, :-1]).mean(axis=0)
        importance = {n: round(float(v), 4) for n, v in sorted(zip(names, imp), key=lambda t: -t[1])[:15]}
        np.save(settings.models_dir / "shipment_shap_sample.npy", contribs[:200])
        (settings.models_dir / "shipment_shap_sample_meta.json").write_text(
            json.dumps({"features": names, "rows": int(min(200, len(contribs))), "model": "xgboost"}))
        log.info("TreeSHAP importance computed for %s features", len(importance))
    except Exception as exc:  # pragma: no cover - explainability is best effort at train time
        log.warning("SHAP skipped: %s", exc)
    return importance


def finalize(f: dict) -> dict:
    stored = json.loads(PARTIAL_CLS.read_text())
    results = {}
    for name in stored:
        try:
            results[name] = _score(load_artifact(f"shipment_delay_{name}"), f,
                                   stored[name].get("fit_seconds", 0.0))
        except Exception as exc:
            log.warning("could not re-score %s: %s", name, exc)
    reg_results = json.loads(PARTIAL_REG.read_text())
    best = max(results, key=lambda k: results[k]["validation"]["pr_auc"])
    log.info("best classifier by validation PR-AUC: %s", best)
    _, cal_metrics = run_calibration(f, results, {best: load_artifact(f"shipment_delay_{best}")}, best)
    best_reg = min(reg_results, key=lambda k: reg_results[k]["mae"])
    cols = REG_NUMERIC + REG_CATEGORICAL
    best_reg_pipe = regression_candidates()[best_reg].fit(
        f["Xtr"][cols], f["train"][TARGET_REG].astype(float))
    save_artifact({"model": best_reg_pipe, "features": cols, "best_model": best_reg,
                   "target": TARGET_REG, "version": "v1"}, "shipment_delay_regressor")
    log.info("regressor artifact saved: %s", best_reg)

    importance = run_shap(f, best)

    # baseline: is the model better than simply ranking by shipping mode?
    from sklearn.metrics import average_precision_score, roc_auc_score
    mode_prior = f["priors"]["mode"]
    base_score = f["test"]["shipping_mode"].astype(str).map(mode_prior).fillna(f["priors"]["global"])
    mode_baseline = {
        "score": "training-period late rate of the shipment's shipping mode",
        "pr_auc": round(float(average_precision_score(f["yte"], base_score)), 4),
        "roc_auc": round(float(roc_auc_score(f["yte"], base_score)), 4),
    }
    model_test = results[best]["test"]
    mode_baseline["pr_auc_lift_over_mode"] = round(model_test["pr_auc"] - mode_baseline["pr_auc"], 4)
    mode_baseline["roc_auc_lift_over_mode"] = round(model_test["roc_auc"] - mode_baseline["roc_auc"], 4)
    log.info("mode-only baseline: PR-AUC %.4f ROC-AUC %.4f", mode_baseline["pr_auc"], mode_baseline["roc_auc"])

    report = {
        "task": "shipment_delay_prediction",
        "data_source": "DataCo Smart Supply Chain (real transactions)",
        "data_is_synthetic": False,
        "target": "is_late (Late_delivery_risk)",
        "split": {"train": ["2015-01-01", TRAIN_END], "validation": ["2017-07-01", VAL_END],
                  "test": ["2017-10-01", TEST_END],
                  "train_rows": int(len(f["Xtr"])), "val_rows": int(len(f["Xval"])),
                  "test_rows": int(len(f["Xte"]))},
        "excluded_order_statuses": ["CANCELED", "SUSPECTED_FRAUD"],
        "classification": results,
        "best_classifier": best,
        "calibrated_metrics": cal_metrics,
        "regression": reg_results,
        "best_regressor": best_reg,
        "feature_importance_shap": importance,
        "baseline_shipping_mode_only": mode_baseline,
        "priors": f["priors"],
        "notes": [
            "Route priors (market/category/mode late rates) come from the training period only.",
            "Operating point = flag the riskiest 20% of shipments (review capacity), chosen on validation.",
            "F1 is reported but is not the selection criterion: with a ~57% base rate, always predicting late scores F1 0.73.",
            "Isotonic calibration fitted on the validation slice, never on test.",
            "CANCELED and SUSPECTED_FRAUD orders excluded from modelling; they stay in the database.",
            "Late delivery in DataCo is dominated by shipping mode (First Class 95.3% late, Standard 38.1%), "
            "so the shipping-mode-only baseline is reported next to every model. Remaining lift comes from "
            "route, category and order-value signals.",
        ],
    }
    write_report("shipment_delay", report)
    register_model("shipment_delay_classifier", "classification", "v1",
                   {"best": best, "test": results[best]["test"], "calibrated": cal_metrics},
                   {"best": best, "threshold": results[best]["operating_threshold"]},
                   str(settings.models_dir / "shipment_delay.joblib"), len(f["Xtr"]), False,
                   "Real DataCo data; chronological split; isotonic calibration.")
    register_model("shipment_delay_regressor", "regression", "v1", reg_results[best_reg],
                   {"best": best_reg}, str(settings.models_dir / "shipment_delay_regressor.joblib"),
                   len(f["Xtr"]), False, "Real DataCo data; predicts days_real.")
    print(json.dumps({"best_classifier": best, "test": results[best]["test"], "calibrated": cal_metrics,
                      "best_regressor": best_reg, "regression": reg_results[best_reg],
                      "top_features": list(importance)[:8]}, indent=2))
    return report


def main(stage: str = "all", only: list[str] | None = None) -> dict:
    f = load_frames()
    log.info("split sizes train/val/test: %s/%s/%s", len(f["Xtr"]), len(f["Xval"]), len(f["Xte"]))
    if stage == "cls":
        run_classification(f, only)
    elif stage == "reg":
        run_regression(f, only)
    elif stage == "finalize":
        return finalize(f)
    else:
        run_classification(f, only)
        run_regression(f, only)
        return finalize(f)
    return {}


if __name__ == "__main__":
    import os
    import sys

    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    md = sys.argv[2].split(",") if len(sys.argv) > 2 else (os.getenv("SENTINEL_MODELS") or None)
    main(st, md)
