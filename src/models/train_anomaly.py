"""Module 4 - unsupervised anomaly detection on REAL shipment records.

Features: cost per unit, order value, profit margin, quantity, promised vs actual
transit time, discount. Three detectors are compared: Isolation Forest, Local
Outlier Factor and a robust (MAD) z-score rule.

Evaluation: the test period has no ground-truth anomaly labels, so we use a
controlled scenario - inject known corruptions (price x3, quantity x8, +3 days
transit, margin collapse) into a copy of the test set at a known rate and
measure precision@K / recall@K. Results on the un-injected data are reported as
"records for review", never as confirmed fraud.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.data.db import read_sql, session_scope
from src.data.schema import Anomaly
from src.models.common import write_report
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("anomaly")
TRAIN_END = "2017-06-30"
FEATURES = ["unit_price", "quantity", "sales", "profit", "discount_rate",
            "days_scheduled", "days_real", "delay_days", "price_per_unit", "margin"]
FEATURE_LABELS = {
    "unit_price": "unit price", "quantity": "order quantity", "sales": "order value",
    "profit": "order profit", "discount_rate": "discount rate",
    "days_scheduled": "promised transit days", "days_real": "actual transit days",
    "delay_days": "delay vs promise", "price_per_unit": "cost per unit",
    "margin": "profit margin",
}


def load() -> pd.DataFrame:
    df = read_sql("""
        SELECT shipment_id, product_card_id, order_date, market, category, unit_price, quantity,
               sales, profit, discount_rate, days_scheduled, days_real, delay_days
        FROM shipments
    """)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["price_per_unit"] = df["sales"] / df["quantity"].clip(lower=1)
    df["margin"] = df["profit"] / df["sales"].clip(lower=1e-6)
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)


def explain(row: pd.Series, med: pd.Series, scale: pd.Series) -> list[dict]:
    reasons = []
    for f in FEATURES:
        z = (row[f] - med[f]) / max(float(scale[f]), 1e-6)
        if abs(z) >= 3.5:
            reasons.append({"feature": f, "label": FEATURE_LABELS[f], "value": round(float(row[f]), 2),
                            "typical": round(float(med[f]), 2), "robust_z": round(float(z), 2),
                            "direction": "above" if z > 0 else "below"})
    reasons.sort(key=lambda r: -abs(r["robust_z"]))
    return reasons[:3]


def main() -> dict:
    df = load()
    train = df[df["order_date"] <= TRAIN_END]
    test = df[df["order_date"] > TRAIN_END].copy().reset_index(drop=True)
    log.info("anomaly frames: train %s, test %s", len(train), len(test))

    scaler = StandardScaler().fit(train[FEATURES])
    Xtr, Xte = scaler.transform(train[FEATURES]), scaler.transform(test[FEATURES])

    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42, n_jobs=2).fit(Xtr)
    iso_score = -iso.score_samples(Xte)                       # higher = more anomalous
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.02, novelty=True).fit(Xtr)
    lof_score = -lof.score_samples(Xte)

    med = train[FEATURES].median()
    mad = (train[FEATURES] - med).abs().median()
    # robust scale with a floor: several features are zero-inflated, where MAD is 0 and a
    # plain MAD z-score would explode. Floor at 5% of the standard deviation.
    scale = np.maximum(1.4826 * mad, 0.05 * train[FEATURES].std()).replace(0, 1e-6)
    zmat = ((test[FEATURES] - med) / scale).abs()
    stat_score = zmat.max(axis=1).to_numpy()

    def rank(scores):
        order = np.argsort(-np.asarray(scores))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return rank

    detections = {
        "isolation_forest": rank(iso_score),
        "local_outlier_factor": rank(lof_score),
        "robust_zscore": rank(stat_score),
    }
    ensemble_score = np.mean([iso_score / (np.abs(iso_score).max() + 1e-9),
                              lof_score / (np.abs(lof_score).max() + 1e-9),
                              stat_score / (np.abs(stat_score).max() + 1e-9)], axis=0)

    # ---- controlled scenario: inject known anomalies at 2%
    rng = np.random.default_rng(settings.random_seed)
    inj = test.copy()
    n_inj = int(0.02 * len(inj))
    idx = rng.choice(len(inj), n_inj, replace=False)
    kinds = rng.choice(["price_spike", "quantity_spike", "transit_spike", "margin_collapse"], n_inj)
    inj.loc[idx, "is_injected"] = 1
    inj["is_injected"] = inj["is_injected"].fillna(0).astype(int)
    for i, kind in zip(idx, kinds):
        if kind == "price_spike":
            inj.loc[i, ["unit_price", "sales", "price_per_unit"]] *= 3.0
        elif kind == "quantity_spike":
            inj.loc[i, ["quantity"]] *= 8
        elif kind == "transit_spike":
            inj.loc[i, "days_real"] += 3
            inj.loc[i, "delay_days"] += 3
        else:
            inj.loc[i, "profit"] = -abs(inj.loc[i, "sales"]) * 0.35
            inj.loc[i, "margin"] = -0.35
    X_inj = scaler.transform(inj[FEATURES])
    inj_scores = {
        "isolation_forest": -iso.score_samples(X_inj),
        "local_outlier_factor": -lof.score_samples(X_inj),
        "robust_zscore": ((inj[FEATURES] - med) / scale).abs().max(axis=1).to_numpy(),
    }
    y = inj["is_injected"].to_numpy()
    eval_out = {}
    for name, sc in inj_scores.items():
        top = np.argsort(-sc)[:n_inj]
        hits = int(y[top].sum())
        eval_out[name] = {
            "injected": int(n_inj),
            "k": int(n_inj),
            "precision_at_k": round(hits / n_inj, 4),
            "recall_at_k": round(hits / n_inj, 4),
            "random_baseline_precision": round(float(n_inj / len(inj)), 4),
        }
        log.info("%-20s injected-scenario precision@K %.3f (random %.4f)", name,
                 eval_out[name]["precision_at_k"], eval_out[name]["random_baseline_precision"])

    # ---- records for review on real (un-injected) data
    top_idx = np.argsort(-ensemble_score)[:300]
    review = test.loc[top_idx].copy()
    review["anomaly_score"] = np.round(ensemble_score[top_idx], 5)
    review["reasons"] = [explain(test.loc[i], med, scale) for i in top_idx]
    review = review.sort_values("anomaly_score", ascending=False)

    with session_scope() as s:
        s.query(Anomaly).delete()
        for _, r in review.head(200).iterrows():
            s.add(Anomaly(entity_type="shipment", entity_id=str(int(r["shipment_id"])),
                          detected_on=r["order_date"].date(), method="ensemble_iforest_lof_zscore",
                          score=float(r["anomaly_score"]), is_anomaly=1,
                          reasons=r["reasons"], features={k: float(r[k]) for k in FEATURES},
                          is_synthetic=False))

    # a single heavy-tailed feature exceeding 3.5 robust z is common (profit, sales);
    # a record is only "rule-flagged" when at least two features deviate together.
    multi_deviation = (zmat > 3.5).sum(axis=1) >= 2
    flagged_share = float(multi_deviation.mean())
    report = {
        "task": "anomaly_detection",
        "data_source": "DataCo shipment records (real); evaluation scenario injected synthetically",
        "data_is_synthetic": False,
        "features": FEATURES,
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_period_end": TRAIN_END,
        "controlled_evaluation": eval_out,
        "real_data_flags": {
            "records_for_review": int(len(review)),
            "share_with_two_or_more_deviating_features": round(flagged_share, 4),
            "rule": "record flagged when at least 2 features exceed |robust z| >= 3.5",
            "top_reason_features": pd.Series([r["label"] for rs in review["reasons"] for r in rs]).value_counts().head(5).to_dict(),
        },
        "notes": [
            "No ground-truth anomaly labels exist, so quality is measured on a controlled injected scenario.",
            "Flags are 'records for review'; nothing here is labelled fraud.",
            "Each flag carries the top 3 deviating features with robust z-scores as an explanation.",
            "days_real/delay_days are used because detection runs retrospectively over completed shipments.",
        ],
    }
    write_report("anomaly_detection", report)
    print(json.dumps({"controlled_evaluation": eval_out, "records_for_review": int(len(review)),
                      "share_flagged": round(flagged_share, 4),
                      "example": review.head(2)[["shipment_id", "category", "anomaly_score", "reasons"]].to_dict("records")}, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
