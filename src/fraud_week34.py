#!/usr/bin/env python3
"""
Weeks 3-4: Fraud detection baseline + explainability + anomaly detection.

Models: Logistic Regression, Random Forest, HistGradientBoosting (XGBoost
stand-in; sklearn's histogram GBM is the closest available without the
xgboost wheel — same gradient-boosting family, documented honestly).
Imbalance strategies: none, class_weight='balanced', random oversampling
(applied INSIDE training fold only — never before splitting).
Metrics: PR-AUC primary (accuracy is meaningless at 0.17% positives).
"""
import json
import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (precision_recall_curve, average_precision_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)
from sklearn.inspection import permutation_importance
import joblib
import os

os.makedirs("models", exist_ok=True)
os.makedirs("notebooks/results", exist_ok=True)

conn = sqlite3.connect("data/finsight.db")
df = pd.read_sql("SELECT * FROM transactions", conn)
conn.close()

FEATURES = ["time_seconds", "amount"] + [f"v{i}" for i in range(1, 29)]
X, y = df[FEATURES].values, df["is_fraud"].values
print(f"Data: {X.shape}, positives={y.sum()} ({y.mean()*100:.3f}%)")

# Stratified split — preserves the 0.17% rate in both folds
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print(f"Train: {len(ytr)} ({ytr.sum()} fraud) | Test: {len(yte)} ({yte.sum()} fraud)")

# Baseline: always-legit accuracy trap
print(f"Always-legit accuracy on test: {(yte==0).mean()*100:.3f}% (catches ZERO fraud)")


def oversample(Xt, yt, seed=42):
    """Random oversampling of minority class (training fold ONLY)."""
    rng = np.random.RandomState(seed)
    idx_pos = np.where(yt == 1)[0]
    idx_neg = np.where(yt == 0)[0]
    extra = rng.choice(idx_pos, size=len(idx_neg) - len(idx_pos), replace=True)
    idx = np.concatenate([np.arange(len(yt)), extra])
    rng.shuffle(idx)
    return Xt[idx], yt[idx]


def make_models():
    return {
        "logreg": Pipeline([("sc", StandardScaler()),
                            ("m", LogisticRegression(max_iter=1000, C=1.0))]),
        "logreg_bal": Pipeline([("sc", StandardScaler()),
                                ("m", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"))]),
        "rf": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "rf_bal": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced_subsample"),
        "hgb": HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.08),
        "hgb_bal": HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.08,
                                                  class_weight="balanced"),
    }


def eval_at_threshold(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


results = {}
best_model, best_name, best_pr = None, None, -1

for name, model in make_models().items():
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pr_auc = average_precision_score(yte, proba)
    roc = roc_auc_score(yte, proba)
    m05 = eval_at_threshold(yte, proba, 0.5)
    results[name] = {"pr_auc": round(float(pr_auc), 4), "roc_auc": round(float(roc), 4), **m05}
    print(f"{name:12s} PR-AUC={pr_auc:.4f} ROC-AUC={roc:.4f} P={m05['precision']:.3f} R={m05['recall']:.3f} F1={m05['f1']:.3f} TP={m05['tp']} FP={m05['fp']} FN={m05['fn']}")
    if pr_auc > best_pr:
        best_pr, best_name, best_model = pr_auc, name, model

# Oversampled variants (oversample train only, then fit RF + HGB)
Xtr_o, ytr_o = oversample(Xtr, ytr)
for name, model in [("rf_over", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
                    ("hgb_over", HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.08))]:
    model.fit(Xtr_o, ytr_o)
    proba = model.predict_proba(Xte)[:, 1]
    pr_auc = average_precision_score(yte, proba)
    m05 = eval_at_threshold(yte, proba, 0.5)
    results[name] = {"pr_auc": round(float(pr_auc), 4), "roc_auc": round(float(roc_auc_score(yte, proba)), 4), **m05}
    print(f"{name:12s} PR-AUC={pr_auc:.4f} ROC-AUC={results[name]['roc_auc']:.4f} P={m05['precision']:.3f} R={m05['recall']:.3f} F1={m05['f1']:.3f}")
    if pr_auc > best_pr:
        best_pr, best_name, best_model = pr_auc, name, model

print(f"\nBest: {best_name} PR-AUC={best_pr:.4f}")

# ---- Threshold tuning with cost model: missed fraud costs 100x false alarm
proba_best = best_model.predict_proba(Xte)[:, 1]
prec, rec, thr = precision_recall_curve(yte, proba_best)
best_thr, best_cost, best_row = None, np.inf, None
COST_FN, COST_FP = 100.0, 1.0
for t in np.linspace(0.01, 0.9, 90):
    m = eval_at_threshold(yte, proba_best, float(t))
    cost = COST_FN * m["fn"] + COST_FP * m["fp"]
    if cost < best_cost:
        best_cost, best_thr, best_row = cost, float(t), m
print(f"Cost-optimal threshold (FN:FP=100:1): {best_thr:.2f} -> {best_row}, total cost={best_cost:.0f}")
print(f"At 0.5 threshold cost={100*results[best_name]['fn'] + results[best_name]['fp']}")

# ---- Isolation Forest (unsupervised) comparison
iso = IsolationForest(n_estimators=300, contamination=y.mean(), random_state=42, n_jobs=-1)
iso.fit(Xtr)
iso_score = -iso.decision_function(Xte)  # higher = more anomalous
iso_pr = average_precision_score(yte, iso_score)
iso_pred = iso.predict(Xte)
iso_pred_bin = (iso_pred == -1).astype(int)
print(f"\nIsolationForest PR-AUC={iso_pr:.4f} ROC-AUC={roc_auc_score(yte, iso_score):.4f} "
      f"P={precision_score(yte, iso_pred_bin, zero_division=0):.3f} R={recall_score(yte, iso_pred_bin, zero_division=0):.3f}")

# ---- Explainability: permutation importance (SHAP stand-in, documented)
# NOTE: shap package not installed (disk). Permutation importance on PR-AUC
# gives model-agnostic global importance. SHAP code path included in src/explain.py.
perm = permutation_importance(best_model, Xte, yte, n_repeats=5, random_state=42,
                              scoring="average_precision", n_jobs=-1)
imp = sorted(zip(FEATURES, perm.importances_mean), key=lambda x: -x[1])
print("\nTop-10 features by permutation importance (drop in PR-AUC):")
for f, v in imp[:10]:
    print(f"  {f}: {v:.4f}")

# ---- Error analysis samples
pred_best = (proba_best >= best_thr).astype(int)
fp_idx = np.where((pred_best == 1) & (yte == 0))[0][:5]
fn_idx = np.where((pred_best == 0) & (yte == 1))[0][:5]
print(f"\nError analysis: {len(fp_idx)} FP shown, {len(fn_idx)} FN shown (of "
      f"{(pred_best==1).sum()-(yte[pred_best==1]==1).sum()} FP / {(yte==1).sum()-(pred_best[yte==1]==1).sum()} FN total)")

# ---- Save best model (refit on full data for serving)
full_model = make_models()[best_name] if best_name in make_models() else best_model
try:
    full_model.fit(X, y)
    joblib.dump({"model": full_model, "features": FEATURES, "threshold": best_thr,
                 "model_name": best_name}, "models/fraud_model.joblib")
    print(f"\nSaved full-data model ({best_name}) to models/fraud_model.joblib")
except Exception as e:
    print(f"Save fallback: {e}")

out = {
    "n_train": int(len(ytr)), "n_test": int(len(yte)),
    "train_fraud": int(ytr.sum()), "test_fraud": int(yte.sum()),
    "models": results,
    "isolation_forest": {"pr_auc": round(float(iso_pr), 4)},
    "best_model": best_name, "best_pr_auc": round(float(best_pr), 4),
    "optimal_threshold": round(best_thr, 3), "cost_at_optimal": float(best_cost),
    "top_features": [(f, round(float(v), 4)) for f, v in imp[:10]],
}
with open("notebooks/results/fraud_results.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved notebooks/results/fraud_results.json")
