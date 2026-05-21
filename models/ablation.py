"""
models/ablation.py
==================
Ablation study: 48h-only vs 48h + PiT features.

Runs LR, RF, and XGBoost under both feature conditions.
Returns results_48h and results_all for downstream reporting.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
import xgboost as xgb

from models.evaluate import evaluate
from models.baselines import run_informed_baselines
from config import SEED


def run(X_48h: pd.DataFrame, X_all: pd.DataFrame,
        y: pd.Series, groups: pd.Series) -> tuple:
    """
    Run the full ablation study.

    Parameters
    ----------
    X_48h   : 48h-only feature matrix
    X_all   : full feature matrix (48h + PiT)
    y       : binary labels
    groups  : participant IDs

    Returns
    -------
    results_48h : list of result dicts (Ablation A)
    results_all : list of result dicts (Ablation B)
    """
    results_48h = []
    results_all = []

    # ── Informed baselines ────────────────────────────────────────────────
    baseline_results = run_informed_baselines(X_48h, y, groups)
    results_48h.extend(baseline_results)

    # ── Ablation A: 48h features only ────────────────────────────────────
    print("=" * 60)
    print("ABLATION A: 48H FEATURES ONLY")
    print("=" * 60)

    print("\n--- Majority Baseline ---")
    results_48h.append(evaluate(
        DummyClassifier(strategy="most_frequent"),
        X_48h, y, groups, "Majority Baseline"
    ))

    print("--- Logistic Regression (48h) ---")
    results_48h.append(evaluate(
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                           class_weight="balanced",
                           random_state=SEED),
        X_48h, y, groups, "LR (48h only)"
    ))

    print("--- Random Forest (48h) ---")
    results_48h.append(evaluate(
        RandomForestClassifier(n_estimators=500, max_depth=None,
                               min_samples_leaf=5,
                               class_weight="balanced",
                               random_state=SEED, n_jobs=-1),
        X_48h, y, groups, "RF (48h only)"
    ))

    print("--- XGBoost (48h) ---")
    results_48h.append(evaluate(
        xgb.XGBClassifier(n_estimators=400, max_depth=4,
                          learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=1.0,
                          objective="binary:logistic",
                          eval_metric="logloss",
                          random_state=SEED, n_jobs=-1, verbosity=0),
        X_48h, y, groups, "XGBoost (48h only)"
    ))

    # ── Ablation B: Full features ─────────────────────────────────────────
    print("=" * 60)
    print("ABLATION B: 48H + POINT-IN-TIME FEATURES")
    print("=" * 60)

    print("\n--- Logistic Regression (full) ---")
    results_all.append(evaluate(
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                           class_weight="balanced",
                           random_state=SEED),
        X_all, y, groups, "LR (full)"
    ))

    print("--- Random Forest (full) ---")
    results_all.append(evaluate(
        RandomForestClassifier(n_estimators=500, max_depth=None,
                               min_samples_leaf=5,
                               class_weight="balanced",
                               random_state=SEED, n_jobs=-1),
        X_all, y, groups, "RF (full)"
    ))

    print("--- XGBoost (full) ---")
    results_all.append(evaluate(
        xgb.XGBClassifier(n_estimators=400, max_depth=4,
                          learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, reg_lambda=1.0,
                          objective="binary:logistic",
                          eval_metric="logloss",
                          random_state=SEED, n_jobs=-1, verbosity=0),
        X_all, y, groups, "XGBoost (full)"
    ))

    return results_48h, results_all
