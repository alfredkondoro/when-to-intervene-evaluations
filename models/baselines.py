"""
models/baselines.py
===================
Informed single-feature baselines.

Tests whether multi-feature models capture signal beyond:
  (i)  historical acceptance rate alone
  (ii) hour-of-day alone
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import numpy as np
from config import N_SPLITS, SEED


def run_informed_baselines(X: pd.DataFrame, y: pd.Series,
                           groups: pd.Series) -> list:
    """
    Evaluate two single-feature informed baselines.

    Returns list of result dicts with AUC and AUC std.
    """
    results = []
    baselines = [
        ("hist_accept_rate", "Hist. accept. rate"),
        ("hour_of_day",      "Hour-of-day only"),
    ]

    print("=" * 60)
    print("INFORMED SINGLE-FEATURE BASELINES")
    print("=" * 60)

    for feature, label in baselines:
        if feature not in X.columns:
            print(f"  Skipping {label}: feature not found")
            continue

        X_single = X[[feature]].copy()
        imp = SimpleImputer(strategy="median")
        X_imp = imp.fit_transform(X_single)

        gkf = GroupKFold(n_splits=N_SPLITS)
        fold_aucs = []

        for tr, te in gkf.split(X_imp, y, groups):
            X_tr, X_te = X_imp[tr], X_imp[te]
            y_tr, y_te = y.iloc[tr], y.iloc[te]

            clf = LogisticRegression(random_state=SEED, max_iter=500)
            clf.fit(X_tr, y_tr)
            y_prob = clf.predict_proba(X_te)[:, 1]

            fold_auc = (roc_auc_score(y_te, y_prob)
                        if len(np.unique(y_te)) > 1 else 0.5)
            fold_aucs.append(fold_auc)

        auc = np.mean(fold_aucs)
        std = np.std(fold_aucs)
        print(f"  {label:<30} AUC={auc:.3f}+/-{std:.3f}")

        results.append({
            "Model":      label,
            "AUC-ROC":    round(auc, 4),
            "F1 (macro)": None,
            "MCC":        None,
            "Accuracy":   None,
            "AUC std":    round(std, 4),
            "_y_true":    None,
            "_y_pred":    None,
            "_y_prob":    None,
        })

    return results
