"""
models/evaluate.py
==================
Participant-level GroupKFold evaluation with SMOTE.

Shared evaluation function used by all model runs.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, f1_score, matthews_corrcoef, accuracy_score
)
from imblearn.over_sampling import SMOTE
from config import N_SPLITS, SEED


preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])


def evaluate(clf, X: pd.DataFrame, y: pd.Series,
             groups: pd.Series, label: str) -> dict:
    """
    Evaluate a classifier under participant-level GroupKFold with SMOTE.

    Parameters
    ----------
    clf    : sklearn-compatible classifier
    X      : feature matrix
    y      : binary labels
    groups : participant IDs (no user in both train and test)
    label  : model name for reporting

    Returns
    -------
    dict with AUC, F1, MCC, Accuracy, AUC std, and pooled predictions
    """
    gkf = GroupKFold(n_splits=N_SPLITS)
    y_true_all, y_pred_all, y_prob_all = [], [], []
    fold_aucs = []

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        X_tr = X.iloc[tr].copy()
        X_te = X.iloc[te].copy()
        y_tr = y.iloc[tr]
        y_te = y.iloc[te]

        X_tr_p = preprocessor.fit_transform(X_tr)
        X_te_p = preprocessor.transform(X_te)

        min_class = y_tr.value_counts().min()
        if min_class >= 2:
            try:
                sm = SMOTE(random_state=SEED,
                           k_neighbors=min(5, min_class - 1))
                X_tr_p, y_tr = sm.fit_resample(X_tr_p, y_tr)
            except Exception:
                pass

        clf.fit(X_tr_p, y_tr)
        y_pred = clf.predict(X_te_p)
        y_prob = (clf.predict_proba(X_te_p)[:, 1]
                  if hasattr(clf, "predict_proba")
                  else y_pred.astype(float))

        fold_auc = (roc_auc_score(y_te, y_prob)
                    if len(np.unique(y_te)) > 1 else 0.5)
        fold_aucs.append(fold_auc)
        y_true_all.extend(y_te.tolist())
        y_pred_all.extend(y_pred.tolist())
        y_prob_all.extend(y_prob.tolist())

        print(f"    Fold {fold}: AUC={fold_auc:.3f}  "
              f"n_test={len(te)}  "
              f"users={groups.iloc[te].nunique()}")

    y_t  = np.array(y_true_all)
    y_p  = np.array(y_pred_all)
    y_pr = np.array(y_prob_all)

    auc = roc_auc_score(y_t, y_pr) if len(np.unique(y_t)) > 1 else 0.5
    f1  = f1_score(y_t, y_p, average="macro")
    mcc = matthews_corrcoef(y_t, y_p)
    acc = accuracy_score(y_t, y_p)

    print(f"  OVERALL -> AUC={auc:.4f}  F1={f1:.4f}  "
          f"MCC={mcc:.4f}  Acc={acc:.4f}  "
          f"AUC_std={np.std(fold_aucs):.4f}\n")

    return {
        "Model":      label,
        "AUC-ROC":    round(auc,  4),
        "F1 (macro)": round(f1,   4),
        "MCC":        round(mcc,  4),
        "Accuracy":   round(acc,  4),
        "AUC std":    round(np.std(fold_aucs), 4),
        "_y_true":    y_t,
        "_y_pred":    y_p,
        "_y_prob":    y_pr,
    }
