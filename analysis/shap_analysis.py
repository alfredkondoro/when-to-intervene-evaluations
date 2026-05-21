"""
analysis/shap_analysis.py
=========================
SHAP feature importance analysis.

Fits the best model on the full dataset and computes SHAP values.
Produces feature importance by individual feature and by dimension.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from config import SEED, DIMENSION_MAP, DIM_COLORS, OUT_DIR


def run(X: pd.DataFrame, y: pd.Series,
        feature_names: list) -> tuple:
    """
    Compute SHAP importance for RF on full feature set.

    Returns
    -------
    importance_df : per-feature SHAP importance
    dim_imp       : per-dimension SHAP importance
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    print("[SHAP] Fitting RF on full dataset...")
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    X_prep = prep.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=5,
        class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    rf.fit(X_prep, y)

    explainer   = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_prep)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    mean_shap = np.abs(sv).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature":       feature_names,
        "mean_abs_shap": mean_shap,
    })
    importance_df["dimension"] = importance_df["feature"].map(
        lambda f: DIMENSION_MAP.get(f, "Other")
    )
    importance_df = importance_df.sort_values(
        "mean_abs_shap", ascending=False
    )

    dim_imp = (
        importance_df.groupby("dimension")["mean_abs_shap"]
        .sum().sort_values(ascending=False)
    )

    print("[SHAP] Top 10 features:")
    print(importance_df.head(10)[
        ["feature", "dimension", "mean_abs_shap"]
    ].to_string(index=False))
    print("\n[SHAP] Importance by dimension:")
    print(dim_imp.to_string())

    # Save CSVs
    importance_df.to_csv(
        os.path.join(OUT_DIR, "shap_feature_importance.csv"), index=False
    )
    dim_imp.reset_index().to_csv(
        os.path.join(OUT_DIR, "shap_by_dimension.csv"), index=False
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    top15     = importance_df.head(15)
    bar_colors = [DIM_COLORS.get(d, "#999") for d in top15["dimension"]]
    axes[0].barh(top15["feature"][::-1],
                 top15["mean_abs_shap"][::-1],
                 color=bar_colors[::-1], alpha=0.9)
    axes[0].set_xlabel("Mean |SHAP value|", fontsize=11)
    axes[0].set_title("Top 15 Features", fontsize=12, fontweight="bold")
    lp = [mpatches.Patch(color=c, label=d)
          for d, c in DIM_COLORS.items()
          if d in top15["dimension"].values]
    axes[0].legend(handles=lp, loc="lower right", fontsize=8)
    axes[0].spines[["top", "right"]].set_visible(False)

    dc = [DIM_COLORS.get(d, "#999") for d in dim_imp.index]
    axes[1].bar(dim_imp.index, dim_imp.values,
                color=dc, alpha=0.9, edgecolor="white")
    for i, (d, v) in enumerate(dim_imp.items()):
        axes[1].text(i, v + 0.005, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Sum Mean |SHAP|", fontsize=11)
    axes[1].set_title("Importance by Dimension",
                      fontsize=12, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_shap_importance.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Figure saved: {OUT_DIR}/fig_shap_importance.png")

    return importance_df, dim_imp
