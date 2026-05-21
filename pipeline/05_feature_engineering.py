"""
pipeline/05_feature_engineering.py
====================================
Step 5: Derive final features and prepare X, y, groups.

Adds cyclic time-of-day encoding, day-of-week, window width,
rolling historical acceptance rate, and boolean conversions.
Returns X_48h, X_all, y, groups for model training.

Input:  panel DataFrame
Output: df (engineered), X_48h, X_all, y, groups
"""

import numpy as np
import pandas as pd
from config import FEATURES_48H, FEATURES_PIT


def run(panel: pd.DataFrame):
    """
    Apply feature engineering to the assembled panel.

    Returns
    -------
    df      : pd.DataFrame with all derived features
    X_48h   : feature matrix (48h features only)
    X_all   : feature matrix (48h + PiT features)
    y       : binary receptivity labels
    groups  : user IDs for GroupKFold
    """
    df = panel.copy()

    # Boolean conversions
    bool_cols = [
        "no_unlock_in_48h", "all_approved",
        "pit_screen_on", "pit_is_stationary", "pit_is_walking",
        "pit_in_vehicle", "pit_app_active_10min",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map(
                {"True": 1, "False": 0, True: 1, False: 0, 1: 1, 0: 0}
            ).fillna(0).astype(int)

    # Cyclic time-of-day
    df["int_avg"]     = pd.to_numeric(df["int_avg"], errors="coerce")
    df["hour_of_day"] = df["int_avg"].fillna(14)
    df["tod_sin"]     = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["tod_cos"]     = np.cos(2 * np.pi * df["hour_of_day"] / 24)

    # Day of week
    DOW_MAP = {"Monday": 0, "Tuesday": 1, "Wednesday": 2,
               "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    if "dow" in df.columns:
        df["dow_num"] = df["dow"].map(DOW_MAP).fillna(-1).astype(int)
    else:
        df["dow_num"] = pd.to_datetime(
            df["intervention_date"]).dt.dayofweek

    # Delivery window width
    if "upper_hour" in df.columns and "lower_hour" in df.columns:
        df["window_width"] = (
            pd.to_numeric(df["upper_hour"], errors="coerce") -
            pd.to_numeric(df["lower_hour"], errors="coerce")
        ).fillna(2.0)
    else:
        df["window_width"] = 2.0

    # Rolling historical acceptance rate (no leakage)
    df = df.sort_values(
        ["user", "intervention_date", "slot"]
    ).reset_index(drop=True)
    df["hist_accept_rate"] = df.groupby("user")["receptive"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["slot"] = pd.to_numeric(df["slot"], errors="coerce").fillna(1)

    # Build feature matrices
    feat_48h = [f for f in FEATURES_48H if f in df.columns]
    feat_pit  = [f for f in FEATURES_PIT  if f in df.columns]
    feat_all  = feat_48h + feat_pit

    X_48h  = df[feat_48h].copy()
    X_all  = df[feat_all].copy()
    y      = df["receptive"].astype(int)
    groups = df["user"].astype(str)

    print(f"[05] Feature engineering complete.")
    print(f"     48h features:       {len(feat_48h)}")
    print(f"     PiT features:       {len(feat_pit)}")
    print(f"     Total features:     {len(feat_all)}")
    print(f"     Instances:          {len(df)}")
    print(f"     Class balance:      {y.value_counts().to_dict()}")

    miss = X_all.isna().sum()
    if miss.sum() > 0:
        print(f"     Missing values:")
        print(miss[miss > 0].to_string())

    return df, X_48h, X_all, y, groups
