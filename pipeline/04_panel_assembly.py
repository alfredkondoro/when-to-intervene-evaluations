"""
pipeline/04_panel_assembly.py
=============================
Step 4: Assemble the final analysis panel.

Merges extracted features with intervention labels (receptive/non-receptive)
and saves the panel to disk.

Input:  features_df, interv_labeled DataFrame
Output: panel DataFrame, panel_features_full.csv
"""

import os
import pandas as pd
from config import OUT_DIR


def run(features_df: pd.DataFrame,
        interv_labeled: pd.DataFrame) -> pd.DataFrame:
    """
    Merge features with receptivity labels.

    Parameters
    ----------
    features_df    : output of pipeline/03_feature_extraction.py
    interv_labeled : intervention DataFrame with receptive column

    Returns
    -------
    panel : pd.DataFrame ready for feature engineering
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    KEYS = ["user", "intervention_date", "slot"]

    features_df["intervention_date"] = pd.to_datetime(
        features_df["intervention_date"])
    interv_labeled["intervention_date"] = pd.to_datetime(
        interv_labeled["intervention_date"])

    panel = features_df.merge(
        interv_labeled[KEYS + ["effectiveness", "failure", "receptive"]],
        on=KEYS,
        how="inner"
    ).sort_values(KEYS).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, "panel_features_full.csv")
    panel.to_csv(out_path, index=False)

    print(f"[04] Panel assembled: {panel.shape}")
    print(f"     Users:           {panel['user'].nunique()}")
    print(f"     Receptive (1):   {panel['receptive'].sum()} "
          f"({panel['receptive'].mean()*100:.1f}%)")
    print(f"     Non-receptive:   {(panel['receptive']==0).sum()} "
          f"({(panel['receptive']==0).mean()*100:.1f}%)")
    print(f"     Saved: {out_path}")
    return panel
