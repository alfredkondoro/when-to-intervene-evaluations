"""
analysis/quartile_analysis.py
==============================
Retrospective gating analysis.

Ranks all instances by predicted receptivity probability and compares
observed receptivity across quartiles. This demonstrates the practical
utility of the model for adaptive delivery gating.
"""

import os
import numpy as np
import pandas as pd
from config import OUT_DIR


def run(results_48h: list) -> dict:
    """
    Compute quartile analysis from RF (48h only) probabilities.

    Parameters
    ----------
    results_48h : list of result dicts from models/ablation.py

    Returns
    -------
    quartile_stats : dict with rates per quartile
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    # Get RF (48h only) result
    rf_result = next(
        (r for r in results_48h if r["Model"] == "RF (48h only)"),
        None
    )
    if rf_result is None or rf_result["_y_prob"] is None:
        print("[Quartile] RF (48h only) result not found. Skipping.")
        return {}

    y_prob = rf_result["_y_prob"]
    y_true = rf_result["_y_true"]

    # Quartile boundaries
    quartile_bounds = np.percentile(y_prob, [25, 50, 75])
    q_labels = np.digitize(y_prob, quartile_bounds)  # 0=Q1, 3=Q4

    print("[Quartile] Receptivity rate by predicted probability quartile:")
    stats = {}
    for q in range(4):
        mask = q_labels == q
        n    = mask.sum()
        rate = y_true[mask].mean() if n > 0 else 0.0
        label = "lowest" if q == 0 else ("highest" if q == 3 else "")
        print(f"  Q{q+1} ({label}): {rate*100:.1f}%  (n={n})")
        stats[f"Q{q+1}"] = {"rate": rate, "n": int(n)}

    q1_rate = stats["Q1"]["rate"]
    q4_rate = stats["Q4"]["rate"]
    spread  = (q4_rate - q1_rate) * 100

    print(f"\n  Top quartile vs bottom quartile: "
          f"{q4_rate*100:.1f}% vs {q1_rate*100:.1f}% "
          f"(+{spread:.1f} pp)")
    print(f"\n  Interpretation: Instances in the top predicted quartile "
          f"show {spread:.1f} percentage points higher receptivity than "
          f"the bottom quartile, demonstrating the model's practical "
          f"utility for adaptive delivery gating.")

    # Save
    pd.DataFrame([
        {"quartile": f"Q{q+1}", **v}
        for q, v in enumerate(stats.values())
    ]).to_csv(os.path.join(OUT_DIR, "quartile_analysis.csv"), index=False)

    stats["spread_pp"] = spread
    stats["q1_rate"]   = q1_rate
    stats["q4_rate"]   = q4_rate
    return stats
