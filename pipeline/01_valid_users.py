"""
pipeline/01_valid_users.py
==========================
Step 1: Filter to users meeting the minimum valid day threshold.

A valid day is any calendar date on which at least one screen state
event was recorded in source_3. Users with fewer than VALID_DAY_THRESHOLD
valid days are excluded from the analysis.

Input:  ROOT directory of filtered_userdata
Output: List of valid user IDs, threshold curve CSV, threshold plot PNG
"""

import os
import ast
import time
import pandas as pd
import matplotlib.pyplot as plt
from config import ROOT, VALID_DAY_THRESHOLD, OUT_DIR


def count_valid_days(user_dir: str) -> int:
    """Count calendar days with at least one screen event in source_3."""
    path = os.path.join(user_dir, "source_3", "data_source_3.csv")
    if not os.path.exists(path):
        return 0
    try:
        df = pd.read_csv(path, header=None,
                         names=["source_id", "timestamp", "value"])
        dates = set()
        for val in df["value"].dropna():
            try:
                payload = ast.literal_eval(str(val))
                ts = payload.get("timestamp", "")
                if ts:
                    dates.add(str(ts)[:10])
            except Exception:
                continue
        return len(dates)
    except Exception:
        return 0


def run(allowed_users: list) -> list:
    """
    Filter allowed_users to those meeting VALID_DAY_THRESHOLD.

    Parameters
    ----------
    allowed_users : list of str
        Full list of user IDs present in the deployment.

    Returns
    -------
    valid_users : list of str
        User IDs meeting the threshold.
    """
    os.makedirs(OUT_DIR, exist_ok=True)

    all_dirs = sorted([
        u for u in allowed_users
        if os.path.isdir(os.path.join(ROOT, u))
    ])
    print(f"[01] Counting valid days for {len(all_dirs)} users...")
    t0 = time.time()

    user_valid_days = {}
    for i, user in enumerate(all_dirs):
        user_valid_days[user] = count_valid_days(os.path.join(ROOT, user))
        if (i + 1) % 30 == 0:
            print(f"     {i+1}/{len(all_dirs)} processed...")

    print(f"     Done in {(time.time()-t0)/60:.1f} min.")

    # Threshold curve
    threshold_df = pd.DataFrame(
        [(t, sum(1 for v in user_valid_days.values() if v >= t))
         for t in range(0, 61)],
        columns=["threshold", "n_users"]
    )
    threshold_df.to_csv(
        os.path.join(OUT_DIR, "valid_day_threshold.csv"), index=False
    )

    at_threshold = threshold_df[
        threshold_df["threshold"] == VALID_DAY_THRESHOLD
    ]["n_users"].values[0]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(threshold_df["threshold"], threshold_df["n_users"],
            color="#2c7bb6", lw=2, marker="o", ms=3)
    ax.axvline(VALID_DAY_THRESHOLD, color="red", linestyle="--", lw=1.5,
               label=f">={VALID_DAY_THRESHOLD} days: {at_threshold} users")
    ax.set_xlabel("Threshold (Min Valid Days)", fontsize=11)
    ax.set_ylabel("Users Meeting Threshold", fontsize=11)
    ax.set_title("Valid Day Threshold", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_valid_day_threshold.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    valid_users = [u for u, d in user_valid_days.items()
                   if d >= VALID_DAY_THRESHOLD]
    print(f"[01] Valid users (>={VALID_DAY_THRESHOLD} days): {len(valid_users)}")
    return valid_users
