"""
analysis/contextual_patterns.py
================================
Contextual and temporal receptivity patterns.

Produces:
  - Diurnal receptivity pattern (by hour of day)
  - Receptivity by activity mode, screen state, in-vehicle
  - Per-user variability distribution
  - Day-of-week patterns
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from config import OUT_DIR


def run(df: pd.DataFrame) -> dict:
    """
    Compute and plot all contextual patterns.

    Parameters
    ----------
    df : engineered panel DataFrame

    Returns
    -------
    stats : dict of key findings
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    stats = {}

    # ── Diurnal pattern ───────────────────────────────────────────────────
    hourly = df.groupby(
        df["hour_of_day"].fillna(14).astype(int)
    ).agg(
        receptivity_rate=("receptive", "mean"),
        count=("receptive", "count")
    ).reset_index().rename(columns={"hour_of_day": "hour"})

    peak   = hourly.loc[hourly["receptivity_rate"].idxmax()]
    trough = hourly.loc[hourly["receptivity_rate"].idxmin()]
    stats["peak_hour"]        = int(peak["hour"])
    stats["peak_rate"]        = peak["receptivity_rate"]
    stats["trough_hour"]      = int(trough["hour"])
    stats["trough_rate"]      = trough["receptivity_rate"]

    print(f"[Context] Diurnal peak:   "
          f"{stats['peak_hour']}:00 ({stats['peak_rate']*100:.1f}%)")
    print(f"[Context] Diurnal trough: "
          f"{stats['trough_hour']}:00 ({stats['trough_rate']*100:.1f}%)")
    hourly.to_csv(os.path.join(OUT_DIR, "diurnal_receptivity.csv"),
                  index=False)

    # ── In-vehicle vs stationary ──────────────────────────────────────────
    if "pit_in_vehicle" in df.columns:
        driving     = df[df["pit_in_vehicle"] == 1]["receptive"]
        stationary  = df[df["pit_in_vehicle"] == 0]["receptive"]

        # Chi-square test
        table = np.array([
            [driving.sum(),    len(driving) - driving.sum()],
            [stationary.sum(), len(stationary) - stationary.sum()],
        ])
        chi2, p, _, _ = chi2_contingency(table)

        stats["in_vehicle_rate"]  = driving.mean()
        stats["stationary_rate"]  = stationary.mean()
        stats["in_vehicle_n"]     = len(driving)
        stats["stationary_n"]     = len(stationary)
        stats["in_vehicle_chi2"]  = round(chi2, 3)
        stats["in_vehicle_p"]     = round(p, 4)

        print(f"[Context] In-vehicle: "
              f"{driving.mean()*100:.1f}% (n={len(driving)}) vs "
              f"stationary: {stationary.mean()*100:.1f}% "
              f"(n={len(stationary)}) "
              f"chi2={chi2:.3f} p={p:.4f}")

    # ── Screen state ──────────────────────────────────────────────────────
    if "pit_screen_on" in df.columns:
        screen_on  = df[df["pit_screen_on"] == 1]["receptive"].mean()
        screen_off = df[df["pit_screen_on"] == 0]["receptive"].mean()
        stats["screen_on_rate"]  = screen_on
        stats["screen_off_rate"] = screen_off
        print(f"[Context] Screen ON: {screen_on*100:.1f}%  "
              f"Screen OFF: {screen_off*100:.1f}%")

    # ── Per-user variability ──────────────────────────────────────────────
    user_stats = df.groupby("user").agg(
        n=("receptive", "count"),
        rate=("receptive", "mean")
    ).reset_index()

    stats["per_user_mean"] = user_stats["rate"].mean()
    stats["per_user_std"]  = user_stats["rate"].std()
    stats["per_user_min"]  = user_stats["rate"].min()
    stats["per_user_max"]  = user_stats["rate"].max()

    user_stats.to_csv(os.path.join(OUT_DIR, "per_user_stats.csv"),
                      index=False)

    # ── Figures ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Diurnal
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.bar(hourly["hour"], hourly["count"],
            color="#cccccc", alpha=0.4, zorder=1)
    ax.plot(hourly["hour"], hourly["receptivity_rate"],
            color="#2c7bb6", lw=2.5, marker="o", ms=6,
            markerfacecolor="white", markeredgewidth=2, zorder=2)
    ax.axhline(df["receptive"].mean(), color="gray",
               linestyle="--", alpha=0.7, lw=1.2)
    ax.set_xlabel("Hour of Day", fontsize=10)
    ax.set_ylabel("Receptivity Rate", fontsize=10, color="#2c7bb6")
    ax2.set_ylabel("Count", fontsize=10, color="gray")
    ax.set_title("Diurnal Receptivity Pattern",
                 fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # In-vehicle
    if "pit_in_vehicle" in df.columns:
        ax3 = axes[1]
        veh_df = df.groupby("pit_in_vehicle").agg(
            rate=("receptive", "mean"),
            n=("receptive", "count")
        ).reset_index()
        veh_df["label"] = veh_df["pit_in_vehicle"].map(
            {0: "Not driving", 1: "In vehicle"}
        )
        ax3.bar(veh_df["label"], veh_df["rate"],
                color=["#2c7bb6", "#d7191c"], alpha=0.85,
                edgecolor="white")
        ax3.axhline(df["receptive"].mean(), color="gray",
                    linestyle="--", lw=1.5, alpha=0.7)
        for _, row in veh_df.iterrows():
            ax3.text(_, row["rate"] + 0.005,
                     f"{row['rate']*100:.1f}%\n(n={row['n']})",
                     ha="center", va="bottom", fontsize=9)
        ax3.set_ylabel("Receptivity Rate", fontsize=10)
        ax3.set_title("By Vehicular Motion at Delivery",
                      fontsize=11, fontweight="bold")
        ax3.set_ylim(0, max(veh_df["rate"]) * 1.4)
        ax3.spines[["top", "right"]].set_visible(False)

    # Per-user distribution
    axes[2].hist(user_stats["rate"], bins=15,
                 color="#2c7bb6", alpha=0.85, edgecolor="white")
    axes[2].axvline(user_stats["rate"].mean(), color="#d7191c",
                    linestyle="--", lw=1.5,
                    label=f"Mean={user_stats['rate'].mean():.2f}")
    axes[2].set_xlabel("Per-User Receptivity Rate", fontsize=10)
    axes[2].set_ylabel("Number of Users", fontsize=10)
    axes[2].set_title("Per-User Receptivity Distribution",
                      fontsize=11, fontweight="bold")
    axes[2].legend(fontsize=9)
    axes[2].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_contextual_patterns.png"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Context] Figure saved: "
          f"{OUT_DIR}/fig_contextual_patterns.png")

    return stats
