"""
main.py
=======
When to Intervene: Predicting User Receptivity to Mobile Notifications
from Passive Behavioral Signals

UbiComp/ISWC 2026 Poster Paper
https://github.com/alfredkondoro/when-to-intervene-evaluations

Orchestrates the full analysis pipeline end to end:
  Step 1  Valid user filtering
  Step 2  Source cache build
  Step 3  Feature extraction
  Step 4  Panel assembly
  Step 5  Feature engineering
  Step 6  Ablation study (48h-only vs 48h + PiT)
  Step 7  SHAP analysis
  Step 8  Quartile gating analysis
  Step 9  Contextual patterns
  Step 10 Paper numbers summary

Usage
-----
1. Install dependencies:
       pip install -r requirements.txt

2. Update config.py with your data paths.

3. Run:
       python main.py

Expected runtime: 20-40 minutes (dominated by source cache build
and feature extraction).
"""

import os
import sys
import time
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    ROOT, INTERVENTION_CSV, SCHEDULE_CSV, OUT_DIR,
    VALID_DAY_THRESHOLD, FEATURES_48H, FEATURES_PIT
)

# Pipeline modules
import pipeline.01_valid_users    as step1
import pipeline.02_source_cache   as step2
import pipeline.03_feature_extraction as step3
import pipeline.04_panel_assembly  as step4
import pipeline.05_feature_engineering as step5

# Model modules
import models.ablation as ablation_runner

# Analysis modules
import analysis.shap_analysis       as shap_runner
import analysis.quartile_analysis   as quartile_runner
import analysis.contextual_patterns as context_runner


# ── Allowed users from EVA deployment ─────────────────────────────────────
# These are the user IDs present in the filtered_userdata directory.
# Update this list to match your deployment cohort.
ALLOWED_USERS = [
    f"cmp1_usr{uid}" for uid in [
        856,855,853,851,850,849,852,854,844,845,847,843,842,840,839,838,837,
        836,841,833,831,829,828,824,826,827,835,823,822,821,820,819,817,816,
        818,813,812,811,806,805,804,802,801,797,795,794,798,793,792,803,791,
        790,789,787,786,788,780,781,717,774,772,771,773,770,767,766,679,764,
        765,716,760,759,758,761,757,755,763,753,751,684,749,745,744,743,742,
        741,747,754,740,738,735,733,732,731,728,734,730,729,737,722,720,718,
        719,712,711,710,709,714,713,706,705,707,721,703,715,708,695,699,696,
        698,700,702,694,693,691,690,688,687,686,684,692
    ]
]


def load_interventions(valid_users: list) -> tuple:
    """Load and label intervention data."""
    interv = pd.read_csv(INTERVENTION_CSV)
    interv.columns = [c.strip().lower() for c in interv.columns]
    interv["user"] = interv["user"].apply(
        lambda u: u if str(u).startswith("cmp1_usr")
        else f"cmp1_usr{str(u).strip()}"
    )
    interv["intervention_date"] = pd.to_datetime(
        interv["intervention_date"], errors="coerce"
    )
    interv["slot"]          = pd.to_numeric(interv["slot"],
                                            errors="coerce").fillna(0).astype(int)
    interv["effectiveness"] = pd.to_numeric(interv["effectiveness"],
                                            errors="coerce")
    interv = interv[interv["user"].isin(valid_users)].copy()

    # All instances for feature extraction
    KEYS = ["user", "intervention_date", "slot"]
    interventions_all = interv[KEYS].drop_duplicates().reset_index(drop=True)

    # Labeled instances (exclude effectiveness==3)
    interv_labeled = interv[interv["effectiveness"] != 3].dropna(
        subset=["effectiveness"]
    ).copy()
    interv_labeled["receptive"] = (
        interv_labeled["effectiveness"] >= 1
    ).astype(int)
    interv_labeled["failure"] = 1 - interv_labeled["receptive"]

    print(f"[Data] Labeled instances: {len(interv_labeled)}")
    print(f"       Receptive (1): {interv_labeled['receptive'].sum()} "
          f"({interv_labeled['receptive'].mean()*100:.1f}%)")
    print(f"       Non-receptive: {(interv_labeled['receptive']==0).sum()} "
          f"({(interv_labeled['receptive']==0).mean()*100:.1f}%)")

    return interventions_all, interv_labeled


def load_schedule(valid_users: list,
                  interventions_all: pd.DataFrame) -> pd.DataFrame:
    """Load delivery schedule or create default."""
    KEYS = ["user", "intervention_date", "slot"]
    if SCHEDULE_CSV and os.path.exists(str(SCHEDULE_CSV)):
        sched = pd.read_csv(SCHEDULE_CSV)
        sched.columns = [c.strip().lower() for c in sched.columns]
        sched["user"] = sched["user"].astype(str)
        sched["intervention_date"] = pd.to_datetime(
            sched["intervention_date"], errors="coerce"
        )
        sched["slot"] = pd.to_numeric(
            sched["slot"], errors="coerce"
        ).fillna(0).astype(int)
        sched_cols = [c for c in ["int_avg", "lower_hour", "upper_hour",
                                   "dow", "intervention_dt"]
                      if c in sched.columns]
        print(f"[Data] Schedule loaded: {len(sched)} rows")
        return sched[KEYS + sched_cols]
    else:
        print("[Data] No schedule file — using default delivery hour 14:00")
        sched = interventions_all.copy()
        sched["int_avg"]    = 14.0
        sched["lower_hour"] = 13.0
        sched["upper_hour"] = 15.0
        sched["dow"] = pd.to_datetime(
            sched["intervention_date"]
        ).dt.day_name()
        return sched


def print_paper_numbers(df, results_48h, results_all,
                        importance_df, dim_imp,
                        context_stats, quartile_stats):
    """Print all numbers needed for the paper in one block."""
    print("\n" + "=" * 65)
    print("PAPER NUMBERS")
    print("=" * 65)

    print("\n--- Table 1: Dataset ---")
    print(f"  Participants:          {df['user'].nunique()}")
    print(f"  Total instances:       {len(df)}")
    print(f"  Receptive (1):         {df['receptive'].sum()} "
          f"({df['receptive'].mean()*100:.1f}%)")
    print(f"  Non-receptive (0):     {(df['receptive']==0).sum()} "
          f"({(df['receptive']==0).mean()*100:.1f}%)")
    print(f"  Interventions/user:    "
          f"{df.groupby('user').size().mean():.1f} "
          f"(SD={df.groupby('user').size().std():.1f})")
    print(f"  Date range:            "
          f"{df['intervention_date'].min()} to "
          f"{df['intervention_date'].max()}")

    print("\n--- Table 3: Ablation Study ---")
    all_results = [r for r in results_48h + results_all
                   if r["_y_true"] is not None or r["AUC-ROC"] is not None]
    for r in all_results:
        auc_str = f"{r['AUC-ROC']:.4f}+/-{r['AUC std']:.4f}" \
            if r["AUC std"] is not None else f"{r['AUC-ROC']:.4f}"
        f1_str  = f"{r['F1 (macro)']:.4f}" \
            if r["F1 (macro)"] is not None else "  --  "
        mcc_str = f"{r['MCC']:.4f}" \
            if r["MCC"] is not None else "  --  "
        print(f"  {r['Model']:<30} AUC={auc_str}  "
              f"F1={f1_str}  MCC={mcc_str}")

    print("\n--- SHAP Dimensions ---")
    for dim, val in dim_imp.items():
        print(f"  {dim:<18}: {val:.4f}")

    print("\n--- Top 5 Features ---")
    print(importance_df.head(5)[
        ["feature", "dimension", "mean_abs_shap"]
    ].to_string(index=False))

    print("\n--- Diurnal Pattern ---")
    print(f"  Peak:   {context_stats.get('peak_hour')}:00 "
          f"({context_stats.get('peak_rate', 0)*100:.1f}%)")
    print(f"  Trough: {context_stats.get('trough_hour')}:00 "
          f"({context_stats.get('trough_rate', 0)*100:.1f}%)")

    if quartile_stats:
        print("\n--- Quartile Gating Analysis ---")
        print(f"  Top quartile:    "
              f"{quartile_stats.get('q4_rate', 0)*100:.1f}%")
        print(f"  Bottom quartile: "
              f"{quartile_stats.get('q1_rate', 0)*100:.1f}%")
        print(f"  Spread:          "
              f"+{quartile_stats.get('spread_pp', 0):.1f} pp")


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 65)
    print("WHEN TO INTERVENE: RECEPTIVITY PREDICTION PIPELINE")
    print("=" * 65)

    # Step 1: Valid users
    valid_users = step1.run(ALLOWED_USERS)

    # Load intervention data
    interventions_all, interv_labeled = load_interventions(valid_users)
    schedule = load_schedule(valid_users, interventions_all)

    # Step 2: Source cache
    cache = step2.run(valid_users)

    # Step 3: Feature extraction
    features_df = step3.run(cache, interventions_all, schedule)

    # Step 4: Panel assembly
    panel = step4.run(features_df, interv_labeled)

    # Step 5: Feature engineering
    df, X_48h, X_all, y, groups = step5.run(panel)

    # Step 6: Ablation study
    results_48h, results_all = ablation_runner.run(
        X_48h, X_all, y, groups
    )

    # Step 7: SHAP analysis
    feat_all = [f for f in FEATURES_48H + FEATURES_PIT
                if f in df.columns]
    importance_df, dim_imp = shap_runner.run(X_all, y, feat_all)

    # Step 8: Quartile gating
    quartile_stats = quartile_runner.run(results_48h)

    # Step 9: Contextual patterns
    context_stats = context_runner.run(df)

    # Step 10: Paper numbers
    print_paper_numbers(
        df, results_48h, results_all,
        importance_df, dim_imp,
        context_stats, quartile_stats
    )

    total = time.time() - t_start
    print(f"\nTotal runtime: {total/60:.1f} minutes")
    print(f"All outputs saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()
