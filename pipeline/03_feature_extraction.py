"""
pipeline/03_feature_extraction.py
==================================
Step 3: Extract all features for every intervention instance.

For each intervention we extract:
  - 48h aggregate features (Engagement, Activity, Recency, Exposure)
  - Point-in-time features at the delivery moment (PiT)

Input:  CACHE, interventions DataFrame, schedule DataFrame
Output: features DataFrame (one row per intervention instance)
"""

import time
import numpy as np
import pandas as pd
from datetime import timedelta
from config import (ACTIVITY_WINDOW_MIN, SCREEN_WINDOW_MIN,
                    SOURCES, OUT_DIR)


# ── Cache helpers ─────────────────────────────────────────────────────────

def get(cache: dict, user: str, sid: int) -> pd.DataFrame:
    return cache.get((user, sid), pd.DataFrame())


def win(df: pd.DataFrame, t_start, t_end) -> pd.DataFrame:
    if df.empty or "event_time" not in df.columns:
        return df
    return df[(df["event_time"] >= t_start) &
              (df["event_time"] <= t_end)]


# ── 48h aggregate features ────────────────────────────────────────────────

def feat_unlock(cache, user, t_start, t_end):
    df = get(cache, user, 3)
    empty = dict(unlock_count_48h_pre=0, screen_on_count_48h_pre=0,
                 unlock_to_screen_on_ratio_48h_pre=np.nan,
                 unlocked_duration_minutes_48h_pre=0.0,
                 minutes_since_last_unlock_48h_pre=2880.0,
                 no_unlock_in_48h=1, unlock_state_count_48h_pre=0)
    if df.empty or "state" not in df.columns:
        return empty
    w = win(df, t_start, t_end)
    if w.empty:
        return empty
    states = w["state"].astype(str)
    uc  = int(states.str.contains("SCREEN_UNLOCKED").sum())
    soc = int(states.str.contains("SCREEN_ON").sum())
    ratio = uc / soc if soc > 0 else np.nan
    # Unlocked duration
    dur, us = 0.0, None
    for _, row in w.iterrows():
        s, t = str(row.get("state", "")), row["event_time"]
        if "SCREEN_UNLOCKED" in s:
            if us is None:
                us = t
        elif "SCREEN_OFF" in s:
            if us is not None:
                dur += (t - us).total_seconds()
                us = None
    if us is not None:
        dur += (t_end - us).total_seconds()
    # Minutes since last unlock
    unlocks = df[df["state"].astype(str).str.contains(
        "SCREEN_UNLOCKED", na=False)]
    before = unlocks[unlocks["event_time"] <= t_end]
    if before.empty:
        min_since, no_ul = 2880.0, 1
    else:
        min_since = (t_end - before["event_time"].max()).total_seconds() / 60
        no_ul = int(uc == 0)
    return dict(unlock_count_48h_pre=uc,
                screen_on_count_48h_pre=soc,
                unlock_to_screen_on_ratio_48h_pre=ratio,
                unlocked_duration_minutes_48h_pre=round(dur / 60, 4),
                minutes_since_last_unlock_48h_pre=round(min_since, 4),
                no_unlock_in_48h=no_ul,
                unlock_state_count_48h_pre=len(w))


def feat_steps(cache, user, t_start, t_end):
    return dict(steps_count_48h_pre=len(win(get(cache, user, 10),
                                            t_start, t_end)))


def feat_activity(cache, user, t_start, t_end):
    n = len(win(get(cache, user, 14), t_start, t_end))
    return dict(activity_recognition_count_48h_pre=n,
                activityrec_count_48h_pre=n)


def feat_appviz(cache, user, t_start, t_end):
    n = len(win(get(cache, user, 5), t_start, t_end))
    return dict(app_visibility_count_48h_pre=n, appviz_count_48h_pre=n)


def feat_appactivity(cache, user, t_start, t_end):
    n = len(win(get(cache, user, 20), t_start, t_end))
    return dict(app_activity_count_48h_pre=n, appactivity_count_48h_pre=n)


def feat_useractions(cache, user, t_start, t_end):
    return dict(user_actions_in_app_count_48h_pre=len(
        win(get(cache, user, 18), t_start, t_end)))


def feat_light(cache, user, t_start, t_end):
    return dict(light_count_48h_pre=len(
        win(get(cache, user, 12), t_start, t_end)))


def feat_compound(cache, user, t_start, t_end, uc):
    total = sum(len(win(get(cache, user, s), t_start, t_end))
                for s in [3, 5, 10, 14, 18, 20])
    share = uc / total if total > 0 else np.nan
    return dict(compound_count_48h_pre=total,
                compound_share_unlocks=round(share, 6)
                if not np.isnan(share) else np.nan)


def feat_permission(cache, user):
    has_data = int(not get(cache, user, 3).empty)
    return dict(all_approved=has_data)


# ── Point-in-time features ────────────────────────────────────────────────

CONF_WEIGHT   = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
ACTIVITY_CODE = {"IN_VEHICLE": 4, "ON_BICYCLE": 3, "RUNNING": 2,
                 "WALKING": 1, "STILL": 0, "UNKNOWN": -1}


def feat_pit_activity(cache, user, delivery_dt,
                      window_min=ACTIVITY_WINDOW_MIN):
    df = get(cache, user, 14)
    empty = dict(pit_activity_mode="UNKNOWN", pit_activity_code=-1,
                 pit_is_stationary=0, pit_is_walking=0,
                 pit_in_vehicle=0, pit_activity_n_events=0)
    if df.empty or "activityType" not in df.columns:
        return empty
    t_start = delivery_dt - timedelta(minutes=window_min)
    w = win(df, t_start, delivery_dt).copy()
    if w.empty:
        return empty
    w["atype"]  = w["activityType"].fillna("UNKNOWN")
    w["weight"] = w.get("confidence",
                        pd.Series(["LOW"] * len(w))).map(
        lambda c: CONF_WEIGHT.get(str(c), 1))
    wg   = w.groupby("atype")["weight"].sum()
    mode = wg.idxmax() if len(wg) > 0 else "UNKNOWN"
    return dict(pit_activity_mode=mode,
                pit_activity_code=ACTIVITY_CODE.get(mode, -1),
                pit_is_stationary=int(mode == "STILL"),
                pit_is_walking=int(mode in ["WALKING", "RUNNING"]),
                pit_in_vehicle=int((w["atype"] == "IN_VEHICLE").any()),
                pit_activity_n_events=len(w))


def feat_pit_screen(cache, user, delivery_dt,
                    window_min=SCREEN_WINDOW_MIN):
    df = get(cache, user, 3)
    empty = dict(pit_screen_state="UNKNOWN", pit_screen_on=0,
                 pit_unlock_count_10min=0)
    if df.empty or "state" not in df.columns:
        return empty
    t_start = delivery_dt - timedelta(minutes=window_min)
    before  = df[df["event_time"] <= delivery_dt]
    last    = str(before.iloc[-1]["state"]) if not before.empty else "UNKNOWN"
    w = win(df, t_start, delivery_dt)
    if w.empty:
        return dict(pit_screen_state=last, pit_screen_on=0,
                    pit_unlock_count_10min=0)
    states = w["state"].astype(str)
    return dict(pit_screen_state=last,
                pit_screen_on=int(
                    states.str.contains(
                        "SCREEN_ON|SCREEN_UNLOCKED", na=False).any()),
                pit_unlock_count_10min=int(
                    states.str.contains("SCREEN_UNLOCKED", na=False).sum()))


def feat_pit_steps(cache, user, delivery_dt,
                   window_min=ACTIVITY_WINDOW_MIN):
    t_start = delivery_dt - timedelta(minutes=window_min)
    return dict(pit_steps_30min=len(
        win(get(cache, user, 10), t_start, delivery_dt)))


def feat_pit_app(cache, user, delivery_dt, window_min=10):
    t_start = delivery_dt - timedelta(minutes=window_min)
    return dict(pit_app_active_10min=int(
        len(win(get(cache, user, 5), t_start, delivery_dt)) > 0))


def feat_pit_recency(cache, user, delivery_dt):
    df = get(cache, user, 3)
    if df.empty or "state" not in df.columns:
        return dict(pit_min_since_unlock=2880.0)
    unlocks = df[df["state"].astype(str).str.contains(
        "SCREEN_UNLOCKED", na=False)]
    before  = unlocks[unlocks["event_time"] <= delivery_dt]
    if before.empty:
        return dict(pit_min_since_unlock=2880.0)
    return dict(pit_min_since_unlock=(
        delivery_dt - before["event_time"].max()
    ).total_seconds() / 60)


# ── Main extraction loop ──────────────────────────────────────────────────

def run(cache: dict, interventions: pd.DataFrame,
        schedule: pd.DataFrame) -> pd.DataFrame:
    """
    Extract all features for every intervention instance.

    Parameters
    ----------
    cache         : dict from pipeline/02_source_cache.py
    interventions : DataFrame with columns [user, intervention_date, slot]
    schedule      : DataFrame with delivery hour info [int_avg, dow, ...]

    Returns
    -------
    features_df : pd.DataFrame with all 48h + PiT features
    """
    KEYS = ["user", "intervention_date", "slot"]
    sched_cols = [c for c in schedule.columns if c not in KEYS]
    interventions = interventions.merge(
        schedule[KEYS + sched_cols], on=KEYS, how="left"
    ).sort_values(KEYS).reset_index(drop=True)

    print(f"[03] Extracting features for "
          f"{len(interventions)} instances...")
    print("     Expected time: 10-20 minutes.")
    t0   = time.time()
    rows = []

    for idx, r in interventions.iterrows():
        user     = r["user"]
        int_date = pd.to_datetime(r["intervention_date"])
        t_end    = int_date + pd.Timedelta(hours=23, minutes=59, seconds=59)
        t_start  = t_end - timedelta(hours=48)

        # Reconstruct delivery datetime
        hour = r.get("int_avg", 14)
        if pd.isna(hour):
            hour = r.get("lower_hour", 14)
        if pd.isna(hour):
            hour = 14
        delivery_dt = int_date.replace(
            hour=int(hour), minute=30, second=0, microsecond=0)

        uf = feat_unlock(cache, user, t_start, t_end)
        row = {
            "user":              user,
            "intervention_date": int_date.date(),
            "slot":              int(r["slot"]),
            "note": "ok" if uf["unlock_count_48h_pre"] > 0
                    else "no_events_in_48h",
        }
        for d in [
            uf,
            feat_steps(cache, user, t_start, t_end),
            feat_activity(cache, user, t_start, t_end),
            feat_appviz(cache, user, t_start, t_end),
            feat_appactivity(cache, user, t_start, t_end),
            feat_useractions(cache, user, t_start, t_end),
            feat_light(cache, user, t_start, t_end),
            feat_compound(cache, user, t_start, t_end,
                          uf["unlock_count_48h_pre"]),
            feat_permission(cache, user),
            feat_pit_activity(cache, user, delivery_dt),
            feat_pit_screen(cache, user, delivery_dt),
            feat_pit_steps(cache, user, delivery_dt),
            feat_pit_app(cache, user, delivery_dt),
            feat_pit_recency(cache, user, delivery_dt),
        ]:
            row.update(d)

        for col in sched_cols:
            row[col] = r.get(col, np.nan)
        rows.append(row)

        if (idx + 1) % 300 == 0:
            elapsed = time.time() - t0
            rate    = (idx + 1) / elapsed
            rem     = (len(interventions) - idx - 1) / rate
            print(f"     {idx+1}/{len(interventions)} "
                  f"({elapsed/60:.1f}m elapsed, "
                  f"~{rem/60:.1f}m remaining)")

    features_df = pd.DataFrame(rows)
    print(f"[03] Extraction done in "
          f"{(time.time()-t0)/60:.1f} min. "
          f"Shape: {features_df.shape}")
    return features_df
