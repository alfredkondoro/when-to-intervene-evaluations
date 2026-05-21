"""
config.py
=========
Central configuration for the When-to-Intervene evaluation pipeline.
Update the paths in this file before running main.py.
"""

import os

# ── Data paths (UPDATE THESE) ─────────────────────────────────────────────
ROOT             = "/Users/imclab/Desktop/imc-projects/EVA_data/imwut/filtered_userdata"
INTERVENTION_CSV = "/Users/imclab/Desktop/imc-projects/EVA_data/imwut/intervention_long.csv"
SCHEDULE_CSV     = "/Users/imclab/Desktop/imc-projects/EVA_data/imwut/panel_features_with_schedule.csv"  

# ── Output directory ──────────────────────────────────────────────────────
OUT_DIR = "outputs"

# ── Valid user threshold ──────────────────────────────────────────────────
VALID_DAY_THRESHOLD = 35   # minimum valid days to include a user

# ── Source IDs to load ────────────────────────────────────────────────────
# 3=screen/unlock  5=app visibility  10=steps
# 12=light  14=activity recognition  18=user actions  20=app activity
SOURCES = [3, 5, 10, 12, 14, 18, 20]

# ── Point-in-time windows ─────────────────────────────────────────────────
ACTIVITY_WINDOW_MIN = 30   # minutes before delivery for activity mode
SCREEN_WINDOW_MIN   = 10   # minutes before delivery for screen state

# ── Model training ────────────────────────────────────────────────────────
N_SPLITS = 5
SEED     = 42

# ── Feature sets ─────────────────────────────────────────────────────────
FEATURES_48H = [
    "unlock_count_48h_pre", "screen_on_count_48h_pre",
    "unlock_to_screen_on_ratio_48h_pre", "unlocked_duration_minutes_48h_pre",
    "appviz_count_48h_pre", "appactivity_count_48h_pre",
    "steps_count_48h_pre", "activityrec_count_48h_pre",
    "minutes_since_last_unlock_48h_pre", "no_unlock_in_48h",
    "tod_sin", "tod_cos", "hour_of_day", "dow_num", "window_width",
    "user_actions_in_app_count_48h_pre", "compound_count_48h_pre",
    "compound_share_unlocks", "hist_accept_rate", "all_approved", "slot",
]

FEATURES_PIT = [
    "pit_activity_code", "pit_is_stationary", "pit_is_walking",
    "pit_in_vehicle", "pit_activity_n_events",
    "pit_screen_on", "pit_unlock_count_10min", "pit_app_active_10min",
    "pit_steps_30min", "pit_min_since_unlock",
]

DIMENSION_MAP = {
    "unlock_count_48h_pre":               "Engagement",
    "screen_on_count_48h_pre":            "Engagement",
    "unlock_to_screen_on_ratio_48h_pre":  "Engagement",
    "unlocked_duration_minutes_48h_pre":  "Engagement",
    "appviz_count_48h_pre":               "Engagement",
    "appactivity_count_48h_pre":          "Engagement",
    "steps_count_48h_pre":                "Activity",
    "activityrec_count_48h_pre":          "Activity",
    "minutes_since_last_unlock_48h_pre":  "Recency",
    "no_unlock_in_48h":                   "Recency",
    "tod_sin":                            "Recency",
    "tod_cos":                            "Recency",
    "hour_of_day":                        "Recency",
    "dow_num":                            "Recency",
    "window_width":                       "Recency",
    "user_actions_in_app_count_48h_pre":  "Exposure",
    "compound_count_48h_pre":             "Exposure",
    "compound_share_unlocks":             "Exposure",
    "hist_accept_rate":                   "Exposure",
    "all_approved":                       "Exposure",
    "slot":                               "Exposure",
    "pit_activity_code":                  "PiT-Activity",
    "pit_is_stationary":                  "PiT-Activity",
    "pit_is_walking":                     "PiT-Activity",
    "pit_in_vehicle":                     "PiT-Activity",
    "pit_activity_n_events":              "PiT-Activity",
    "pit_steps_30min":                    "PiT-Activity",
    "pit_screen_on":                      "PiT-Engagement",
    "pit_unlock_count_10min":             "PiT-Engagement",
    "pit_app_active_10min":               "PiT-Engagement",
    "pit_min_since_unlock":               "PiT-Recency",
}

DIM_COLORS = {
    "Engagement":     "#2c7bb6",
    "Activity":       "#d7191c",
    "Recency":        "#f6a65a",
    "Exposure":       "#a8d5a2",
    "PiT-Activity":   "#810f7c",
    "PiT-Engagement": "#006d2c",
    "PiT-Recency":    "#fd8d3c",
}
