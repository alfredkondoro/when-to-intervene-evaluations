# When to Intervene: Predicting User Receptivity to Mobile Notifications from Passive Behavioral Signals

**UbiComp/ISWC 2026 Poster Paper**  
Alfred Malengo Kondoro, Yonggeon Lee, Youngtae Noh  
Hanyang University, Seoul, Republic of Korea

---

## Overview

This repository contains the full analysis pipeline for the paper *When to Intervene: Predicting User Receptivity to Mobile Notifications from Passive Behavioral Signals* (UbiComp/ISWC 2026 Adjunct Proceedings).

We investigate whether passively collected behavioral signals can identify high-receptivity moments within scheduled notification delivery windows, and whether longitudinal behavioral history or delivery-moment contextual signals drive this prediction. The study is instantiated on the **EVA longitudinal passive sensing deployment** of EV drivers in South Korea.

**Key finding:** Random Forest trained on 48-hour behavioral history achieves AUC = 0.721 ± 0.023, substantially above both the majority-class baseline and informed heuristics, with delivery-moment point-in-time signals providing no consistent improvement. Instances in the top predicted receptivity quartile show 78.9% receptivity compared to 30.0% in the bottom quartile — a 48.8 percentage point spread.

---

## Repository Structure

```
when-to-intervene-evaluations/
│
├── main.py                          # Run the full pipeline end-to-end
├── config.py                        # All paths and constants (edit this)
├── requirements.txt
│
├── pipeline/
│   ├── 01_valid_users.py            # Filter to users with ≥35 valid days
│   ├── 02_source_cache.py           # Load raw source files into memory
│   ├── 03_feature_extraction.py     # Extract 48h + point-in-time features
│   ├── 04_panel_assembly.py         # Merge features with receptivity labels
│   └── 05_feature_engineering.py   # Cyclic encoding, rolling acceptance rate
│
├── models/
│   ├── evaluate.py                  # GroupKFold + SMOTE evaluation function
│   ├── ablation.py                  # Ablation A (48h only) + B (48h + PiT)
│   └── baselines.py                 # Informed single-feature baselines
│
├── analysis/
│   ├── shap_analysis.py             # SHAP feature importance + dimension plots
│   ├── quartile_analysis.py         # Retrospective gating analysis
│   └── contextual_patterns.py      # Diurnal, in-vehicle, screen, per-user
│
└── outputs/                         # All figures and CSVs written here
```

---

## Requirements

- Python 3.9+
- See `requirements.txt` for package dependencies

```bash
pip install -r requirements.txt
```

---

## Data

This repository contains the analysis code only. The raw EVA sensing data (GPS traces, screen state logs, activity recognition, app usage) cannot be shared publicly due to participant privacy constraints and IRB requirements.

**What the pipeline expects:**

```
filtered_userdata/
    cmp1_usr{id}/
        source_3/data_source_3.csv    # screen/unlock events
        source_5/data_source_5.csv    # app visibility
        source_10/data_source_10.csv  # steps
        source_12/data_source_12.csv  # light sensor
        source_14/data_source_14.csv  # activity recognition
        source_18/data_source_18.csv  # user actions in app
        source_20/data_source_20.csv  # app activity
```

Each source CSV has the format:
```
source_id, timestamp, value
14, 1737981249342, "{'timestamp': '2025-01-27T21:34:09', 'activityType': 'STILL', 'confidence': 'HIGH'}"
```

You will also need:
- `intervention_long.csv` — one row per intervention with columns `user, intervention_date, slot, effectiveness, failure`
- `panel_features_with_schedule.csv` — delivery schedule with columns `user, intervention_date, slot, int_avg, lower_hour, upper_hour, dow`

---

## How to Replicate

### Step 1 — Configure paths

Edit `config.py`:

```python
ROOT             = "/path/to/filtered_userdata"
INTERVENTION_CSV = "/path/to/intervention_long.csv"
SCHEDULE_CSV     = "/path/to/panel_features_with_schedule.csv"
OUT_DIR          = "outputs"
```

Update the `ALLOWED_USERS` list in `main.py` to match your deployment cohort.

### Step 2 — Run the pipeline

```bash
python main.py
```

Expected runtime: **20–40 minutes** (dominated by source cache build and feature extraction for ~117 users).

### Step 3 — Outputs

All figures and CSVs are written to the `outputs/` directory:

| File | Description |
|------|-------------|
| `panel_features_full.csv` | Assembled analysis panel |
| `ablation_results.csv` | Model comparison table |
| `shap_feature_importance.csv` | Per-feature SHAP values |
| `shap_by_dimension.csv` | Per-dimension SHAP sums |
| `quartile_analysis.csv` | Receptivity by predicted quartile |
| `diurnal_receptivity.csv` | Receptivity by hour of day |
| `per_user_stats.csv` | Per-user receptivity statistics |
| `fig_shap_importance.png` | SHAP figure (paper Figure 2) |
| `fig_contextual_patterns.png` | Diurnal, in-vehicle, per-user plots |
| `fig_valid_day_threshold.png` | Valid day threshold curve |

---

## Feature Sets

### 48-hour Aggregate Features (21 features)

| Dimension | Features | Proxy |
|-----------|----------|-------|
| Engagement | Unlock count, screen-on count, unlock/screen ratio, unlocked duration, app visibility count, app activity count | Cognitive availability |
| Activity | Step count, activity recognition event count | Physical availability |
| Recency | Minutes since last unlock, no-unlock flag, time-of-day (cyclic), day of week, window width | Engagement momentum |
| Exposure | In-app action count, compound sensor count, compound unlock share, rolling acceptance rate, slot number | Notification fatigue |

### Point-in-Time Features (10 features)

Extracted at the delivery moment using a 30-minute activity window and 10-minute screen window (following Mehrotra et al., UbiComp 2016):

| Feature | Window | Description |
|---------|--------|-------------|
| `pit_activity_mode` | 30 min | Confidence-weighted activity mode (STILL/WALKING/IN_VEHICLE/...) |
| `pit_is_stationary` | 30 min | Binary: user was stationary |
| `pit_is_walking` | 30 min | Binary: user was walking or running |
| `pit_in_vehicle` | 30 min | Binary: any in-vehicle activity detected |
| `pit_activity_n_events` | 30 min | Number of activity recognition events |
| `pit_screen_on` | 10 min | Binary: screen was on at delivery |
| `pit_unlock_count_10min` | 10 min | Unlock events in 10-minute window |
| `pit_app_active_10min` | 10 min | Binary: any app was active |
| `pit_steps_30min` | 30 min | Step events in 30-minute window |
| `pit_min_since_unlock` | exact | Minutes since last screen unlock at delivery |

---

## Evaluation Design

- **Participant-level GroupKFold (k=5):** No user appears in both training and test folds, preventing data leakage in repeated-measures sensing data.
- **SMOTE:** Applied on training folds only to address class imbalance.
- **Ablation:** Each model is evaluated twice — 48h-only (21 features) and full (31 features) — to isolate the contribution of point-in-time signals.
- **Metrics:** AUC-ROC, macro F1, MCC (mean ± SD across folds).

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{kondoro2026intervene,
  author    = {Kondoro, Alfred Malengo and Lee, Yonggeon and Noh, Youngtae},
  title     = {When to Intervene: Predicting User Receptivity to Mobile
               Notifications from Passive Behavioral Signals},
  booktitle = {Adjunct Proceedings of the 2026 ACM International Joint
               Conference on Pervasive and Ubiquitous Computing},
  series    = {UbiComp/ISWC '26 Adjunct},
  year      = {2026},
  publisher = {ACM}
}
```

---

## Contact

Alfred Malengo Kondoro  
Department of Data Science, Hanyang University, Seoul  
alfr3do@hanyang.ac.kr

---

## License

MIT License. See `LICENSE` for details.
