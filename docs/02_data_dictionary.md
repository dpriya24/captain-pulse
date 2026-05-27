Top-decile capture rate# Data Dictionary — Captain Pulse

This document describes every column in the two source CSV files produced by `src/generate_data.py`. The data is synthetic but built to match documented behavioral patterns of Rapido captains and the Indian gig-economy supply side.

**Generator config:** 10,000 captains × 90 days, fixed seed 42, snapshot start 2026-02-15.

---

## Table 1: `data/raw/captain_master.csv`

One row per captain. ~10,000 rows × 13 columns. Static attributes that don't change across the 90 days (with the exception of `churned` and `churn_date`, which are computed labels).

| # | Column | Type | Range / Values | Business Meaning | Causal Feature Bucket |
|---|---|---|---|---|---|
| 1 | `captain_id` | string | `CAP000001` to `CAP010000` | Unique identifier for each captain. Primary key. Join with the activity table on this column. | Key (not a feature) |
| 2 | `city` | string | Bangalore, Hyderabad, Delhi NCR, Mumbai, Chennai, Pune, Kolkata, Jaipur | The city the captain primarily works in. Distribution loosely mirrors Rapido's actual market mix. | Tenure / cohort risk |
| 3 | `vehicle_type` | string | Bike (78%), Auto (22%) | The vehicle the captain drives. Rapido is bike-heavy. | Tenure / cohort risk |
| 4 | `age` | int | 19 – 58, mean ~31 | Captain's age in years. Clipped right-skewed normal. | Tenure / cohort risk |
| 5 | `join_date` | date | 2021-02-22 to 2026-02-10 | When the captain first registered. Tenure is `SIMULATION_START - join_date`. | Tenure risk |
| 6 | `tenure_days_at_snapshot_start` | int | 5 – 1825 (≈ 5 days to 5 years) | Days on the platform at Day 1 of the snapshot. New-and-ramping captains have tenure < 60 days. | Tenure risk |
| 7 | `training_completed` | 0/1 | ~82% complete | Did the captain finish the onboarding training module? Untrained captains have higher early churn. | Tenure risk |
| 8 | `referral_source` | string | Friend (45%), Social Media (25%), Field Agent (20%), Walk-in (10%) | How the captain found Rapido. Used for cohort analysis. | Tenure / cohort risk |
| 9 | `also_on_competing_rideshare` | 0/1 | ~15% are 1 | Whether the captain is also signed up on a competing rideshare app (Uber, Ola, Namma Yatri, inDrive). **Switch risk** — these captains can leave fully. | Platform competition |
| 10 | `also_on_food_delivery` | 0/1 | ~23% are 1 | Whether the captain is also on a food-delivery app (Swiggy, Zomato, BlinkIt, Dunzo). **Time-split risk** — these captains divide hours, but rarely leave entirely. | Platform competition |
| 11 | `_persona` | string | power_earner (15%), casual (50%), declining (20%), new_and_ramping (15%) | **HIDDEN GROUND TRUTH.** The latent behavioral type. The leading underscore signals to humans (and to feature engineering code) that this column is for evaluation only — the model is not allowed to use it as a feature. | Label (not a feature) |
| 12 | `churned` | 0/1 | ~21% are 1 | **THE PREDICTION TARGET.** A captain is `1` if they have ≥ 7 consecutive zero-trip days ending on or before Day 90. Otherwise `0`. | Target |
| 13 | `churn_date` | date or empty | First day of the final zero-streak | Only populated if `churned = 1`. The first day of the captain's terminal inactivity streak. | Target metadata |

---

## Table 2: `data/raw/captain_activity_90d.csv`

One row per captain per day. ~900,000 rows × 11 columns. The behavioral log that feeds all model features.

| # | Column | Type | Range / Values | Business Meaning | Causal Feature Bucket |
|---|---|---|---|---|---|
| 1 | `captain_id` | string | Foreign key to master | Which captain this row is about. | Key |
| 2 | `date` | date | 2026-02-15 to 2026-05-15 | Calendar date. `SIMULATION_START + (day_index - 1)`. | Key |
| 3 | `day_index` | int | 1 – 90 | Day number within the snapshot, 1-indexed. Strike days are 45 and 46. Fuel hike starts on day 60. | Macro shock exposure |
| 4 | `trips` | int | 0 – ~35 | Number of rides the captain completed on this day. `0` means offline or quit. Power earners average ~22/day, casual ~11/day. | Earnings deterioration |
| 5 | `earnings` | float | 0.0 – ~₹2,200 | Earnings in INR for the day = trips × per-trip earnings × (1 - fuel hit if day ≥ 60). Power earners average ~₹1,400/day on active days. | Earnings deterioration |
| 6 | `app_opens` | int | 0 – ~60 | Number of times the captain opened the Rapido app on this day. Drops sharply during pre-quit wind-down — a key disengagement signal. | Active disengagement |
| 7 | `cancellation_rate` | float | 0.0 – 0.6 | Proportion of accepted rides that the captain cancelled. Rises during wind-down ("digital strike" behavior). Strike days show ~30%. | Active disengagement |
| 8 | `is_offline_day` | 0/1 | ~30% are 1 | Convenience flag — `1` if the captain did 0 trips that day. Could be a normal off day or a quit day. | Active disengagement |
| 9 | `rating` | float | 1.0 – 5.0, typical 4.3 – 4.8 | Captain's current customer rating (rolling, persona-baseline + noise). Drifts down for declining captains. Persists across offline days. | Earnings deterioration |
| 10 | `acceptance_rate` | float | 0.0 – 1.0 | Proportion of dispatched ride requests the captain accepted. **The strongest leading indicator** — falls 3-4 weeks before a churn event. Power earners ~0.92, declining ~0.65 baseline, dropping to ~0.30 in wind-down. | Active disengagement |
| 11 | `complaints_today` | int | 0 – ~3, mostly 0 | Number of customer complaints filed against the captain on this day. Modeled as a small Poisson; rises in pre-quit wind-down (frustrated captain → rude → complaints). | Active disengagement |

---

## How columns map to the 5 causal feature buckets

These are the buckets used to organize features in `src/features.py`. Each engineered feature will roll up to one of these.

| Bucket | Raw columns feeding it | Engineered features (Pillar 4 will build these) |
|---|---|---|
| **Earnings deterioration** | trips, earnings, rating, day_index (fuel hike period) | 30-day trips trend, 30/60 trip ratio, 30-day earnings trend, rating slope, day_60_earnings_drop |
| **Active disengagement** | app_opens, cancellation_rate, acceptance_rate, complaints_today | 7-day vs 30-day app-open ratio, 7-day acceptance avg, acceptance slope, cancellation 7d trend, complaints last 30 days |
| **Tenure risk** | tenure_days_at_snapshot_start, training_completed, age, city, vehicle_type | tenure bucket (0-30, 30-90, 90-365, 365+), is_untrained, age band, city tier |
| **Macro shocks** | day_index, strike days (45-46), fuel hike day (60+) | strike_recovery_lag (days since strike to first active day), post_fuel_hike_earnings_drop |
| **Platform competition** | also_on_competing_rideshare, also_on_food_delivery | one-hot (alone, rideshare only, food only, both) |

---

## Joining the two tables

The standard join pattern is:

```python
import pandas as pd

master = pd.read_csv("data/raw/captain_master.csv")
activity = pd.read_csv("data/raw/captain_activity_90d.csv", parse_dates=["date"])

# All activity rows enriched with master attributes:
full = activity.merge(master, on="captain_id", how="left")
```

For feature engineering on a specific scoring date `D`, you filter activity to `[D-30, D-1]`, aggregate per captain, then join back to master and predict.

---

## Things to know before using this data

1. **`_persona` and `churn_date` are LABELS, not FEATURES.** Never use them as input columns when training the model. They exist for evaluation, stratified analysis, and visualization only.
2. **`churned` is computed from the FULL 90-day window.** When building features for a captain on Day D, only use activity in `[1, D]` — never peek at days after D.
3. **The strike on Days 45-46 looks like fake churn.** Trips collapse for everyone for 2 days. Make sure your model handles this without false-flagging the whole platform. The simplest fix: exclude Days 45-46 from rolling acceptance/trips calculations or use a longer window.
4. **The fuel hike on Day 60 is a step change.** Earnings drop ~10% for everyone permanently after Day 60. This is intentional and your model should learn to use it as a feature, not be confused by it.
5. **Captains who quit have all-zero rows from their quit day onward.** Their rating freezes at the last known value; everything else is zero.

---

*This data dictionary should be updated whenever `src/generate_data.py` changes. Keep them in sync.*
