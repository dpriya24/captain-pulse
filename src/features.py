"""
Captain Pulse - Feature Engineering
===================================

Purpose
-------
Convert raw daily activity into ML-ready features.

For each captain, we look at the 30 days BEFORE a chosen scoring day, and
summarize their behavior into ~22 numeric features organized in the 5
causal buckets from the positioning doc:

    1. Earnings deterioration
    2. Active disengagement
    3. Tenure risk
    4. Macro shocks
    5. Platform competition

We also compute the prediction TARGET: did this captain churn in the 30 days
AFTER the scoring day?

How to run
----------
    cd Captain-Pulse
    python src/features.py

Outputs (saved to data/processed/)
----------------------------------
    features_day60.csv    one row per captain x ~24 columns + target
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Default scoring day
SCORING_DAY = 60       # Use days 31-60 as features, days 61-90 as target window
LOOKBACK_DAYS = 30
TARGET_HORIZON = 30
STRIKE_DAYS = [45, 46]
FUEL_HIKE_DAY = 60

CITIES = ["Bangalore", "Hyderabad", "Delhi NCR", "Mumbai",
          "Chennai", "Pune", "Kolkata", "Jaipur"]


# ---------------------------------------------------------------------------
# CORE FEATURE BUILDER
# ---------------------------------------------------------------------------

def build_features(master: pd.DataFrame,
                   activity: pd.DataFrame,
                   scoring_day: int = SCORING_DAY,
                   lookback: int = LOOKBACK_DAYS,
                   target_horizon: int = TARGET_HORIZON) -> pd.DataFrame:
    """Build a captain-level feature table for a given scoring day.

    Args:
        master   : master CSV loaded as DataFrame
        activity : daily activity CSV loaded as DataFrame
        scoring_day : the day we "pretend" today is. Features come from the
                      30 days BEFORE this day; target comes from the 30 days
                      AFTER this day.
        lookback : how many days of history to summarize (default 30)
        target_horizon : how many days forward to predict churn (default 30)

    Returns:
        DataFrame indexed by captain_id with ~24 feature columns + target.
    """
    window_start = scoring_day - lookback + 1   # e.g., 31 if scoring_day=60
    window_end = scoring_day                    # inclusive
    target_start = scoring_day + 1              # e.g., 61
    target_end = scoring_day + target_horizon   # e.g., 90

    # Slice activity to the look-back window
    win = activity[(activity["day_index"] >= window_start) &
                   (activity["day_index"] <= window_end)].copy()

    # Sub-windows for "ratio" features
    last_7 = activity[(activity["day_index"] >= window_end - 6) &
                      (activity["day_index"] <= window_end)].copy()
    prior_30 = activity[(activity["day_index"] >= window_start - lookback) &
                        (activity["day_index"] < window_start)].copy()

    # ----- BUCKET 1: EARNINGS DETERIORATION -----
    earn = win.groupby("captain_id").agg(
        trips_30d_avg=("trips", "mean"),
        trips_30d_sum=("trips", "sum"),
        earnings_30d_avg=("earnings", "mean"),
        earnings_30d_sum=("earnings", "sum"),
        rating_current=("rating", "last"),
        rating_30d_avg=("rating", "mean"),
    ).reset_index()

    prior_earn = prior_30.groupby("captain_id").agg(
        trips_prior_30d_avg=("trips", "mean"),
        earnings_prior_30d_avg=("earnings", "mean"),
    ).reset_index()

    earn = earn.merge(prior_earn, on="captain_id", how="left")
    earn["trips_30v60_ratio"] = (earn["trips_30d_avg"] /
                                  earn["trips_prior_30d_avg"].replace(0, np.nan))
    earn["earnings_30v60_ratio"] = (earn["earnings_30d_avg"] /
                                     earn["earnings_prior_30d_avg"].replace(0, np.nan))
    earn[["trips_30v60_ratio", "earnings_30v60_ratio"]] = earn[
        ["trips_30v60_ratio", "earnings_30v60_ratio"]
    ].fillna(0)

    # Rating slope across the window (simple linear slope per captain)
    def _slope(g, col):
        x = g["day_index"].values
        y = g[col].values
        if len(x) < 2 or np.all(y == y[0]):
            return 0.0
        return float(np.polyfit(x, y, 1)[0])
    rating_slope = (win.groupby("captain_id")
                    .apply(lambda g: _slope(g, "rating"))
                    .reset_index(name="rating_30d_slope"))
    earn = earn.merge(rating_slope, on="captain_id", how="left")

    # ----- BUCKET 2: ACTIVE DISENGAGEMENT -----
    diseng = win.groupby("captain_id").agg(
        app_opens_30d_avg=("app_opens", "mean"),
        acceptance_30d_avg=("acceptance_rate", "mean"),
        cancellation_30d_avg=("cancellation_rate", "mean"),
        complaints_30d_total=("complaints_today", "sum"),
    ).reset_index()

    diseng_7d = last_7.groupby("captain_id").agg(
        app_opens_7d_avg=("app_opens", "mean"),
        acceptance_7d_avg=("acceptance_rate", "mean"),
        cancellation_7d_avg=("cancellation_rate", "mean"),
    ).reset_index()

    diseng = diseng.merge(diseng_7d, on="captain_id", how="left")
    diseng["app_opens_7v30_ratio"] = (diseng["app_opens_7d_avg"] /
                                      diseng["app_opens_30d_avg"].replace(0, np.nan)).fillna(0)
    diseng["acceptance_drop_7v30"] = (diseng["acceptance_30d_avg"] -
                                      diseng["acceptance_7d_avg"]).fillna(0)

    accept_slope = (win.groupby("captain_id")
                    .apply(lambda g: _slope(g, "acceptance_rate"))
                    .reset_index(name="acceptance_slope"))
    diseng = diseng.merge(accept_slope, on="captain_id", how="left")

    # ----- BUCKET 3: TENURE RISK (joined from master) -----
    tenure = master[["captain_id", "tenure_days_at_snapshot_start",
                     "training_completed", "city", "vehicle_type"]].copy()
    tenure["tenure_days_at_scoring"] = (
        tenure["tenure_days_at_snapshot_start"] + scoring_day - 1
    )
    tenure["is_new_captain"] = (tenure["tenure_days_at_scoring"] < 90).astype(int)
    tenure["training_completed"] = tenure["training_completed"].fillna(0).astype(int)
    tenure["is_untrained"] = (1 - tenure["training_completed"]).astype(int)
    tenure["vehicle_is_bike"] = (tenure["vehicle_type"] == "Bike").astype(int)
    # City one-hot
    for c in CITIES:
        tenure[f"city_{c.lower().replace(' ', '_')}"] = (tenure["city"] == c).astype(int)
    tenure = tenure.drop(columns=["tenure_days_at_snapshot_start",
                                  "training_completed", "city", "vehicle_type"])

    # ----- BUCKET 4: MACRO SHOCKS -----
    macro = pd.DataFrame({"captain_id": master["captain_id"]})
    macro["post_fuel_hike"] = int(scoring_day >= FUEL_HIKE_DAY)
    macro["days_since_fuel_hike"] = max(0, scoring_day - FUEL_HIKE_DAY)
    macro["days_since_strike"] = max(0, scoring_day - max(STRIKE_DAYS))

    # ----- BUCKET 5: PLATFORM COMPETITION -----
    plat = master[["captain_id", "also_on_competing_rideshare",
                   "also_on_food_delivery"]].copy()
    plat["on_both_platforms"] = ((plat["also_on_competing_rideshare"] == 1) &
                                 (plat["also_on_food_delivery"] == 1)).astype(int)
    plat["on_neither_platform"] = ((plat["also_on_competing_rideshare"] == 0) &
                                   (plat["also_on_food_delivery"] == 0)).astype(int)

    # ----- COMBINE ALL FEATURES -----
    features = earn.merge(diseng, on="captain_id", how="left")
    features = features.merge(tenure, on="captain_id", how="left")
    features = features.merge(macro, on="captain_id", how="left")
    features = features.merge(plat, on="captain_id", how="left")

    # ----- BUILD TARGET: churned in days [target_start, target_end] -----
    # We need to recompute churn based on the target window:
    target_win = activity[(activity["day_index"] >= target_start) &
                           (activity["day_index"] <= target_end)].copy()
    # Captain churned in target window if they have >= 7 consecutive zero-trip
    # days ending on or before target_end. Simplification: if their trips
    # across target window sum to <= a small threshold AND they had higher
    # activity in the input window, count them as a churner.
    target_summary = target_win.groupby("captain_id").agg(
        target_trips_total=("trips", "sum"),
    ).reset_index()

    # Use the master "churned" column joined with churn_date:
    # If churn_date falls within target window, this captain churned NEXT 30d.
    cd = master[["captain_id", "churn_date"]].copy()
    cd["churn_day_idx"] = (pd.to_datetime(cd["churn_date"]) -
                           pd.Timestamp("2026-02-15")).dt.days + 1

    cd["churned_next_30d"] = (
        (cd["churn_day_idx"] >= target_start) &
        (cd["churn_day_idx"] <= target_end)
    ).astype(int)

    features = features.merge(cd[["captain_id", "churned_next_30d"]],
                              on="captain_id", how="left")
    features["churned_next_30d"] = features["churned_next_30d"].fillna(0).astype(int)

    # ----- EXCLUDE CAPTAINS WHO ALREADY CHURNED BEFORE SCORING DAY -----
    # If churn_day_idx <= scoring_day, they were already gone -> remove from set
    cd_pre = cd[cd["churn_day_idx"] <= scoring_day]["captain_id"].tolist()
    features = features[~features["captain_id"].isin(cd_pre)].copy()

    # Sanity ordering of columns: captain_id first, target last
    target_col = features.pop("churned_next_30d")
    features["churned_next_30d"] = target_col

    return features


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("Loading raw data...")
    master = pd.read_csv(RAW_DIR / "captain_master.csv",
                         parse_dates=["join_date", "churn_date"])
    activity = pd.read_csv(RAW_DIR / "captain_activity_90d.csv",
                           parse_dates=["date"])
    print(f"  master:   {len(master):,} captains")
    print(f"  activity: {len(activity):,} rows")

    print(f"\nBuilding features for scoring day = {SCORING_DAY}...")
    features = build_features(master, activity, scoring_day=SCORING_DAY)

    print(f"  Feature table: {len(features):,} captains x {len(features.columns)} cols")
    print(f"  Target rate (churn in next 30d): {features['churned_next_30d'].mean()*100:.1f}%")

    out_path = PROCESSED_DIR / f"features_day{SCORING_DAY}.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")

    print("\nFeature columns:")
    for c in features.columns:
        print(f"  {c}")


if __name__ == "__main__":
    main()
