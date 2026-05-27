"""
Captain Pulse - Synthetic Data Generator (v2 - with moonlighting + quality signals)
====================================================================================

Purpose
-------
Generate a realistic 90-day behavioral snapshot for 10,000 Rapido captains.
This is the SINGLE SOURCE OF TRUTH for the entire project - EDA, modeling,
the Streamlit app - everything downstream reads the two CSVs this script
produces.

Outputs (saved to ../data/raw/)
-------------------------------
1. captain_master.csv         ~10,000 rows. Static attributes per captain.
2. captain_activity_90d.csv   ~900,000 rows. Daily behavior, Day 1 to Day 90.

What v2 adds beyond v1
----------------------
Master table:
  also_on_competing_rideshare  0/1  - signed up on Uber / Ola / Namma Yatri
  also_on_food_delivery        0/1  - signed up on Swiggy / Zomato / BlinkIt
Activity table:
  rating              float  daily current rating, 1.0-5.0 scale
  acceptance_rate     float  % of dispatched ride requests accepted (0-1)
  complaints_today    int    customer complaints filed against captain today

Design decisions (justified in docs/03_methodology.md)
-------------------------------------------------------
- Fixed random seed (42). Anyone who clones the repo gets identical data.
- 4 latent personas drive behavior:
    power_earner (15%), casual (50%), declining (20%), new_and_ramping (15%)
- 2 embedded macro shocks:
    Day 45-46: 2-day all-India driver strike (trips -> near zero for everyone)
    Day 60+:  fuel price hike (earnings compress ~10%)
- Moonlighting on a competing rideshare app boosts quit probability within
  every persona (switch risk). Moonlighting on food delivery boosts it less
  (time-split risk).
- Churn label: a captain is `churned = 1` if they have >= 7 consecutive
  zero-trip days ending on or before Day 90.

How to run
----------
    cd Captain-Pulse
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
N_CAPTAINS = 10_000
N_DAYS = 90
SIMULATION_START = pd.Timestamp("2026-02-15")

CITIES = {
    "Bangalore":  0.22,
    "Hyderabad":  0.18,
    "Delhi NCR":  0.16,
    "Mumbai":     0.12,
    "Chennai":    0.10,
    "Pune":       0.08,
    "Kolkata":    0.07,
    "Jaipur":     0.07,
}

VEHICLE_TYPES = {"Bike": 0.78, "Auto": 0.22}

PERSONAS = {
    "power_earner":   0.15,
    "casual":         0.50,
    "declining":      0.20,
    "new_and_ramping": 0.15,
}

# Probability of being signed up on another platform, by persona
PROB_ON_COMPETING_RIDESHARE = {
    "power_earner":   0.03,
    "casual":         0.12,
    "declining":      0.30,
    "new_and_ramping": 0.15,
}
PROB_ON_FOOD_DELIVERY = {
    "power_earner":   0.05,
    "casual":         0.20,
    "declining":      0.40,
    "new_and_ramping": 0.25,
}

# Persona-baseline values for the new daily quality signals
RATING_BASELINE = {
    "power_earner":   4.75,
    "casual":         4.50,
    "declining":      4.35,
    "new_and_ramping": 4.30,
}
ACCEPTANCE_BASELINE = {
    "power_earner":   0.92,
    "casual":         0.78,
    "declining":      0.65,
    "new_and_ramping": 0.70,
}
COMPLAINT_DAILY_RATE = {     # poisson lambda for daily complaints
    "power_earner":   0.005,
    "casual":         0.015,
    "declining":      0.035,
    "new_and_ramping": 0.025,
}

STRIKE_DAYS = [45, 46]
FUEL_HIKE_DAY = 60
FUEL_HIKE_EARNINGS_HIT = 0.10
CHURN_INACTIVITY_THRESHOLD_DAYS = 7

# Base quit probability per persona
QUIT_PROBABILITY_BASE = {
    "power_earner":   0.02,
    "casual":         0.08,
    "declining":      0.40,
    "new_and_ramping": 0.35,
}

# Additive boosts if the captain moonlights
QUIT_BOOST_RIDESHARE = 0.15   # adds to base prob if on Uber/Ola
QUIT_BOOST_FOOD = 0.05        # adds to base prob if on Swiggy/Zomato

QUIT_DAY_RANGE = {
    "power_earner":   (40, 83),
    "casual":         (30, 83),
    "declining":      (50, 83),
    "new_and_ramping": (15, 60),
}

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. CAPTAIN MASTER TABLE
# ---------------------------------------------------------------------------

def generate_master_table(rng):
    n = N_CAPTAINS
    captain_ids = [f"CAP{str(i).zfill(6)}" for i in range(1, n + 1)]
    cities = rng.choice(list(CITIES.keys()), size=n, p=list(CITIES.values()))
    vehicles = rng.choice(list(VEHICLE_TYPES.keys()), size=n, p=list(VEHICLE_TYPES.values()))
    personas = rng.choice(list(PERSONAS.keys()), size=n, p=list(PERSONAS.values()))
    ages = np.clip(rng.normal(loc=31, scale=7, size=n).round(), 19, 58).astype(int)
    tenure_days = np.where(
        personas == "new_and_ramping",
        rng.integers(low=5, high=60, size=n),
        rng.integers(low=60, high=1825, size=n),
    )
    training_completed = rng.choice([0, 1], size=n, p=[0.18, 0.82])
    referral_source = rng.choice(
        ["Friend", "Social Media", "Field Agent", "Walk-in"],
        size=n, p=[0.45, 0.25, 0.20, 0.10],
    )
    join_dates = SIMULATION_START - pd.to_timedelta(tenure_days, unit="D")

    # Moonlighting flags, persona-dependent
    rideshare_flags = np.zeros(n, dtype=int)
    food_flags = np.zeros(n, dtype=int)
    for i, persona in enumerate(personas):
        if rng.random() < PROB_ON_COMPETING_RIDESHARE[persona]:
            rideshare_flags[i] = 1
        if rng.random() < PROB_ON_FOOD_DELIVERY[persona]:
            food_flags[i] = 1

    return pd.DataFrame({
        "captain_id": captain_ids,
        "city": cities,
        "vehicle_type": vehicles,
        "age": ages,
        "join_date": join_dates,
        "tenure_days_at_snapshot_start": tenure_days,
        "training_completed": training_completed,
        "referral_source": referral_source,
        "also_on_competing_rideshare": rideshare_flags,
        "also_on_food_delivery": food_flags,
        "_persona": personas,
    })


# ---------------------------------------------------------------------------
# 3. DAILY ACTIVITY SIMULATION
# ---------------------------------------------------------------------------

def _persona_daily_profile(persona, day_idx, rng):
    if persona == "power_earner":
        if rng.random() < 0.04:
            return None
        trips = max(0, int(rng.normal(22, 4)))
        earn_per_trip = rng.normal(65, 10)
        app_opens = int(rng.normal(40, 8))
        cancel = max(0.0, rng.normal(0.04, 0.02))
        return trips, earn_per_trip, app_opens, cancel

    if persona == "casual":
        if rng.random() < 0.15:
            return None
        trips = max(0, int(rng.normal(11, 4)))
        earn_per_trip = rng.normal(58, 12)
        app_opens = int(rng.normal(22, 7))
        cancel = max(0.0, rng.normal(0.08, 0.04))
        return trips, earn_per_trip, app_opens, cancel

    if persona == "declining":
        decline = day_idx / N_DAYS
        if rng.random() < 0.12 + 0.35 * decline:
            return None
        trips = max(0, int(rng.normal(10 - 5 * decline, 3)))
        earn_per_trip = rng.normal(55 - 6 * decline, 11)
        app_opens = int(rng.normal(20 - 10 * decline, 6))
        cancel = max(0.0, rng.normal(0.09 + 0.18 * decline, 0.05))
        return trips, earn_per_trip, app_opens, cancel

    if persona == "new_and_ramping":
        if rng.random() < 0.18:
            return None
        ramp = min(1.0, day_idx / 30)
        trips = max(0, int(rng.normal(4 + 8 * ramp, 3)))
        earn_per_trip = rng.normal(50, 12)
        app_opens = int(rng.normal(15 + 10 * ramp, 6))
        cancel = max(0.0, rng.normal(0.10, 0.05))
        return trips, earn_per_trip, app_opens, cancel

    raise ValueError(f"Unknown persona: {persona}")


def _persona_daily_quality(persona, day_idx, rng, current_rating):
    """Return (rating, acceptance_rate, complaints_today) for a normal day."""
    # Rating evolves as a slow random walk around the persona's drift target
    if persona == "declining":
        decline = day_idx / N_DAYS
        target = RATING_BASELINE[persona] - 0.35 * decline   # drifts down
    elif persona == "new_and_ramping":
        ramp = min(1.0, day_idx / 30)
        target = RATING_BASELINE[persona] + 0.20 * ramp      # stabilizes upward
    else:
        target = RATING_BASELINE[persona]

    # Pull rating gently toward target with small noise
    new_rating = current_rating + 0.05 * (target - current_rating) + rng.normal(0, 0.03)
    new_rating = float(np.clip(new_rating, 1.0, 5.0))

    # Acceptance rate
    if persona == "declining":
        decline = day_idx / N_DAYS
        accept = ACCEPTANCE_BASELINE[persona] - 0.30 * decline + rng.normal(0, 0.05)
    elif persona == "new_and_ramping":
        accept = ACCEPTANCE_BASELINE[persona] + rng.normal(0, 0.08)
    else:
        accept = ACCEPTANCE_BASELINE[persona] + rng.normal(0, 0.04)
    accept = float(np.clip(accept, 0.0, 1.0))

    # Daily complaints from a small poisson
    complaints = int(rng.poisson(COMPLAINT_DAILY_RATE[persona]))

    return new_rating, accept, complaints


def _assign_quit_days(master, rng):
    """Per-captain quit decision, with moonlighting boost."""
    quit_map = {}
    for _, row in master.iterrows():
        persona = row["_persona"]
        p = QUIT_PROBABILITY_BASE[persona]
        if row["also_on_competing_rideshare"]:
            p += QUIT_BOOST_RIDESHARE
        if row["also_on_food_delivery"]:
            p += QUIT_BOOST_FOOD
        p = min(p, 0.95)

        if rng.random() < p:
            lo, hi = QUIT_DAY_RANGE[persona]
            quit_map[row["captain_id"]] = int(rng.integers(low=lo, high=hi + 1))
        else:
            quit_map[row["captain_id"]] = None
    return quit_map


def generate_activity_table(master, rng, quit_map):
    rows = []
    persona_lookup = dict(zip(master["captain_id"], master["_persona"]))

    for cap_id in master["captain_id"].values:
        persona = persona_lookup[cap_id]
        quit_day = quit_map[cap_id]

        # Each captain's rating evolves over time. Start at persona baseline + noise.
        current_rating = float(RATING_BASELINE[persona] + rng.normal(0, 0.08))
        current_rating = float(np.clip(current_rating, 1.0, 5.0))

        for day_idx in range(1, N_DAYS + 1):
            date = SIMULATION_START + pd.Timedelta(days=day_idx - 1)

            # --- TERMINAL QUIT: once quit, zero activity and frozen rating ---
            if quit_day is not None and day_idx >= quit_day:
                rows.append((cap_id, date, day_idx, 0, 0.0, 0, 0.0, 1,
                             round(current_rating, 2), 0.0, 0))
                continue

            # --- STRIKE SHOCK: near-total trip collapse for 2 days ---
            if day_idx in STRIKE_DAYS:
                if rng.random() < 0.92:
                    rows.append((cap_id, date, day_idx, 0, 0.0, 1, 0.0, 1,
                                 round(current_rating, 2), 0.0, 0))
                    continue
                trips = max(0, int(rng.normal(2, 1)))
                earn_per_trip = rng.normal(55, 10)
                app_opens = int(rng.normal(3, 2))
                cancel = max(0.0, rng.normal(0.30, 0.10))
                earnings = trips * earn_per_trip
                rows.append((cap_id, date, day_idx, trips, round(earnings, 2),
                             app_opens, round(cancel, 4), 0,
                             round(current_rating, 2), round(rng.uniform(0.1, 0.4), 3), 0))
                continue

            # --- PRE-QUIT WIND-DOWN ---
            wind_down_multiplier = 1.0
            in_wind_down = False
            if quit_day is not None and (quit_day - day_idx) <= 10:
                days_to_quit = quit_day - day_idx
                wind_down_multiplier = 0.2 + 0.08 * days_to_quit
                in_wind_down = True

            # --- NORMAL DAY: persona-driven base behavior ---
            profile = _persona_daily_profile(persona, day_idx, rng)
            rating, accept, complaints = _persona_daily_quality(
                persona, day_idx, rng, current_rating
            )
            current_rating = rating

            if profile is None:
                # Offline day; quality fields persist where meaningful
                rows.append((cap_id, date, day_idx, 0, 0.0, 0, 0.0, 1,
                             round(current_rating, 2), 0.0, complaints))
                continue

            trips, earn_per_trip, app_opens, cancel = profile
            trips = max(0, int(trips * wind_down_multiplier))
            app_opens = max(0, int(app_opens * wind_down_multiplier))

            if in_wind_down:
                cancel = min(0.6, cancel + (1.0 - wind_down_multiplier) * 0.25)
                # Acceptance crashes during wind-down (the strongest leading signal)
                accept = float(np.clip(accept * wind_down_multiplier, 0.0, 1.0))
                # Rating drifts down faster
                current_rating = float(np.clip(
                    current_rating - 0.04 * (1.0 - wind_down_multiplier),
                    1.0, 5.0
                ))
                # Complaints get a small bump
                complaints += int(rng.poisson(0.3))

            earnings = trips * earn_per_trip
            if day_idx >= FUEL_HIKE_DAY:
                earnings *= (1 - FUEL_HIKE_EARNINGS_HIT)

            rows.append((cap_id, date, day_idx, trips, round(earnings, 2),
                         max(0, app_opens), round(cancel, 4), 0,
                         round(current_rating, 2), round(accept, 3), complaints))

    return pd.DataFrame(rows, columns=[
        "captain_id", "date", "day_index", "trips", "earnings",
        "app_opens", "cancellation_rate", "is_offline_day",
        "rating", "acceptance_rate", "complaints_today",
    ])


# ---------------------------------------------------------------------------
# 4. LABEL CHURN
# ---------------------------------------------------------------------------

def label_churn(master, activity):
    churn_flags = []
    churn_dates = []

    for cap_id, group in activity.groupby("captain_id", sort=False):
        trips = group["trips"].values
        dates = group["date"].values
        zero_mask = trips == 0
        churned = 0
        churn_date = pd.NaT

        streak_len = 0
        streak_start_idx = None
        for i in range(len(zero_mask) - 1, -1, -1):
            if zero_mask[i]:
                streak_len += 1
                streak_start_idx = i
            else:
                break

        if streak_len >= CHURN_INACTIVITY_THRESHOLD_DAYS:
            churned = 1
            churn_date = dates[streak_start_idx]

        churn_flags.append(churned)
        churn_dates.append(churn_date)

    labeled = master.copy()
    labeled["churned"] = churn_flags
    labeled["churn_date"] = churn_dates
    return labeled


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    print("[1/5] Generating captain master table...")
    master = generate_master_table(rng)
    print(f"      {len(master):,} captains.")
    print(f"      On competing rideshare: {master['also_on_competing_rideshare'].sum():,}"
          f" ({master['also_on_competing_rideshare'].mean()*100:.1f}%)")
    print(f"      On food delivery:       {master['also_on_food_delivery'].sum():,}"
          f" ({master['also_on_food_delivery'].mean()*100:.1f}%)")

    print("[2/5] Assigning terminal quit days (with moonlighting boost)...")
    quit_map = _assign_quit_days(master, rng)
    n_quitters = sum(1 for v in quit_map.values() if v is not None)
    print(f"      {n_quitters:,} captains will terminally quit during the snapshot.")

    print("[3/5] Simulating 90 days of daily activity...")
    activity = generate_activity_table(master, rng, quit_map)
    print(f"      {len(activity):,} activity rows.")

    print("[4/5] Labelling churn (7 consecutive zero-trip days)...")
    master = label_churn(master, activity)
    overall_churn = master["churned"].mean() * 100
    print(f"      Overall churn rate: {overall_churn:.1f}%")
    print("      Churn rate by persona:")
    print(master.groupby("_persona")["churned"].mean().mul(100).round(1).to_string())
    print("      Churn rate by moonlighting status:")
    print(master.groupby(["also_on_competing_rideshare", "also_on_food_delivery"])
          ["churned"].mean().mul(100).round(1).to_string())

    print("[5/5] Saving CSVs to data/raw/...")
    master_path = RAW_DATA_DIR / "captain_master.csv"
    activity_path = RAW_DATA_DIR / "captain_activity_90d.csv"
    master.to_csv(master_path, index=False)
    activity.to_csv(activity_path, index=False)
    print(f"      Wrote {master_path.name} and {activity_path.name}")
    print("\nDone.")


if __name__ == "__main__":
    main()
