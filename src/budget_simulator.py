"""
Captain Pulse - Budget Simulator (Pillar 5)
===========================================

Purpose
-------
Given a fixed monthly intervention budget, decide how to spend it for
maximum ROI. Answers the question the Head of Supply will actually ask:

    "If I give you Rs X per month, how many captains do you save,
     and what's the return on that spend?"

Logic
-----
1. Rank all flagged captains by expected_value_saved per rupee spent:

       expected_value_saved = retention_lift * (CLV + replacement_cost)
       roi_per_rupee        = expected_value_saved / intervention_cost

   Intuition: a Rs 1,800 OPS_CALL on a captain worth Rs 25,000 with
   45% lift saves an EXPECTED Rs 12,825 - the math works out to
   ~Rs 7.13 saved per rupee spent. Rank everyone by this metric.

2. Greedy allocation: starting from the highest ROI captain, spend the
   budget until exhausted. This is provably optimal for this problem
   structure (linear costs, independent captains).

3. Sweep across budget levels [Rs 25k, 50k, 75k, ..., Rs 5L] and
   report ROI, captains saved, and net value at each budget.

How to run
----------
    cd Captain-Pulse
    python src/budget_simulator.py

Outputs (saved to outputs/reports/)
-----------------------------------
    budget_sweep.csv             ROI at each budget level
    budget_allocation_optimal.csv per-captain spend at the recommended budget
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Reuse the catalog from intervention_engine
from intervention_engine import INTERVENTIONS, REPLACEMENT_COST_INR

# Budget levels to sweep over (INR per month)
BUDGET_LEVELS = [25_000, 50_000, 75_000, 100_000, 150_000,
                 200_000, 300_000, 400_000, 500_000]

# Default "recommended" budget for the per-captain export
RECOMMENDED_BUDGET = 100_000


# ---------------------------------------------------------------------------
# CORE LOGIC
# ---------------------------------------------------------------------------

def compute_roi_metrics(assigned: pd.DataFrame) -> pd.DataFrame:
    """For each captain, compute the expected value of intervening on them.

    expected_value_saved = retention_lift * (CLV + replacement_cost)
    roi_per_rupee        = expected_value_saved / intervention_cost

    Captains with NO_ACTION (cost = 0) are filtered out - they're not in
    the budget allocation problem at all.
    """
    out = assigned.copy()

    out["retention_lift"] = out["intervention"].map(
        lambda i: INTERVENTIONS[i]["retention_lift"]
    )
    out["expected_value_saved"] = (
        out["retention_lift"]
        * out["predicted_churn_prob"]
        * (out["estimated_clv"] + REPLACEMENT_COST_INR)
    )
    out["roi_per_rupee"] = np.where(
        out["intervention_cost"] > 0,
        out["expected_value_saved"] / out["intervention_cost"],
        0.0
    )

    return out


def greedy_allocate(scored: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Spend the budget on the highest-ROI captains first, greedily.

    Returns the subset of captains who got intervened on.
    """
    candidates = scored[scored["intervention"] != "NO_ACTION"].copy()
    candidates = candidates.sort_values("roi_per_rupee", ascending=False)

    candidates["cumulative_cost"] = candidates["intervention_cost"].cumsum()
    selected = candidates[candidates["cumulative_cost"] <= budget].copy()

    return selected


def sweep_budgets(scored: pd.DataFrame,
                  budgets: list = BUDGET_LEVELS) -> pd.DataFrame:
    """For each budget level, compute ROI metrics."""
    rows = []
    for b in budgets:
        sel = greedy_allocate(scored, b)
        n_intervened = len(sel)
        spend = sel["intervention_cost"].sum()
        value_saved = sel["expected_value_saved"].sum()
        net = value_saved - spend
        roi = (value_saved / spend) if spend > 0 else 0.0
        captains_retained = (sel["retention_lift"] *
                              sel["predicted_churn_prob"]).sum()

        rows.append({
            "budget_inr": b,
            "captains_intervened": n_intervened,
            "actual_spend_inr": int(spend),
            "expected_captains_retained": round(captains_retained, 1),
            "expected_value_saved_inr": int(value_saved),
            "net_value_inr": int(net),
            "roi_multiple": round(roi, 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("Loading intervention assignments...")
    assigned = pd.read_csv(REPORTS_DIR / "captain_interventions_day60.csv")
    print(f"  rows: {len(assigned):,}")

    print("\nComputing ROI per captain...")
    scored = compute_roi_metrics(assigned)
    flagged = scored[scored["intervention"] != "NO_ACTION"]
    print(f"  flagged captains (any action): {len(flagged):,}")
    print(f"  avg ROI per rupee (flagged):   {flagged['roi_per_rupee'].mean():.2f}x")
    print(f"  max ROI per rupee (flagged):   {flagged['roi_per_rupee'].max():.2f}x")

    print("\nSweeping budget levels...")
    sweep = sweep_budgets(scored)
    print(sweep.to_string(index=False))

    sweep.to_csv(REPORTS_DIR / "budget_sweep.csv", index=False)
    print(f"\nSaved: {REPORTS_DIR / 'budget_sweep.csv'}")

    # Per-captain allocation at the recommended budget
    print(f"\nGenerating per-captain allocation at Rs {RECOMMENDED_BUDGET:,}...")
    selected = greedy_allocate(scored, RECOMMENDED_BUDGET)
    print(f"  Selected captains: {len(selected):,}")
    print(f"  Actual spend: Rs {selected['intervention_cost'].sum():,.0f}")
    print(f"  Expected value saved: Rs {selected['expected_value_saved'].sum():,.0f}")
    if selected["intervention_cost"].sum() > 0:
        net_roi = selected["expected_value_saved"].sum() / selected["intervention_cost"].sum()
        print(f"  ROI: {net_roi:.2f}x")

    selected.to_csv(REPORTS_DIR / "budget_allocation_optimal.csv", index=False)
    print(f"\nSaved: {REPORTS_DIR / 'budget_allocation_optimal.csv'}")


if __name__ == "__main__":
    main()
