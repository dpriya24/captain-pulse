"""
Captain Pulse - Intervention Engine (Pillar 5, Action Layer)
============================================================

Purpose
-------
Convert raw churn probabilities (from the XGBoost model in Pillar 4) into
concrete, budgeted actions per captain using the 2x2 matrix from the
positioning document:

                 |  Low CLV captain    |  High CLV captain
    -------------+---------------------+----------------------------
    Low risk     |  NO ACTION          |  NO ACTION
    High risk    |  SMS_LIGHT (Rs 350) |  OPS_CALL_BONUS (Rs 1,800)

The two "do nothing" quadrants are intentional — they preserve budget
for the captains who actually matter.

Intervention parameters (defensible defaults; tune in budget_simulator.py)
-------------------------------------------------------------------------
SMS_LIGHT:
    cost_per_captain     = Rs 350
    retention_lift       = 0.20     (retains 20% of would-be churners)

OPS_CALL_BONUS:
    cost_per_captain     = Rs 1,800
    retention_lift       = 0.45     (retains 45% of would-be churners)

How to run
----------
    cd Captain-Pulse
    python src/intervention_engine.py

Outputs (saved to outputs/reports/)
-----------------------------------
    captain_interventions_day60.csv   per-captain assigned action + cost
    intervention_matrix_summary.csv   2x2 cell-level captain counts + cost
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parent.parent
MODEL_DIR = REPO_ROOT / "outputs" / "model"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "features_day60.csv"

# Thresholds for the 2x2 quadrants
RISK_THRESHOLD = 0.40   # predicted_churn_prob >= 0.40 -> "high risk"
                        # Tunable. Alternatively use the top-decile cutoff.

# Intervention catalog
INTERVENTIONS = {
    "SMS_LIGHT": {
        "cost_per_captain": 350,
        "retention_lift": 0.20,
        "description": "Templated SMS + small fuel discount voucher",
    },
    "OPS_CALL_BONUS": {
        "cost_per_captain": 1800,
        "retention_lift": 0.45,
        "description": "Ops manager outreach + Rs 1,500 weekly retention bonus",
    },
    "NO_ACTION": {
        "cost_per_captain": 0,
        "retention_lift": 0.0,
        "description": "Do nothing; conserve budget",
    },
}

# Replacement cost per churned captain (from positioning doc)
REPLACEMENT_COST_INR = 3500


# ---------------------------------------------------------------------------
# CLV ESTIMATION
# ---------------------------------------------------------------------------

def estimate_clv(features: pd.DataFrame, take_rate: float = 0.20,
                 horizon_months: int = 6) -> pd.Series:
    """Estimate a captain's lifetime value (INR) over a 6-month forward horizon.

    Simple model:  CLV ~= 30d_earnings * take_rate * horizon_months
        - 30d_earnings: how much the captain grossed in the last 30 days
        - take_rate:    Rapido's effective revenue share (subscription model
                         approximates to ~20% net)
        - horizon_months: how far forward we count their value (6 months
                          is a reasonable "near-term LTV" for a marketplace)

    Returns a Series of CLV in INR, indexed like the input DataFrame.
    """
    monthly_revenue_to_rapido = features["earnings_30d_sum"] * take_rate
    clv = monthly_revenue_to_rapido * horizon_months
    return clv


# ---------------------------------------------------------------------------
# 2x2 ASSIGNMENT
# ---------------------------------------------------------------------------

def assign_interventions(scored: pd.DataFrame,
                         risk_threshold: float = RISK_THRESHOLD) -> pd.DataFrame:
    """Place each captain in one of the 4 quadrants and assign an intervention.

    Inputs:
        scored : DataFrame with columns:
            captain_id, predicted_churn_prob, estimated_clv

    Returns:
        DataFrame with added columns:
            risk_segment  : "low_risk" | "high_risk"
            value_segment : "low_clv"  | "high_clv"
            quadrant      : one of 4 strings
            intervention  : key from INTERVENTIONS
            intervention_cost
            expected_value_at_risk : CLV + replacement cost saved if retained
    """
    out = scored.copy()

    clv_median = out["estimated_clv"].median()

    out["risk_segment"] = np.where(
        out["predicted_churn_prob"] >= risk_threshold, "high_risk", "low_risk"
    )
    out["value_segment"] = np.where(
        out["estimated_clv"] >= clv_median, "high_clv", "low_clv"
    )

    def _quadrant(r):
        return f"{r['risk_segment']}__{r['value_segment']}"
    out["quadrant"] = out.apply(_quadrant, axis=1)

    def _assign(q):
        if q == "high_risk__high_clv":  return "OPS_CALL_BONUS"
        if q == "high_risk__low_clv":   return "SMS_LIGHT"
        return "NO_ACTION"
    out["intervention"] = out["quadrant"].map(_assign)

    out["intervention_cost"] = out["intervention"].map(
        lambda i: INTERVENTIONS[i]["cost_per_captain"]
    )
    out["expected_value_at_risk"] = out["estimated_clv"] + REPLACEMENT_COST_INR

    return out


def summarize_matrix(assigned: pd.DataFrame) -> pd.DataFrame:
    """Group by quadrant and report counts + costs."""
    summary = assigned.groupby("quadrant").agg(
        captains=("captain_id", "count"),
        avg_predicted_prob=("predicted_churn_prob", "mean"),
        avg_estimated_clv=("estimated_clv", "mean"),
        total_intervention_cost=("intervention_cost", "sum"),
    ).reset_index()
    summary["intervention"] = summary["quadrant"].map(
        lambda q: ("OPS_CALL_BONUS" if q == "high_risk__high_clv"
                   else "SMS_LIGHT" if q == "high_risk__low_clv"
                   else "NO_ACTION")
    )
    return summary[["quadrant", "intervention", "captains",
                    "avg_predicted_prob", "avg_estimated_clv",
                    "total_intervention_cost"]]


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("Loading model predictions + features...")
    preds = pd.read_csv(MODEL_DIR / "test_predictions_day60.csv")
    feats = pd.read_csv(FEATURES_PATH)
    print(f"  predictions: {len(preds):,}")
    print(f"  features:    {len(feats):,}")

    # Estimate CLV using the feature table (earnings_30d_sum)
    feats["estimated_clv"] = estimate_clv(feats)

    # Join predictions with CLV
    scored = preds.merge(
        feats[["captain_id", "estimated_clv"]],
        on="captain_id", how="left"
    )
    print(f"  joined:      {len(scored):,}")
    print(f"  CLV median:  Rs {scored['estimated_clv'].median():,.0f}")

    print("\nAssigning interventions...")
    assigned = assign_interventions(scored)

    print("\n2x2 Matrix Summary:")
    summary = summarize_matrix(assigned)
    print(summary.round(2).to_string(index=False))

    print(f"\nTotal monthly intervention cost: Rs {assigned['intervention_cost'].sum():,.0f}")
    print(f"Captains receiving any action:   {(assigned['intervention'] != 'NO_ACTION').sum():,} "
          f"({(assigned['intervention'] != 'NO_ACTION').mean()*100:.1f}%)")

    # Save outputs
    assigned.to_csv(REPORTS_DIR / "captain_interventions_day60.csv", index=False)
    summary.to_csv(REPORTS_DIR / "intervention_matrix_summary.csv", index=False)
    print(f"\nSaved:")
    print(f"  {REPORTS_DIR / 'captain_interventions_day60.csv'}")
    print(f"  {REPORTS_DIR / 'intervention_matrix_summary.csv'}")


if __name__ == "__main__":
    main()
