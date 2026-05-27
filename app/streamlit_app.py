"""
Captain Pulse - Streamlit App (Pillar 6)
========================================

A 4-screen retention intelligence app for Rapido's Head of Supply.

Screens
-------
1. Overview         - headline metrics + the 2x2 matrix + ROI curve
2. At-Risk Captains - sortable, filterable top-decile list
3. Captain Deep-Dive - pick any captain, see features + history + why-flagged
4. Budget Simulator - interactive ROI slider

How to run
----------
    cd Captain-Pulse
    streamlit run app/streamlit_app.py

The app expects these files (all produced by earlier pillars):
    data/raw/captain_master.csv
    data/raw/captain_activity_90d.csv
    data/processed/features_day60.csv
    outputs/model/test_predictions_day60.csv
    outputs/model/xgb_feature_importance.csv
    outputs/reports/captain_interventions_day60.csv
    outputs/reports/budget_sweep.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# PAGE CONFIG (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Captain Pulse - Rapido Retention",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# PATHS + CONSTANTS
# ---------------------------------------------------------------------------

APP_FILE = Path(__file__).resolve()
REPO_ROOT = APP_FILE.parent.parent

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODEL_DIR = REPO_ROOT / "outputs" / "model"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"

# Reuse the intervention catalog from the engine (kept in-line to avoid
# import-path issues when running streamlit from app/)
INTERVENTIONS = {
    "SMS_LIGHT":      {"cost": 350,  "lift": 0.20, "desc": "Templated SMS + voucher"},
    "OPS_CALL_BONUS": {"cost": 1800, "lift": 0.45, "desc": "Ops call + Rs 1,500 bonus"},
    "NO_ACTION":      {"cost": 0,    "lift": 0.0,  "desc": "Do nothing"},
}
REPLACEMENT_COST_INR = 3500


# ---------------------------------------------------------------------------
# DATA LOADERS (cached)
# ---------------------------------------------------------------------------

@st.cache_data
def load_master():
    return pd.read_csv(RAW_DIR / "captain_master.csv",
                       parse_dates=["join_date", "churn_date"])

@st.cache_data
def load_activity():
    return pd.read_csv(RAW_DIR / "captain_activity_90d.csv",
                       parse_dates=["date"])

@st.cache_data
def load_features():
    return pd.read_csv(PROCESSED_DIR / "features_day60.csv")

@st.cache_data
def load_predictions():
    return pd.read_csv(MODEL_DIR / "test_predictions_day60.csv")

@st.cache_data
def load_feature_importance():
    return pd.read_csv(MODEL_DIR / "xgb_feature_importance.csv")

@st.cache_data
def load_interventions():
    return pd.read_csv(REPORTS_DIR / "captain_interventions_day60.csv")

@st.cache_data
def load_budget_sweep():
    return pd.read_csv(REPORTS_DIR / "budget_sweep.csv")


# ---------------------------------------------------------------------------
# HELPER: formatting
# ---------------------------------------------------------------------------

def inr(x, short=False):
    """Format INR. e.g. inr(125000) -> 'Rs 1.25 L', inr(125000, short=False) -> 'Rs 1,25,000'."""
    x = float(x)
    if short:
        if abs(x) >= 1e7:
            return f"Rs {x/1e7:.2f} Cr"
        if abs(x) >= 1e5:
            return f"Rs {x/1e5:.2f} L"
        if abs(x) >= 1e3:
            return f"Rs {x/1e3:.1f}k"
        return f"Rs {x:,.0f}"
    return f"Rs {x:,.0f}"


# ===========================================================================
# SCREEN 1: OVERVIEW
# ===========================================================================

def screen_overview():
    st.title("Captain Pulse - Retention Intelligence")
    st.caption("Snapshot view of captain churn risk across the test cohort, "
               "with the 2x2 intervention matrix and ROI economics.")

    assigned = load_interventions()
    sweep = load_budget_sweep()

    # ---------- HEADLINE METRICS ----------
    total = len(assigned)
    flagged = (assigned["intervention"] != "NO_ACTION").sum()
    high_value = (assigned["intervention"] == "OPS_CALL_BONUS").sum()
    monthly_spend = assigned["intervention_cost"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Captains scored", f"{total:,}")
    c2.metric("Flagged for action", f"{flagged:,}", f"{flagged/total*100:.1f}% of cohort")
    c3.metric("High-value rescues", f"{high_value}", "OPS_CALL_BONUS")
    c4.metric("Monthly spend", inr(monthly_spend), "₹54k for this cohort")

    st.divider()

    # ---------- 2x2 + ROI CURVE side by side ----------
    left, right = st.columns(2)

    with left:
        st.subheader("The 2x2 intervention matrix")
        # Build the 2x2 grid
        matrix = assigned.groupby("quadrant").size().to_dict()
        grid = np.array([
            [matrix.get("high_risk__low_clv", 0), matrix.get("high_risk__high_clv", 0)],
            [matrix.get("low_risk__low_clv", 0),  matrix.get("low_risk__high_clv", 0)],
        ])

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(grid, annot=True, fmt='d', cmap='Reds',
                    xticklabels=['Low CLV', 'High CLV'],
                    yticklabels=['High Risk', 'Low Risk'],
                    cbar_kws={'label': 'Captain count'}, ax=ax)
        labels = [['SMS_LIGHT\n(Rs 350)', 'OPS_CALL\n(Rs 1,800)'],
                  ['NO ACTION', 'NO ACTION']]
        for i in range(2):
            for j in range(2):
                ax.text(j+0.5, i+0.75, labels[i][j], ha='center', va='center',
                        fontsize=9, color='darkblue', fontweight='bold')
        ax.set_title("Captain count by quadrant")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        st.subheader("ROI vs monthly budget")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(sweep['budget_inr'], sweep['roi_multiple'], 'o-',
                linewidth=2.5, color='#2c7fb8', markersize=8)
        ax.axhline(3.0, ls='--', color='red', label='3x ROI target')
        ax.set_xlabel("Monthly budget (Rs)")
        ax.set_ylabel("ROI multiple")
        ax.set_title("ROI shrinks as budget grows (best captains first)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()

    # ---------- QUADRANT TABLE ----------
    st.subheader("Quadrant-level summary")
    summary = (assigned.groupby(["quadrant", "intervention"])
               .agg(captains=("captain_id", "count"),
                    avg_pred_prob=("predicted_churn_prob", "mean"),
                    avg_clv=("estimated_clv", "mean"),
                    total_cost=("intervention_cost", "sum"))
               .reset_index()
               .sort_values("captains", ascending=False))
    summary["avg_pred_prob"] = (summary["avg_pred_prob"] * 100).round(1).astype(str) + "%"
    summary["avg_clv"] = summary["avg_clv"].apply(lambda x: inr(x))
    summary["total_cost"] = summary["total_cost"].apply(lambda x: inr(x))
    summary.columns = ["Quadrant", "Intervention", "Captains",
                       "Avg predicted churn", "Avg CLV", "Total spend"]
    st.dataframe(summary, hide_index=True, use_container_width=True)


# ===========================================================================
# SCREEN 2: AT-RISK CAPTAINS
# ===========================================================================

def screen_at_risk():
    st.title("At-Risk Captains")
    st.caption("Sortable list of every captain flagged by the model. "
               "Use filters to slice by city and intervention type.")

    assigned = load_interventions()
    master = load_master()

    # Join in city + tenure
    merged = assigned.merge(
        master[["captain_id", "city", "vehicle_type", "tenure_days_at_snapshot_start"]],
        on="captain_id", how="left"
    )

    # ---------- FILTERS ----------
    left, mid, right = st.columns([2, 2, 1])
    with left:
        cities = ["(All)"] + sorted(merged["city"].dropna().unique().tolist())
        sel_city = st.selectbox("City", cities)
    with mid:
        interventions = ["(All)", "OPS_CALL_BONUS", "SMS_LIGHT", "NO_ACTION"]
        sel_int = st.selectbox("Intervention", interventions, index=1)
    with right:
        min_prob = st.slider("Min churn prob", 0.0, 1.0, 0.40, 0.05)

    # Apply filters
    df = merged.copy()
    if sel_city != "(All)":
        df = df[df["city"] == sel_city]
    if sel_int != "(All)":
        df = df[df["intervention"] == sel_int]
    df = df[df["predicted_churn_prob"] >= min_prob]

    # Sort
    df = df.sort_values("predicted_churn_prob", ascending=False)

    st.markdown(f"**{len(df):,} captains match these filters.**")

    # Add a "rank" column and format
    display = df[[
        "captain_id", "city", "vehicle_type",
        "tenure_days_at_snapshot_start",
        "predicted_churn_prob", "estimated_clv",
        "intervention", "intervention_cost"
    ]].copy()
    display["predicted_churn_prob"] = (display["predicted_churn_prob"] * 100).round(1).astype(str) + "%"
    display["estimated_clv"] = display["estimated_clv"].apply(lambda x: inr(x))
    display["intervention_cost"] = display["intervention_cost"].apply(lambda x: inr(x))
    display.columns = ["Captain ID", "City", "Vehicle", "Tenure (d)",
                       "Churn prob", "Est. CLV", "Intervention", "Cost"]

    st.dataframe(display, hide_index=True, use_container_width=True, height=500)


# ===========================================================================
# SCREEN 3: CAPTAIN DEEP-DIVE
# ===========================================================================

def screen_deep_dive():
    st.title("Captain Deep-Dive")
    st.caption("Pick a captain to see their features, 30-day activity history, "
               "and why the model flagged (or didn't flag) them.")

    assigned = load_interventions()
    features = load_features()
    activity = load_activity()
    importance = load_feature_importance()

    # ---------- CAPTAIN PICKER ----------
    # Sort options: highest risk first (more interesting examples)
    sorted_ids = assigned.sort_values("predicted_churn_prob", ascending=False)["captain_id"].tolist()
    sel_id = st.selectbox(
        "Pick a captain (sorted by churn probability, highest first):",
        sorted_ids[:200],   # cap at top 200 for performance
        format_func=lambda x: f"{x}  (prob: {assigned.loc[assigned['captain_id']==x, 'predicted_churn_prob'].iloc[0]:.0%})"
    )

    if not sel_id:
        return

    row = assigned[assigned["captain_id"] == sel_id].iloc[0]
    feat_row = features[features["captain_id"] == sel_id]
    if len(feat_row) == 0:
        st.warning("Feature row not found for this captain.")
        return
    feat_row = feat_row.iloc[0]
    act = activity[activity["captain_id"] == sel_id].sort_values("day_index")

    # ---------- CAPTAIN HEADER CARD ----------
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted churn", f"{row['predicted_churn_prob']*100:.1f}%")
    c2.metric("Estimated CLV", inr(row['estimated_clv']))
    c3.metric("Quadrant", row['quadrant'])
    c4.metric("Action", row['intervention'])

    st.divider()

    # ---------- 30-DAY ACTIVITY HISTORY ----------
    st.subheader("90-day activity history")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))

    axes[0,0].plot(act["day_index"], act["trips"], color="#2c7fb8")
    axes[0,0].set_title("Daily trips")
    axes[0,0].axvspan(45, 46, alpha=0.2, color="red", label="strike")
    axes[0,0].axvline(60, color="orange", ls="--", alpha=0.5, label="fuel hike")
    axes[0,0].axvline(60, color="black", ls=":", alpha=0.5)
    axes[0,0].set_xlabel("Day"); axes[0,0].legend(fontsize=8)

    axes[0,1].plot(act["day_index"], act["earnings"], color="#41ae76")
    axes[0,1].set_title("Daily earnings (Rs)")
    axes[0,1].set_xlabel("Day")

    axes[1,0].plot(act["day_index"], act["acceptance_rate"], color="#d95f0e")
    axes[1,0].set_title("Acceptance rate")
    axes[1,0].set_xlabel("Day")
    axes[1,0].set_ylim(0, 1.05)

    axes[1,1].plot(act["day_index"], act["app_opens"], color="#756bb1")
    axes[1,1].set_title("App opens")
    axes[1,1].set_xlabel("Day")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    # ---------- WHY-FLAGGED: top features for this captain ----------
    st.subheader("Why the model flagged (or didn't flag) this captain")
    st.caption("Top features driving the prediction, ranked by global importance. "
               "Captain's own value shown next to each.")

    top_feats = importance.head(10).copy()
    top_feats["captain_value"] = top_feats["feature"].apply(
        lambda f: feat_row.get(f, np.nan)
    )

    # Format values
    def _fmt_val(v):
        if pd.isna(v):
            return "n/a"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        return f"{v:.2f}"

    top_feats["captain_value"] = top_feats["captain_value"].apply(_fmt_val)
    top_feats.columns = ["Feature", "Global importance", "This captain's value"]
    st.dataframe(top_feats, hide_index=True, use_container_width=True)


# ===========================================================================
# SCREEN 4: BUDGET SIMULATOR
# ===========================================================================

def screen_budget_simulator():
    st.title("Budget Simulator")
    st.caption("Move the slider to see how many captains we'd intervene on at each budget, "
               "and the resulting ROI.")

    assigned = load_interventions()

    # Compute ROI per captain (same logic as budget_simulator.py)
    df = assigned.copy()
    df["retention_lift"] = df["intervention"].map(
        lambda i: INTERVENTIONS[i]["lift"]
    )
    df["expected_value_saved"] = (
        df["retention_lift"]
        * df["predicted_churn_prob"]
        * (df["estimated_clv"] + REPLACEMENT_COST_INR)
    )
    df["roi_per_rupee"] = np.where(
        df["intervention_cost"] > 0,
        df["expected_value_saved"] / df["intervention_cost"],
        0.0
    )

    candidates = df[df["intervention"] != "NO_ACTION"].sort_values(
        "roi_per_rupee", ascending=False).copy()
    candidates["cumulative_cost"] = candidates["intervention_cost"].cumsum()

    max_spend = int(candidates["intervention_cost"].sum())

    # ---------- SLIDER ----------
    budget = st.slider(
        "Monthly budget (Rs)",
        min_value=10_000,
        max_value=300_000,
        value=100_000,
        step=5_000,
        format="Rs %d",
    )

    # Greedy allocate
    selected = candidates[candidates["cumulative_cost"] <= budget].copy()

    actual_spend = selected["intervention_cost"].sum()
    value_saved = selected["expected_value_saved"].sum()
    n_int = len(selected)
    retained = (selected["retention_lift"] * selected["predicted_churn_prob"]).sum()
    roi = (value_saved / actual_spend) if actual_spend > 0 else 0.0
    net = value_saved - actual_spend

    # ---------- METRICS ----------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Captains intervened on", f"{n_int}", f"of {len(candidates)} flagged")
    c2.metric("Actual spend", inr(actual_spend))
    c3.metric("Expected captains retained", f"{retained:.1f}")
    c4.metric("ROI multiple", f"{roi:.2f}x")

    st.markdown(f"### Expected value saved: **{inr(value_saved)}** "
                f"&nbsp;|&nbsp; Net value: **{inr(net)}**")

    if actual_spend >= max_spend:
        st.info(f"💡 At Rs {max_spend:,} the budget saturates - "
                f"we've already intervened on every captain the model flagged. "
                f"More money doesn't help unless we lower the risk threshold.")

    st.divider()

    # ---------- BREAKDOWN BY INTERVENTION TYPE ----------
    st.subheader("Spend breakdown")
    breakdown = (selected.groupby("intervention")
                 .agg(captains=("captain_id", "count"),
                      spend=("intervention_cost", "sum"),
                      value_saved=("expected_value_saved", "sum"))
                 .reset_index())
    breakdown["roi"] = (breakdown["value_saved"] / breakdown["spend"]).round(2)
    breakdown["spend"] = breakdown["spend"].apply(lambda x: inr(x))
    breakdown["value_saved"] = breakdown["value_saved"].apply(lambda x: inr(x))
    breakdown.columns = ["Intervention", "Captains", "Spend", "Value saved", "ROI"]
    st.dataframe(breakdown, hide_index=True, use_container_width=True)

    # ---------- ROI CURVE WITH CURRENT POSITION ----------
    st.subheader("Where we are on the ROI curve")
    sweep = load_budget_sweep()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(sweep['budget_inr'], sweep['roi_multiple'], 'o-',
            linewidth=2, color='#2c7fb8', label='ROI curve')
    ax.axvline(budget, color='red', ls='--', linewidth=2, label=f'Current: Rs {budget:,}')
    ax.axhline(3.0, ls=':', color='gray', alpha=0.7, label='3x target')
    ax.set_xlabel("Monthly budget (Rs)")
    ax.set_ylabel("ROI multiple")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ===========================================================================
# SIDEBAR + ROUTER
# ===========================================================================

def main():
    st.sidebar.title("🛵 Captain Pulse")
    st.sidebar.caption("Rapido retention intelligence")
    st.sidebar.divider()

    screen = st.sidebar.radio(
        "Navigate",
        ["Overview", "At-Risk Captains", "Captain Deep-Dive", "Budget Simulator"],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "This is a **portfolio project** simulating a captain churn "
        "prediction + intervention system for Rapido. Data is synthetic "
        "(documented in `docs/02_data_dictionary.md`). Model is XGBoost "
        "achieving AUC 0.875, top-decile lift 4.5x."
    )
    st.sidebar.markdown(
        "**Built by:** Debashree Sahoo  \n"
        "**For:** Product Analyst, Rapido Supply"
    )

    if screen == "Overview":
        screen_overview()
    elif screen == "At-Risk Captains":
        screen_at_risk()
    elif screen == "Captain Deep-Dive":
        screen_deep_dive()
    elif screen == "Budget Simulator":
        screen_budget_simulator()


if __name__ == "__main__":
    main()
