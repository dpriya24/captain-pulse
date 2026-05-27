# Captain Pulse
### A Retention Intelligence System for Rapido

**Status:** v1 — Snapshot Build (May 2026)

---

## The Summary

India's ride-hailing supply side is in crisis. In **Feb 2026, drivers staged an All-India strike** demanding minimum fares. Rapido alone has **1.5M+ captains** and loses ~20% per year — **₹105 Cr in annual replacement cost** before even counting the downstream hit to customer ETAs and surge pricing.

Today Rapido reacts *after* a captain has churned. **Captain Pulse predicts churn 30 days in advance** and recommends a budgeted, persona-specific intervention for each at-risk captain.

**Headline results on the test cohort:**

| Metric | Result | Target |
|---|---:|---:|
| Held-out AUC | **0.875** | ≥ 0.80 ✓ |
| Top-decile lift | **4.5×** | ≥ 4× ✓ |
| Top-decile capture rate | **45.5%** | ≥ 40% ✓ |
| Intervention ROI | **4.05×** | ≥ 3× ✓ |

> The strategic hook: **Customer churn in this industry looks like a demand problem but is actually a supply problem.** When captains quit, ETAs lengthen, surges spike, and customers leave. Rapido can't fix this by lowering fares — that breaks captain economics, which makes the supply problem worse. So the highest-leverage move on customer experience is captain retention.

---

## What the system does, end-to-end

```
  ┌──────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
  │ 90 days of       │    │ 22 features in   │    │ XGBoost model       │
  │ captain activity │ ─► │ 5 causal buckets │ ─► │ AUC 0.875           │
  │ (10k captains)   │    │ (earnings,       │    │ Top-decile capture  │
  └──────────────────┘    │  engagement,     │    │ 45.5%               │
                          │  tenure, macro,  │    └──────────┬──────────┘
                          │  competition)    │               │
                          └──────────────────┘               ▼
                                                  ┌─────────────────────┐
                                                  │ 2×2 intervention    │
                                                  │ matrix (risk × CLV) │
                                                  │ assigns one of:     │
                                                  │  • SMS_LIGHT ₹350   │
                                                  │  • OPS_CALL ₹1,800  │
                                                  │  • NO_ACTION        │
                                                  └──────────┬──────────┘
                                                             │
                                                             ▼
                                                  ┌─────────────────────┐
                                                  │ Budget simulator    │
                                                  │ + A/B test design   │
                                                  │ Streamlit app for   │
                                                  │ ops team            │
                                                  └─────────────────────┘
```

---

## The 6 pillars

Each pillar is documented and has runnable code.

| Pillar | What it does | Key files |
|---|---|---|
| **1. Problem Framing** | The business problem, the strategic hook, success criteria | [`docs/01_problem_framing.md`](docs/01_problem_framing.md) |
| **2. Data Foundation** | Synthetic 10k captains × 90 days with personas + macro shocks | [`src/generate_data.py`](src/generate_data.py), [`docs/02_data_dictionary.md`](docs/02_data_dictionary.md) |
| **3. EDA** | 8 figures organized around 6 business questions | [`notebooks/02_exploratory_analysis.ipynb`](notebooks/02_exploratory_analysis.ipynb) |
| **4. ML System** | 22 features → Decision Tree baseline → XGBoost → SHAP | [`src/features.py`](src/features.py), [`notebooks/04_modeling.ipynb`](notebooks/04_modeling.ipynb) |
| **5. Action Layer** | 2×2 matrix + budget simulator + A/B test design | [`src/intervention_engine.py`](src/intervention_engine.py), [`src/budget_simulator.py`](src/budget_simulator.py), [`docs/04_interventions_playbook.md`](docs/04_interventions_playbook.md), [`docs/05_ab_test_design.md`](docs/05_ab_test_design.md) |
| **6. Deployment** | 4-screen Streamlit app — Overview / At-Risk / Deep-Dive / Budget Sim | [`app/streamlit_app.py`](app/streamlit_app.py) |

---

## The model in one paragraph

The model is an **XGBoost classifier** (300 trees, max depth 5, lr 0.05) trained on 22 numeric features that summarize each captain's previous 30 days of activity. Features fall into 5 causal buckets — **earnings deterioration** (trips, earnings, rating slope), **active disengagement** (app opens, acceptance rate, cancellations, complaints), **tenure risk** (new captain, untrained, city, vehicle), **macro shocks** (strike days, fuel hike), and **platform competition** (moonlighting on Uber/Ola/Swiggy/Zomato). Target: did this captain stop trips for ≥7 consecutive days in the next 30 days? Out of 6,722 in-sample captains, **75/25 train/test split, stratified.** Held-out AUC 0.875, calibrated Brier score 0.069, top-decile lift 4.5× over a 10.6% base rate. The model deliberately doesn't use exotic features — every signal traces back to a behavior an ops manager could understand and verify.

---

## The intervention engine in one paragraph

The 2×2 matrix splits captains by **risk** (predicted churn probability ≥ 0.40) and **value** (estimated 6-month CLV vs cohort median). Only the high-risk row gets an action: **high-risk × high-CLV → OPS_CALL_BONUS** (₹1,800: ops call + ₹1,500 weekly retention bonus, assumed 45% lift); **high-risk × low-CLV → SMS_LIGHT** (₹350: templated SMS + fuel voucher, assumed 20% lift); **low-risk rows → no action** (preserving budget). On the test cohort, the engine spends ₹53,850/month on 7.7% of captains and produces **4.05× expected ROI**. The budget simulator confirms that ROI is monotonically decreasing in budget — greedy allocation by ROI-per-rupee is provably optimal here.

---

## Running it locally

**Prerequisites:** Python 3.11, a virtualenv, ~1 GB free disk.

```powershell
# 1. Clone and create venv
git clone <this-repo>
cd Captain-Pulse
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
# source venv/bin/activate    # macOS/Linux

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Regenerate the dataset (~30 seconds)
python src/generate_data.py

# 4. Build the feature table
python src/features.py

# 5. Run the modeling notebook (open in VS Code)
#    notebooks/04_modeling.ipynb

# 6. Run the intervention engine
python src/intervention_engine.py
python src/budget_simulator.py

# 7. Launch the Streamlit app
python -m streamlit run app/streamlit_app.py
```

Reproducibility: every random process is seeded. Cloning this repo and running the steps above yields identical numbers to those in this README.

---

## Repository layout

```
Captain-Pulse/
├── README.md                       ← you are here
├── requirements.txt
│
├── docs/
│   ├── 01_problem_framing.md       ← business framing + success criteria
│   ├── 02_data_dictionary.md       ← every column explained
│   ├── 04_interventions_playbook.md ← the 2×2, with worked examples
│   └── 05_ab_test_design.md        ← how to validate in production
│
├── src/
│   ├── generate_data.py            ← synthetic data generator (seeded)
│   ├── features.py                 ← 22 features from raw activity
│   ├── intervention_engine.py      ← 2×2 matrix assignment
│   └── budget_simulator.py         ← greedy ROI allocator
│
├── notebooks/
│   ├── 02_exploratory_analysis.ipynb  ← EDA (8 figures, 6 business questions)
│   ├── 04_modeling.ipynb              ← DT baseline → XGBoost → SHAP
│   └── 05_business_impact.ipynb       ← ROI story + sensitivity + scale-up
│
├── app/
│   └── streamlit_app.py            ← 4-screen interactive dashboard
│
├── data/
│   ├── raw/                        ← captain_master.csv, activity_90d.csv
│   └── processed/                  ← features_day60.csv
│
└── outputs/
    ├── figures/                    ← all PNG charts referenced in docs
    ├── model/                      ← xgb_churn_day60.pkl + predictions
    └── reports/                    ← intervention assignments + budget sweep
```

---

## Honest caveats


- **Data is synthetic.** Real Rapido operational data isn't publicly available. The data generator in [`src/generate_data.py`](src/generate_data.py) is documented and uses defensible assumptions for personas, macro shocks, and churn rates (~21% to match the FY25 estimate cited above).
- **Retention lifts are assumed, not measured.** SMS_LIGHT at 20% and OPS_CALL_BONUS at 45% come from industry benchmarks (Uber/Lyft public numbers). In production these would be the *output* of the A/B test in [`docs/05_ab_test_design.md`](docs/05_ab_test_design.md), not the input.
- **CLV is a back-of-envelope formula** — `earnings_30d × 0.20 take rate × 6 months`. The Head of Supply will accept this; a black-box Markov model would lose credibility.
- **Cohort size is 1,681 in the test set.** Numbers scale linearly to Rapido's 1.5M captain base; the scale-up math is in [`notebooks/05_business_impact.ipynb`](notebooks/05_business_impact.ipynb).

---

## What I'd do next (Phase 2)

If this was a real production system and I had another quarter:

1. **Replace synthetic data** with a 30-day sample of real captain activity, retrain, recalibrate.
2. **Run the A/B test** in 2 cities (Bangalore + Hyderabad), 8 weeks, ~3,130 captains enrolled.
3. **Build a daily scoring pipeline** instead of the snapshot model — score every captain every day, recommend an action, log outcomes.
4. **Add a fairness audit** — check whether the model's flagging rate is balanced across cities, vehicle types, and tenure bands.
5. **Extend the matrix to 3×3** — add a "warning" tier between low and high risk for proactive nudges.

---
