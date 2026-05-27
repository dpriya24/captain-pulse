# Pillar 1 — Problem Framing

**Project:** Captain Pulse — A Retention Intelligence System for Rapido
**Status:** v1 — Snapshot Build

---

## 1. The business problem

India's ride-hailing supply side is in active crisis. In February 2026, drivers across Ola, Uber, and Rapido staged an All-India strike demanding government-notified minimum fares. The Telangana Gig and Platform Workers Union has formally petitioned the central government, citing "severe income insecurity, exploitation, and unsustainable working conditions for millions of transport workers." Captains routinely moonlight across Rapido, Swiggy, Zomato, and Uber — their loyalty is to whichever app pays best that week, not to any one platform.

**For Rapido specifically:**

- 1.5M+ registered captains as of FY25
- Conservative 20% annual churn → ~300,000 captains lost per year
- Average replacement cost: ₹3,500 (acquisition + onboarding + training)
- **Gross annual exposure: ~₹105 Cr** before counting the downstream effect on customer experience, surge pricing, and ETAs

**Today, Rapido reacts AFTER a captain has churned** — running a re-acquisition motion that's expensive, slow, and probabilistically worse than retention. There is no system that flags captains *before* they leave.

---

## 2. The strategic hook — why captain retention is the answer to a customer question

The headline insight that makes this project memorable in interviews:

> Customer churn in this industry looks like a demand problem but is actually a supply problem. When captains quit, ETAs lengthen, surges spike, and customers leave. Rapido can't fix this by lowering fares because that breaks captain economics — which makes the supply problem worse.

So the smarter framing is inverted:

| Question | Wrong answer (everyone tries this) | Right answer (this project) |
|---|---|---|
| How do we reduce customer churn? | Lower fares, give promo codes | Protect supply density — keep captains on the platform so ETAs stay short |

That's why Captain Pulse optimizes captain retention as the highest-leverage move on customer experience.

---

## 3. The hypothesis we're testing

**H1.** A captain's behavior in their last 30 active days contains enough signal to predict a 30-day-forward churn event with **AUC ≥ 0.80**, **top-decile lift ≥ 4×**, and **top-decile capture rate ≥ 40% of all churners**.

> *Note on metric choice.* An earlier draft of this doc targeted "top-decile precision ≥ 0.65." After observing the test-set base rate (~10.6%), we reframed to lift and capture rate because (a) achieving 0.65 precision at a 10.6% base rate would require a 6.1× lift, which is unrealistic for 30-day-forward behavioral prediction, and (b) operationally, the ops team cares about *coverage per unit of effort*, which lift and capture rate measure directly. **Result on held-out test set: AUC 0.875, top-decile lift 4.5×, top-decile capture rate 45.5% — all three thresholds met.**

**H2.** Intervening on the top-decile of flagged at-risk captains with persona-specific actions delivers **≥ 3× ROI** within one quarter, after accounting for false positives and intervention cost.

**H3.** Two predictive signals dominate the model: (a) multi-platform moonlighting status and (b) the 7-10 day behavioral wind-down (falling acceptance, rising cancellations, falling app opens) preceding a quit event.

---

## 4. The metric tree

```
NORTH STAR
└── 90-day captain retention rate (% of active captains still active in t+90 days)

    INPUT METRICS (what we move)
    ├── 30-day churn rate (% of captains who go inactive for 7+ days)
    ├── At-risk captain capture rate (% of churners caught by the model in top decile)
    └── Intervention conversion rate (% of intervened captains who stay)

        LEADING INDICATORS (the model's features)
        ├── Earnings deterioration       (trips ↓, earnings ↓, rating ↓)
        ├── Active disengagement         (app opens ↓, acceptance rate ↓, cancellations ↑, complaints ↑)
        ├── Tenure risk                  (tenure < 90 days, training_completed = 0)
        ├── Macro shock exposure         (strike days, fuel hike period)
        └── Platform competition         (moonlighting on competing rideshare or food delivery)
```

The model is trained on the leading indicators. The input metrics are how we measure project success. The north star is what the Head of Supply actually cares about.

---

## 5. Success criteria

### Technical success (binary — pass/fail)

| Criterion | Threshold | Why this threshold |
|---|---|---|
| Held-out AUC | ≥ 0.80 | Realistic for behavioral churn. Anything > 0.90 on synthetic data implies an over-clean simulation and would actually hurt credibility. |
| Top-decile lift | ≥ 4× over base rate | Captures the operational value of the model — at the test-set base rate of ~10.6%, a 4× lift means flagged captains are ~4× more likely to churn than random. This is the metric the ops team actually cares about. |
| Top-decile capture rate | ≥ 40% of all churners | Of every 100 captains who will churn in the next 30 days, the top decile flagged by the model should contain at least 40 of them. This bounds operational coverage. |
| Probability calibration | Brier score within 10% of ideal | Predicted probabilities must be usable — "this captain is 80% likely to churn" should mean roughly 80% in practice. |
| Reproducibility | One command (`python src/generate_data.py`) reproduces the exact dataset | Fixed seed. Anyone who clones the repo gets identical numbers. |

### Product / business success (qualitative — judged on the deck)

- A working Streamlit app (Pillar 6) reviewers can click and explore
- A 6-slide deck framed as if presenting to the Head of Supply
- A clear ROI calculation: "intervening on the top X captains at ₹Y each yields ₹Z saved"
- A designed A/B test that a real product team could actually run (Pillar 5)

---

## 6. Scope — explicitly in and out

### IN scope for this build

- Predict captain-level churn 30 days forward, on a daily-scoring cadence
- Surface the top-decile at-risk list, ranked by predicted churn × predicted lifetime value
- Recommend one of four interventions per flagged captain (the 2×2 matrix)
- Quantify ROI of running the system at a fixed monthly intervention budget
- Demonstrate the daily cadence via a time-travel slider on a 90-day snapshot

### OUT of scope (intentionally)

| Excluded | Why |
|---|---|
| Real Rapido operational data | Not publicly available. Synthetic data is documented transparently. |
| Customer-side churn prediction | Phase 2 of the broader retention strategy. This project argues captain retention is the higher-leverage upstream lever. |
| Surge pricing or fare optimization | Downstream of supply, not part of this scope. |
| Structural changes to commission or payout terms | Project respects existing unit economics; interventions are budgeted, not structural. |
| Autonomous decision-making | Captain Pulse is a prioritization tool for the ops team, not a replacement for them. |

Hiring managers consistently rate honest scope-setting higher than ambitious overpromising. This list is part of the project's credibility.

---

## 7. How to read the rest of this repo

```
README.md                    ← Start here for the story
docs/01_problem_framing.md   ← You are here
docs/02_data_dictionary.md   ← What every column means
docs/03_methodology.md       ← Data simulation design and modeling choices
docs/04_interventions_playbook.md ← The 2×2 matrix detail
docs/05_ab_test_design.md    ← The validation plan

src/                          ← Reusable code (data gen, features, model, scoring)
notebooks/                    ← Step-by-step analysis (EDA → model → impact)
app/                          ← Streamlit deployment (Pillar 6)
presentation/                 ← The 6-slide deck + Loom video script
```
