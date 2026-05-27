# Pillar 5 — Interventions Playbook

**Project:** Captain Pulse — A Retention Intelligence System for Rapido

---

## 1. Why a 2×2 (and not "intervene on everyone the model flags")

The model gives us a probability for every captain. The naive move is "call everyone above 0.40 risk." That's wrong, for two reasons:

**Reason 1 — captains are not equally valuable.** A captain who grosses ₹40k/month is worth ~10x more in 6-month CLV than one who grosses ₹4k. Spending the same retention budget on both wastes money.

**Reason 2 — interventions are not equally expensive.** A templated SMS + voucher costs ₹350. An ops manager phone call + retention bonus costs ₹1,800. We need to match the *intensity of the response* to the *value at stake*.

The 2×2 forces both decisions at once:

|                | Low CLV captain | High CLV captain |
|----------------|-----------------|------------------|
| **Low risk**   | NO ACTION       | NO ACTION        |
| **High risk**  | SMS_LIGHT (₹350) | OPS_CALL_BONUS (₹1,800) |

The two "do nothing" cells are deliberate. They're not lazy — they're how the budget gets concentrated on the captains who actually matter.

---

## 2. The two thresholds

### Risk threshold: predicted_churn_prob ≥ 0.40

Why 0.40 and not 0.50? Because the test-set base rate is ~10.6%. A threshold of 0.40 means "we think this captain is ~4× more likely than average to quit in 30 days." That matches the top-decile lift the model achieves (4.5×). Going higher (0.50+) misses too many real churners. Going lower (0.30) wastes budget on false positives.

This threshold is tunable in `src/intervention_engine.py` via the constant `RISK_THRESHOLD`.

### Value threshold: estimated_clv ≥ median

We split by the *median* CLV of the scored cohort, not a fixed rupee number. This makes the segmentation portable — when Rapido scales the system across cities or rolls it out at full population, the threshold automatically adjusts to the local distribution.

---

## 3. CLV estimation

We use a simple, defensible formula:

```
estimated_clv = earnings_30d_sum × take_rate × horizon_months
              = earnings_30d_sum × 0.20         × 6
```

- **earnings_30d_sum** — what the captain grossed in the last 30 days (from the feature table)
- **take_rate = 0.20** — Rapido's approximate net revenue share under the subscription model
- **horizon_months = 6** — a reasonable "near-term LTV" for marketplace supply

A power-earner with ₹40k/30d → CLV ~ ₹48,000. A casual captain with ₹6k/30d → CLV ~ ₹7,200.

This is intentionally a back-of-envelope number, not a Markov chain. The Head of Supply will accept a simple, transparent formula. They won't accept a black box.

---

## 4. The two interventions

### SMS_LIGHT — ₹350 per captain, 20% retention lift

**Who it's for:** lower-value, high-risk captains. We don't want to spend ₹1,800 on someone whose 6-month CLV is ₹7k — the math doesn't work.

**What it is:**
- Templated push notification + SMS acknowledging recent low earnings
- Small (₹250–500) fuel discount voucher
- Link to the in-app "earnings boost" tips screen

**Why 20% lift:** based on industry benchmarks for low-touch retention nudges (Uber and Lyft have published numbers in the 15–25% range for similar templated outreach).

### OPS_CALL_BONUS — ₹1,800 per captain, 45% retention lift

**Who it's for:** high-value, high-risk captains. These are the ones we genuinely can't afford to lose.

**What it is:**
- 5-minute outbound call from an ops manager
- ₹1,500 weekly retention bonus (paid out as ₹500 × 3 if they hit a trip target)
- ₹300 to cover the ops manager's time + system cost

**Why 45% lift:** human contact + financial incentive together routinely produce double the lift of templated outreach. The 45% figure is conservative; real-world post-call retention can reach 50–60% but we don't want to promise that in the deck.

### NO_ACTION — ₹0, 0% lift

The two low-risk cells. These captains don't need our help this month. **Important:** "no action" doesn't mean "ignore forever" — the model scores everyone daily, so these captains re-enter the funnel if their behavior deteriorates.

---

## 5. The ROI math, one captain at a time

Take a high-value, high-risk captain. CLV = ₹25,000. Predicted churn = 0.65.

**Without intervention:**
- Expected loss = 0.65 × (25,000 + 3,500 replacement cost) = ₹18,525 in expected value at risk

**With OPS_CALL_BONUS (₹1,800):**
- Retained 45% of the time we would have lost them
- Expected value saved = 0.45 × 0.65 × 28,500 = ₹8,336
- Net = ₹8,336 − ₹1,800 = **+₹6,536**
- ROI = 8,336 / 1,800 = **4.63×**

Now contrast with a lower-value high-risk captain. CLV = ₹6,000. Predicted churn = 0.50.

**With OPS_CALL_BONUS (₹1,800):**
- Expected value saved = 0.45 × 0.50 × (6,000 + 3,500) = ₹2,137
- Net = ₹2,137 − ₹1,800 = **+₹337** (marginal)

**With SMS_LIGHT (₹350):**
- Expected value saved = 0.20 × 0.50 × 9,500 = ₹950
- Net = ₹950 − ₹350 = **+₹600**
- ROI = 950 / 350 = **2.71×**

This is why the matrix recommends SMS_LIGHT for the second captain — same person, but the cheaper intervention dominates because of their lower CLV.

---

## 6. Budget allocation: greedy is optimal

When the budget is fixed (say ₹100k/month), we have a classic resource-allocation problem. The greedy rule is provably optimal here:

1. Score every flagged captain by `roi_per_rupee = expected_value_saved / intervention_cost`
2. Sort descending
3. Spend the budget top-down until it runs out

The proof is simple: costs are linear, captains are independent, and there are no constraints other than the budget. Greedy can't be beaten.

`src/budget_simulator.py` implements this and produces:
- `budget_sweep.csv` — ROI at 9 budget levels
- `budget_allocation_optimal.csv` — per-captain spend at the recommended budget

---

## 7. What the test-cohort numbers actually show

Running on the 1,681-captain test cohort (day 60 scoring):

| Cell | Captains | Avg pred. prob | Avg CLV | Spend |
|---|---:|---:|---:|---:|
| high_risk × high_clv → OPS_CALL_BONUS | 6 | 0.67 | ₹18,385 | ₹10,800 |
| high_risk × low_clv  → SMS_LIGHT       | 123 | 0.59 | ₹8,855 | ₹43,050 |
| low_risk × high_clv  → NO_ACTION       | 835 | 0.02 | ₹28,004 | ₹0 |
| low_risk × low_clv   → NO_ACTION       | 717 | 0.09 | ₹13,197 | ₹0 |

**Total spend: ₹53,850/month. Expected value saved: ₹218,299. ROI: 4.05×.**

The "only 6 high-value high-risk captains" observation is real, not a bug: high-risk captains tend to *already* have low earnings (declining earnings is the signal). Most of the high-value captains in the cohort are still earning well and not flagged.

---

## 8. What this playbook deliberately doesn't do

- **No personalized messaging copy.** That's a marketing/CRM problem, not a data science problem.
- **No fairness / debiasing checks beyond city.** Pillar 6 / next steps.
- **No multi-touch sequences.** If SMS_LIGHT doesn't work, we don't escalate to OPS_CALL in the same month. (That's how you accidentally spend ₹2,150 per captain.)
- **No exclusion rules for captains in active disputes/investigations.** In production you'd join against the ops case management system; out of scope here.

---

## 9. Files this playbook governs

```
src/intervention_engine.py       2×2 logic + per-captain assignment
src/budget_simulator.py          Greedy budget allocator + sweep
notebooks/05_business_impact.ipynb  Visual story + sensitivity analysis
outputs/reports/captain_interventions_day60.csv      Per-captain output
outputs/reports/intervention_matrix_summary.csv      Cell-level summary
outputs/reports/budget_sweep.csv                     ROI at each budget level
outputs/reports/budget_allocation_optimal.csv        Per-captain at recommended budget
```
