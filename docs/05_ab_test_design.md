# Pillar 5 — A/B Test Design

**Project:** Captain Pulse — A Retention Intelligence System for Rapido
**Author:** Debashree Sahoo
**Status:** v1 — Snapshot Build

---

## 1. Why we need an A/B test (and not just "ship it")

The model says it can save captains. The intervention engine says it can do so at 4× ROI. But every number in `notebooks/05_business_impact.ipynb` is an **expected value**, built on two assumptions:

1. The model's churn probabilities are accurate (we validated this on a held-out set — Brier score is good, but real-world data drift is unmeasured)
2. The retention lifts (20% for SMS_LIGHT, 45% for OPS_CALL_BONUS) match the industry benchmarks we cited

Both are testable. An A/B test is the only way to learn the *actual* lift in Rapido's specific captain population. Without it, we'd be shipping a model that might be doing nothing — or worse, hurting the captains we touch.

---

## 2. The experimental design

### Unit of randomization: captain_id

We randomize at the individual captain level, not city or vehicle type. This is the simplest design and avoids cross-contamination (captains in the same city don't talk to each other much about ops outreach).

### Arms

| Arm | Description | Allocation |
|---|---|---:|
| **Control** | Captains who would have received SMS_LIGHT or OPS_CALL_BONUS, but get nothing | 50% |
| **Treatment** | Captains receive the intervention assigned by the engine | 50% |

We deliberately do **not** split treatment into "SMS arm" and "OPS arm" — the assignment is determined by the 2×2 quadrant the captain falls into. So a captain in `high_risk__low_clv` would either get SMS_LIGHT (treatment) or nothing (control). A captain in `high_risk__high_clv` would either get OPS_CALL_BONUS (treatment) or nothing (control). This preserves the recommendation system's logic.

### Eligibility

A captain enters the experiment if all three are true on the day they're scored:

1. They were active at any point in the past 30 days (not already churned)
2. The model assigns them to a non-NO_ACTION quadrant (i.e., predicted_churn_prob ≥ 0.40)
3. They haven't received any retention outreach from Rapido in the past 45 days (to avoid contamination)

### Duration

**Minimum 8 weeks**, ideally 12. The model predicts a 30-day forward churn event. We need at least one full 30-day forward window after the intervention to observe the outcome, plus 1–2 more "post-period" windows to confirm the lift isn't just a deferral (i.e., captains we "saved" don't just churn 60 days later).

---

## 3. The primary metric

**Day-30 active rate = % of captains in arm who logged ≥ 1 trip between day 16 and day 30 after randomization.**

Why this and not "1 − churn rate"? Because our model's churn label is "no trips in 30 consecutive days," which is itself a 30-day window. Using the active rate at day 30 lets us measure the same outcome the model was trained on, while keeping the metric simple to compute and explain.

### Secondary metrics

- **Earnings_30d_post**: total earnings per captain in the 30 days after intervention. Catches the case where we retain a captain but they earn less.
- **Acceptance_rate_30d_post**: did the intervention restore their engagement, or did they just keep collecting the bonus without working?
- **Ops cost realized**: did the ops team actually deliver the intervention, or did half the captains never pick up the phone?

---

## 4. Sample size calculation

To detect a **5 percentage point lift** in day-30 active rate (e.g., 60% control → 65% treatment) at **80% power** and **α = 0.05** (two-sided):

```
n per arm = ~1,565 captains
total experiment size = ~3,130 captains
```

At Rapido's flagging rate of ~7.7% from the 2×2 matrix, we'd need to score **~40,000 captains** to enroll 3,130 into the experiment. At a daily scoring cadence and ~10,000 active captains per city, that's:

- **1 large city (Bangalore, ~10k active): 4 weeks to enrollment**
- **2 mid cities (Hyderabad + Chennai): 2 weeks to enrollment**

We'd recommend running in 2 cities to enroll faster *and* learn city-level heterogeneity.

If we want to detect a smaller lift (3 pp), sample size doubles. If 8 pp, halves. The 5 pp target is calibrated against the 45% retention lift assumption in the engine — a 45% relative lift on a ~10% churn base translates to ~4.5 pp absolute, so we set the detectable effect just slightly above that.

---

## 5. Pre-registration (commitments we make before launching)

To avoid p-hacking and protect the experiment's credibility, we pre-commit to:

1. **The primary metric** (day-30 active rate) is the only metric we'll use to call the experiment a success.
2. **No subgroup mining.** We'll report the 2×2 quadrant split because that's part of the model's logic, but we won't slice by city, vehicle type, tenure, or any other feature for the primary decision.
3. **Stopping rule:** the experiment runs the full 8 weeks, unless we observe a *negative* effect with p < 0.01 in the first 4 weeks, in which case we stop for harm.
4. **Multiple testing correction:** if we ultimately report any sub-group results in the final memo, we'll Bonferroni-correct.

---

## 6. What "success" looks like

| Outcome | Action |
|---|---|
| Treatment retention lift ≥ assumed lift, p < 0.05 | Ship the system to all cities. Re-estimate ROI with true lifts. |
| Lift positive but smaller than assumed | Ship, but recalibrate the budget simulator with the real numbers — total ROI may drop from 4.05× to 2-3× |
| Lift indistinguishable from zero | Don't ship. Investigate: bad intervention design? wrong target population? model false positives? |
| **Negative lift** | Stop, debrief, write a post-mortem. The interventions might be annoying captains. |

The third row is the most important. A negative result is *useful* — it tells Rapido they were wasting money. Pre-committing to honor it is what separates analytics from advocacy.

---

## 7. The novelty problem (and why we don't pretend it's not a problem)

A first-time intervention always has some novelty effect — captains pay attention to the new SMS, the unfamiliar ops call. The lift we measure in week 1 might be inflated.

**Mitigation:**
- Report week-1 lift and week-8 lift separately. If they're identical, novelty isn't the story.
- After the initial A/B, run a smaller **A/A/B test** 3 months later: 33% control, 33% same-treatment, 33% slightly-different-treatment-copy. If the lift survives a copy refresh, it's real.

---

## 8. Ethical considerations

- **Captains randomized to control don't get intervention they "deserve."** That's the cost of the experiment. We mitigate by capping the experiment at 8 weeks and ensuring the control group still receives Rapido's existing baseline outreach (whatever's normal).
- **No deception.** Treatment captains aren't told "this is an experiment," but they're also not told they were specifically targeted. The SMS reads the same as it would in production.
- **Opt-out path.** Any captain who calls support and asks not to be contacted is removed from the experiment (and the production system).
- **Compensation honored.** If a control-arm captain quits during the experiment, they don't get retroactive intervention. But the ₹3,500 replacement cost is on us, not them.

---

## 9. Reporting plan

At experiment end:

- **Memo (3 pages)** to the Head of Supply with: arm-level day-30 active rate, lift estimate + 95% CI, p-value, ROI re-estimate, recommendation
- **Slide (1 slide)** for the leadership review with: headline lift number, headline ROI, ship/no-ship recommendation, and one chart
- **Data table** with every captain's randomization, treatment, and outcome — for audit and re-analysis

---

## 10. What this design deliberately doesn't try to test

- Whether SMS_LIGHT is better than OPS_CALL_BONUS for the same captain. (Different design — Latin square or factorial — out of scope.)
- Whether 0.40 is the right risk threshold. (That's a model tuning question, not a treatment-effect question.)
- Whether the 6-month CLV horizon is right. (Sensitivity analyzed in the notebook; we don't need an experiment for it.)

This experiment answers exactly one question: **does the intervention engine, as designed, retain more captains than doing nothing?** If yes, we ship and iterate. If no, we redesign.
