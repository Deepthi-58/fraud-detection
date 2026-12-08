# Day 7 (old Days 9–11) – Full simulator experiments
Date: 8 Dec 2026

Setup: replay days 61–182 (~17.5 weeks) after a 60-day warm-up. Weekly retraining (LightGBM, undersampling 1:5, 300 trees). **Base setting:** chargeback delay D = 14 days, review budget K = 1% of payments per day, policy P3 (chargebacks + analyst feedback), queue ordered by probability.
**3 random seeds per setting**, reported as mean ± std. 10 distinct settings × 3 seeds = 30 runs.
Files: `src/experiments.py`, updated `src/simulator.py`, `tests/test_day7.py` (24/24 tests pass), notebook `06_experiments.ipynb`, results in `results/day7_*.csv` and `results/figures/`.

**How to read "std":** the spread across seeds was tiny (mostly 0.02–0.4 points), so differences bigger than ~0.3 points are real, and smaller ones are not.

---

## Experiment 1 – How much does label delay hurt? (K = 1%, P3)

| Delay D | Fraud caught | Fraud $ caught | Late-period fraud caught | Daily model PR-AUC |
|---|---|---|---|---|
| 0 days (instant) | **23.77 ± 0.07** | **17.25 ± 0.37** | 24.81 | **0.59** |
| 7 days | 23.27 ± 0.10 | 16.68 ± 0.03 | 24.22 | 0.56 |
| 14 days | 23.12 ± 0.11 | 16.02 ± 0.02 | 23.94 | 0.54 |
| 21 days | 23.04 ± 0.07 | 15.97 ± 0.21 | 23.80 | 0.53 |

**What it means**
- **The model itself gets clearly worse with slower labels:** daily PR-AUC drops **0.59 → 0.53** (−10%) from instant labels to 21 days.
- **What the analysts catch drops less:** −0.7 points of frauds and **−1.3 points of fraud dollars (−7% relative)**. Why smaller? With a 1% budget the team can catch at most ~28% of fraud, and the top of the ranking stays good even when the overall ranking weakens. The capacity ceiling cushions the damage.
- **Most of the loss happens in the first week of delay** (0 → 7 days), then it flattens. Fresh labels matter most.
- All differences are many times larger than the std → **real effects**.

---

## Experiment 2 – Is more analyst capacity worth it? (D = 14, P3)

| Budget K | Fraud caught | Fraud $ caught | Ceiling (max possible, ~3.5% fraud) |
|---|---|---|---|
| 0.5% | 12.65 ± 0.04 | 8.08 ± 0.13 | ~14% |
| 1% | 23.12 ± 0.11 | 16.02 ± 0.02 | ~28% |
| 2% | 38.60 ± 0.08 | 30.80 ± 0.39 | ~57% |

**What it means**
- **Fraud count shows diminishing returns:** the first 0.5% of reviews catches 12.7% of fraud, the next 0.5% adds 10.5 points, and the next full 1% adds 15.5 points (only ~7.7 per 0.5%). Doubling the team from 1% to 2% catches **1.67×** the frauds, not 2×.
- **Fraud dollars scale almost linearly** (8 → 16 → 31%): each extra review still finds big-dollar fraud, because big frauds sit *lower* in a probability-ordered queue.
- At 0.5% the team is at ~88% of the ceiling; at 2% only ~68%. The model is best at the very top of its ranking.
- **Business framing:** "Going from 1% to 2% review capacity raises fraud caught from 23% to 39% and fraud dollars caught from 16% to 31%." That's a staffing decision with a measurable return.

---

## Experiment 3 – Retraining policies (D = 14, K = 1%)

| Policy | Fraud caught | Fraud $ caught | Late-period fraud caught | Daily PR-AUC |
|---|---|---|---|---|
| P1 never retrain | 22.34 ± 0.07 | 14.70 ± 0.41 | 22.48 ± 0.12 | **0.48** |
| P2 chargebacks only | 23.03 ± 0.03 | **16.47 ± 0.20** | 23.90 ± 0.04 | 0.54 |
| P3 chargebacks + analyst feedback | **23.12 ± 0.11** | 16.02 ± 0.02 | **23.94 ± 0.09** | 0.54 |
| P4 P3 + 15% random exploration | 20.30 ± 0.08 | 14.16 ± 0.01 | 21.21 ± 0.06 | 0.54 |

### Over time (weekly recall @ 1%)
- Weeks 0–8: P1, P2 and P3 are almost identical.
- **From week 10 on, P1 (never retrain) falls behind by ~1.5–2.5 points per week**: the frozen model ages as fraud patterns drift (about 2.5 months after its training data ends).
- P4 is consistently ~3 points below the others from week 0.

### What it means
1. **Retraining matters (P1 vs P2/P3):** +0.8 points of frauds, **+1.3 to +1.8 points of fraud $**, +1.5 points in the late period, and daily model quality **0.48 → 0.54 PR-AUC (+12%)**. The benefit grows over time.
2. **Analyst feedback adds nothing measurable (P2 vs P3):** fraud caught 23.03 vs 23.12 (within ~1 std), and fraud $ even slightly *higher* without feedback (16.47 vs 16.02). **Why:** feedback only speeds up labels for the ~1% of payments analysts review, which are mostly frauds the model *already* catches; every other label arrives 14 days later anyway. The new information is small.
3. **Exploration hurt (P4):** −2.8 points of frauds and **no improvement in model quality** (PR-AUC 0.54 for both P3 and P4). Random payments are rarely fraud (~3.5%), so 15% of the budget is mostly spent on good payments.
4. **Why didn't exploration fix selection bias here?** Because in this simulation **every fraud eventually gets a label through a chargeback**. The model is never blind to the frauds it scores low; it only learns about them 14 days later. Exploration only buys "14 days earlier" on a few random payments.
   → **Key insight:** exploration should matter when **unreviewed fraud is often never reported** (e.g. small amounts the cardholder doesn't notice). That's a realistic extension: "only X% of unreviewed fraud ever becomes a chargeback". It's a great Day 8 experiment.

---

## Experiment 4 – Queue order: probability vs probability × amount (D = 14, K = 1%, P3)

| Queue ordered by | Fraud caught | Fraud $ caught | Daily PR-AUC |
|---|---|---|---|
| Probability | **23.12 ± 0.11** | 16.02 ± 0.02 | 0.54 |
| Probability × amount (expected loss) | 9.80 ± 0.05 | **38.11 ± 0.13** | 0.55 |

**What it means**
- The money-ordered queue catches **2.4× more fraud dollars (38% vs 16%)** but **less than half the frauds by count (9.8% vs 23%)**.
- This **confirms Day 6's static result (35% of fraud $) over 4 months of simulated operation** with delayed labels and retraining.
- The model's own quality is unchanged (0.54 vs 0.55). Only the **order** of the review queue changes, so this is a **business choice**, not a modelling one:
  - minimise **money lost** → order by expected loss
  - minimise **number of victims** → order by probability
  - a **hybrid** (e.g. half the budget each way) is a natural follow-up.

---

## Resume-ready findings (my real numbers)
- Built a day-by-day fraud **production simulator** (4 months, chargeback delay, analyst budget, weekly retraining), 30 runs over 3 seeds with leakage-proof label timing enforced by tests.
- **Label delay:** going from instant labels to a 21-day chargeback delay cut daily model PR-AUC from **0.59 to 0.53** and fraud dollars caught by **7%**; most of the loss came in the first week of delay.
- **Retraining:** weekly retraining vs a frozen model raised daily PR-AUC from **0.48 to 0.54** and fraud dollars caught by **~1.5 points**; the frozen model fell behind after ~10 weeks.
- **Analyst capacity:** doubling review capacity from 1% to 2% raised fraud caught from **23% to 39%** (1.67×, diminishing returns) and fraud dollars from **16% to 31%**.
- **Queue design:** ordering reviews by expected loss (probability × amount) caught **2.4× more fraud dollars** (38% vs 16%) at the same capacity, trading off fraud count.
- **Negative results, reported honestly:** analyst feedback added no measurable gain when every fraud is eventually reported via chargeback, and 15% random exploration reduced catches by 2.8 points without improving the model.

---

## Interview questions I can now answer
1. **How did you know the differences weren't noise?** 3 seeds per setting; std was 0.02–0.4 points; I only claim differences well above that.
2. **How much does label delay hurt?** Model PR-AUC 0.59 → 0.53 from 0 to 21 days; fraud $ caught −7%; mostly in the first week. The review-capacity ceiling cushions the impact on catches.
3. **Is retraining worth it?** Yes: +12% model PR-AUC and a growing advantage after ~10 weeks.
4. **Did analyst feedback help?** Not measurably, because it only speeds up labels for payments the model already ranks highly, and all other labels arrive via chargebacks anyway.
5. **What about selection bias / exploration?** In my setting exploration hurt, because chargebacks eventually label every fraud, so the model isn't blind to low-scored fraud, only late. Exploration should matter when much unreviewed fraud is never reported. I tested that next.
6. **Should the review queue be ordered by probability or expected loss?** It depends on the goal: expected loss caught 2.4× more dollars, probability caught 2.4× more frauds. That's a business decision, and I quantified the trade-off.
7. **Is more analyst capacity worth it?** 1% → 2% gives 1.67× the frauds and 1.9× the fraud dollars.

---

## Next (Day 8)
- **Partial reporting:** only a share of unreviewed fraud ever becomes a chargeback → does exploration (P4) start to pay off? (Tests the selection-bias story properly.)
- **Drift-triggered retraining:** retrain only when monitoring signals drift (PSI / weekly performance drop) vs a fixed weekly schedule.
- **Hybrid queue:** part of the budget by probability, part by expected loss.
- Write-up of all simulator results.
