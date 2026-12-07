# Day 6 (old Days 6–8) – Money-based decisions, explanations, final test score, simulator part 1
Date: 7 Dec 2026

Files added: `src/decision.py`, `src/explain.py`, `src/simulator.py`, `tests/test_day6.py`
Notebooks: `04_decisions.ipynb`, `05_simulator.ipynb` · Results in `results/day6_*.csv`

---

## PART A – From scores to decisions by money

### A1. Calibration (fit on validation, checked on test)
| | Brier score (lower = better) |
|---|---|
| Raw LightGBM scores | **0.0232** |
| Calibrated (isotonic) | 0.0235 |

Reliability table, riskiest 10% of test payments: raw predicted 0.224 vs actual 0.233 (close); calibrated predicted 0.273 vs actual 0.233 (too high).

**What it means**
- The raw LightGBM scores were **already well calibrated**, because we trained without class weights (Day 5). Re-weighting is what usually breaks calibration.
- Calibration fitted on validation made things **slightly worse** on test, because validation had more fraud (3.9%) than test (3.4%). The calibrator learned a "too high" curve. That's drift again.
- **Honest takeaway:** calibration is a check, not a magic step. Here it confirmed the raw probabilities were already usable. Lower-is-better Brier says to prefer the raw scores; in the simulator / API we can use raw scores, or re-fit the calibrator on recent data.

### A2. Decision policies on TEST (42 days, cost assumptions: review $5, friction $10, chargeback $15)
| Policy | Alerts/day | Frauds caught | False alarms | Fraud $ caught | Fraud $ missed | Total cost | **Saved vs no model** |
|---|---|---|---|---|---|---|---|
| Flag nothing | 0 | 0 | 0 | $0 | $611k | $672k | 0% |
| Flag everything | 2,822 | 4,073 | 114,461 | $611k | $0 | $1.74M | **−158%** |
| F1-optimal threshold (0.317) | 77 | 1,760 | 1,474 | $215k | $396k | $462k | 31.3% |
| Cost-optimal threshold (0.070) | 282 | 2,761 | 9,097 | $398k | $213k | $383k | 43.0% |
| **Expected-cost rule (amount-aware)** | **222** | 2,383 | 6,938 | **$450k** | $161k | **$303k** | **55.0%** |

**What it means**
- **The amount-aware rule saves 55% of fraud-related costs** (≈$369k over 42 days) with ~222 alerts/day, and catches **74% of fraud dollars**.
- It beats the best single threshold (43%) with **fewer** alerts, because it reviews big payments at a lower probability and lets small low-risk ones through.
- **F1 is the wrong target for a business:** it saves only 31%, because it ignores amounts and review costs.
- Reviewing everything costs more than fraud itself (−158%), which is why a model and a budget are needed at all.
- The cost-optimal threshold (0.07) is much lower than F1's (0.32): when missed fraud is expensive, you accept more false alarms.

### A3. Review capacity (TEST): rank the queue by probability or by expected loss?
| Review rate | By probability: fraud caught | By probability: fraud $ caught | By p × amount: fraud caught | **By p × amount: fraud $ caught** |
|---|---|---|---|---|
| 0.5% | 13.0% | 7.6% | 7.0% | **24.4%** |
| 1% | 24.4% | 14.4% | 12.5% | **35.0%** |
| 2% | 38.1% | 27.7% | 20.6% | **47.7%** |
| 5% | 53.9% | 48.2% | 40.5% | **67.0%** |

**What it means:** with the same 1% review capacity, ordering the queue by **expected loss** catches **2.4× more fraud money** (35% vs 14%), but fewer frauds by count. It's a real business **trade-off**: count (customer harm, number of victims) vs dollars (financial loss). This fixes Day 5's "money < count" finding.

### A4. Cost sensitivity (expected-cost rule, TEST)
| Review cost | Alerts/day | Saved |
|---|---|---|
| $2 | 265 | 59.6% |
| $5 | 222 | 55.0% |
| $10 | 176 | 49.9% |
→ The conclusion is **robust**: ~50–60% saved across a 5× range of review costs. Cheaper reviews → more alerts → more saved.

---

## PART B – Final test score and explanations

### B1. Final static-model score (used once; nothing changed because of it)
| | PR-AUC | ROC-AUC | recall@1% | precision@1% | money@1% | recall@5% | money@5% |
|---|---|---|---|---|---|---|---|
| Validation (days 101–140) | 0.601 | 0.924 | 23.2% | 90.6% | 15.1% | 62.3% | 60.1% |
| **TEST (days 141–182)** | **0.484** | 0.897 | 24.4% | 83.7% | 14.3% | 53.7% | 48.2% |

**What it means**
- PR-AUC drops **0.60 → 0.48** on the later period. Test is further from the training data, so fraud patterns have drifted. That's the **realistic** number to report: still **~14× random** (random PR-AUC = the test fraud rate ≈ 0.034).
- The top of the ranking stays strong: reviewing the top 1% still means **84% of reviews are real fraud**.
- The gap between validation and test is the clearest motivation for the simulator: **a model trained once decays**.

### B2. SHAP: what drives the model (top 2,000 riskiest test payments)
Top features by mean |SHAP|: C1, C13, C14, C8, C5, C4, C11, D8, C2, C7, card6, card_n_before, D2, P_emaildomain_freq, C6.

Reading the beeswarm (right = pushes to fraud, red = high value):
- **C1 high → fraud** (strongest). C1 is a Vesta count (e.g. how many addresses/cards are linked to this payment's details).
- **C13 and C14: low → fraud, high → normal.** Established customers with large counts look safe.
- **D8 high → safer** (D = time gaps in days; a long history looks legitimate).
- **card_n_before high → riskier.** This matches Day 4 (long-history accounts carry fraud labels forward).
- **card6** (credit vs debit) appears as grey, because it's a category; credit pushes right (Day 2: credit 2.7× riskier).

### B3. Reasons for the top 10 alerts
**All top 10 were real fraud.** Several look almost identical: **$22.748, product C, credit, C1 ≈ 184–203, C8 ≈ 134, C7 ≈ 50**.
- That's very likely **the same fraudster or account making repeated payments**, a **fraud ring / repeated-attack pattern**. → This is exactly what **graph features** (Day 9) target: linking payments through shared cards, devices and emails.

**Honest limitation:** the top reasons are anonymised **C columns** ("C1 = 199"), which an analyst can't interpret. My readable engineered features (e.g. "card has 300 earlier payments") rank lower. For the API (Day 11), options: show readable features first, or describe C columns generically ("unusually many linked cards/addresses"). Write this in the README.

---

## PART C – Production simulator, part 1

Setup: warm-up days 1–60 (first model), replay days 61–182 (~17 weeks), chargeback delay **D = 14 days**, review budget **K = 1%/day**, weekly retraining, undersampling 1:5, 300 trees.

### C1. No label used too early ✅
| Retrain day | Training rows | Latest label day used |
|---|---|---|
| 68 | 223,977 | 67 |
| 75 | 224,188 | 74 |
| 82 | 247,633 | 81 |
| 89 | 268,274 | 88 |
| 96 | 288,788 | 95 |
- Every retrain used only labels known **before** that day (also a unit test).
- Training rows grow as delayed labels arrive. Between day 68 and 75 they barely grow, because the first replay days' unreviewed labels only arrive 14 days later (day 75+).

### C2. Never retrain (P1) vs weekly retrain with analyst feedback (P3)
| Policy | Fraud caught (whole replay) | Fraud $ caught |
|---|---|---|
| P1 never | 22.4% | 14.4% |
| **P3 feedback** | **23.2%** | **16.0%** |

Weekly recall @ 1%: both ~0.20–0.28. P3 is ahead in most weeks, and the gap **grows in later weeks** (weeks 9–15: +1.5 to +2 points).

**What it means**
- Retraining with feedback helps, but **modestly** in this first run (+0.8 pt fraud, +1.6 pt fraud $).
- "Never retrain" doesn't collapse: the warm-up model generalises reasonably; the drift effect builds slowly over weeks.
- Context: test fraud rate ~3.4% means a 1% review can catch **at most ~29%** of fraud on a day. Both policies are close to that ceiling, which limits how much any policy can gain at K = 1%.
- **One run, one seed:** differences this size need **3 seeds** to confirm. That's Day 7.
- Idea for Day 7: the queue currently ranks by probability; ranking by **expected loss** (A3) should raise fraud $ caught a lot.

---

## Resume-ready numbers (fill-in done)
- Held-out test (6 weeks later than training): **PR-AUC 0.48** (≈14× random), **84% precision** in the top-1% review queue
- Amount-aware expected-cost decision rule: **saved 55% of fraud-related costs** vs no model (~222 alerts/day), vs 31% for an F1-optimised threshold; robust from 50–60% across review costs of $2–$10
- Ranking the review queue by expected loss caught **2.4× more fraud dollars** at a 1% review budget (35% vs 14%)
- Built a day-by-day production simulator with 14-day chargeback delay and a 1% analyst budget; weekly retraining with analyst feedback beat a frozen model (+1.6 pts of fraud $ caught), with leakage-proof label timing enforced by tests

---

## Interview questions I can now answer
1. **Did calibration help?** No: raw LightGBM (trained without class weights) was already calibrated (Brier 0.0232 vs 0.0235). The calibrator fitted on validation overestimated risk on test because the fraud rate drifted from 3.9% to 3.4%.
2. **How did you pick the threshold?** Expected cost with stated assumptions, amount-aware. 55% saved vs 31% for F1, robust to review costs from $2–$10.
3. **Why did test PR-AUC drop from 0.60 to 0.48?** Test is further from training; fraud patterns drift. It's why the system needs retraining, which the simulator studies.
4. **What does the model rely on?** Vesta's count columns (C1, C13, C14) and time-gap columns (D8, D2), plus card type, email frequency and card history.
5. **What did you notice in the top alerts?** Near-identical repeated payments ($22.748, product C, credit, similar counts), probably one fraudster or ring. That motivated graph features.
6. **Does retraining help?** Modestly in the first run (+1.6 pts of fraud $); measured with 3 seeds and multiple delays/budgets next.
