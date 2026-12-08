# Day 8 (old Days 12–14) – Partial reporting, retraining triggers, hybrid queue, drift monitoring
Date: 8 Dec 2026

Base setting (unless stated): chargeback delay 14 days, review budget 1%/day, weekly retraining with analyst feedback (P3), queue by probability. 3 seeds per setting, mean ± std.
42 runs (15 reused from Day 7, 27 new). Files: updated `src/simulator.py` + `src/experiments.py`, new `src/monitoring.py`, `tests/test_day8.py` (29/29 tests pass), notebook `07_day8.ipynb`, results in `results/day8_*.csv` and `results/figures/`.

---

## Experiment 5 – Partial reporting: the real selection-bias test ⭐

Only a share of **missed** frauds ever becomes a chargeback. Unreported fraud is never discovered, and the team trains on it as a **good** payment. Frauds reviewed by analysts are always discovered.

### Fraud caught (% of all frauds, whole replay)
| Reported | P2 chargebacks only | P3 + analyst feedback | P4 + 15% exploration | **Gap P3 − P2** |
|---|---|---|---|---|
| 100% | 23.03 ± 0.03 | 23.12 ± 0.11 | 20.30 ± 0.08 | +0.09 (noise) |
| 50% | 22.53 ± 0.06 | 22.90 ± 0.07 | 20.11 ± 0.03 | **+0.37** |
| 25% | 22.00 ± 0.17 | 22.79 ± 0.03 | 19.92 ± 0.13 | **+0.79** |

### Daily model quality (PR-AUC)
| Reported | P2 | P3 | P4 |
|---|---|---|---|
| 100% | 0.54 | 0.54 | 0.54 |
| 50% | 0.52 | 0.53 | 0.53 |
| 25% | **0.50** | **0.52** | 0.51 |

### Fraud $ caught
| Reported | P2 | P3 | P4 |
|---|---|---|---|
| 100% | 16.47 | 16.02 | 14.16 |
| 50% | 16.93 | 15.66 | 13.30 |
| 25% | 17.00 | 15.23 | 13.25 |

### What it means
1. **Poisoned labels hurt.** When only 25% of missed fraud is reported, chargebacks-only (P2) loses 1.0 point of catches and its model drops **0.54 → 0.50 PR-AUC**.
2. **Analyst feedback becomes valuable exactly when reporting is poor.** The P3 − P2 gap grows from **+0.09 (noise) to +0.79 points**, about **9× larger**, and P3 keeps model quality at 0.52. Analysts' verdicts are the only labels that never go missing. This **explains Day 7's "feedback adds nothing"**: with perfect reporting, feedback only arrives earlier; with poor reporting, it's information the model would otherwise **never** get.
3. **Exploration still doesn't pay off, even at 25% reporting.** P4 stays ~3 points below P3 in catches, and its model is no better (0.51 vs 0.52). Random reviews find fraud only ~3.5% of the time, so 15% of the budget buys very few new fraud labels. To work, exploration would need to be **smarter** (e.g. sample "uncertain" payments just below the review cut-off instead of random ones), or the budget would need to be much larger. That's a good "future work" point.
4. **Money vs count (a subtle selection-bias effect):** P3 catches **more frauds** but **fewer fraud dollars** than P2 at every reporting rate (e.g. 15.2% vs 17.0% at 25%). Hypothesis: analyst feedback comes only from the top of a probability-ordered queue, where frauds tend to be *smaller* (Day 6). Feeding those back teaches the model even more about small-amount fraud. **The feedback loop reinforces what the queue focuses on.** (A hypothesis consistent with Days 5–6, not proven; testing feedback from a money-ordered queue would check it.)
5. **Limitation:** reporting is random here (every victim reports with the same probability). In reality small frauds are less likely to be reported, which would make the poisoned labels **biased**, and analyst feedback probably even more important.

---

## Experiment 6 – Drift-triggered retraining vs fixed schedules

| Schedule | Retrains | Fraud caught | Fraud $ caught | Late fraud caught | Daily PR-AUC |
|---|---|---|---|---|---|
| Never | 0 | 22.34 ± 0.07 | 14.70 ± 0.41 | 22.48 | **0.48** |
| **Weekly** | 17 | **23.12 ± 0.11** | **16.02 ± 0.02** | **23.94** | **0.54** |
| Triggered, PSI > 0.02 | 0.67 (avg) | 22.38 ± 0.03 | 14.92 ± 0.58 | 22.57 | 0.49 |
| Triggered, PSI > 0.05 | 0 | 22.34 ± 0.07 | 14.70 ± 0.41 | 22.48 | 0.48 |

Weekly score-distribution PSI (seed 0): **0.002 – 0.018** for the whole replay (highest in week 16). Far below the usual 0.1 alarm level.

### What it means ⭐ (an important production lesson)
- The model's **score distribution barely moved** (PSI ≤ 0.018), so the drift trigger almost never fired, and "triggered" behaved like "never retrain".
- **Yet performance clearly decayed:** the frozen model's daily PR-AUC is 0.48 vs 0.54 with weekly retraining (Day 7).
- So the problem is **concept drift** (the *relationship* between features and fraud changes) more than **data drift** (the *inputs* or scores changing). Input monitoring alone **can't see** concept drift.
- **Lesson:** monitor **performance on newly arrived labels** (e.g. weekly PR-AUC on chargebacks + analyst verdicts), not just PSI on inputs/scores. And when retraining is cheap, a **fixed weekly schedule** is a safe default.

---

## Experiment 7 – Hybrid review queue (half by probability, half by expected loss)

| Queue | Fraud caught | Fraud $ caught |
|---|---|---|
| By probability | **23.12** | 16.02 |
| **Hybrid 50/50** | 17.41 | 33.27 |
| By probability × amount | 9.80 | **38.11** |

### What it means
- The hybrid keeps **75% of the maximum fraud count** (17.4 of 23.1) **and 87% of the maximum fraud dollars** (33.3 of 38.1).
- A naive 50/50 compromise on the straight line between the two extremes would give ~25.5% of fraud $ at 17.4% of frauds. The hybrid gets **33.3%**, i.e. far above the line.
- **Why:** the top probabilities and the top expected losses overlap little, and the first reviews of each kind are the most valuable (diminishing returns, Day 7).
- **Recommendation:** a hybrid queue is the best default when a bank cares about both **victims** (count) and **losses** (dollars). The split (50/50 here) is a business dial.

---

## Drift monitoring – weekly PSI of key features vs the warm-up (days 1–60)

| Feature | Typical weekly PSI | Verdict |
|---|---|---|
| TransactionAmt | 0.01–0.035 | stable |
| P_emaildomain | 0.01–0.05 | stable |
| has_identity | 0.000 | perfectly stable |
| C1, C14 | 0.005–0.04 | stable |
| C13, D1 | ~0.01–0.03 until week 8, then **0.04–0.08** | slow drift from ~week 9 |
| D15 | 0.01–0.03, rising to **0.06–0.10** by week 17 | slow, steady drift |
| card6 (credit/debit) | mostly < 0.06, **spikes 0.25 (week 4) and 0.22 (week 14)** | short temporary events |
| **ProductCD** | **0.15–0.32 every week** (0.10 in week 14) | **moderate–big shift from the start** |
| uid_n_before | 0.10 → **0.29** | drifts **by construction** (customers accumulate history) |
| secs_since_prev | 0.03 → 0.09 | slight, partly by construction |

### What it means
- **The product mix after the warm-up is different** from the warm-up (ProductCD PSI ~0.2–0.3 throughout). The model trained on days 1–60 sees a different blend of products later. That's a real business shift.
- **Several Vesta columns (C13, D1, D15) start drifting around week 9**, which lines up with **when the frozen model started falling behind (~week 10, Day 7)**. That's consistent with the frozen model ageing as these columns shift.
- **card6 spikes** in weeks 4 and 14 are short events (e.g. a campaign or a batch of one card type). Monitoring should flag them, but they don't necessarily need a retrain.
- **High PSI isn't automatically bad:** `uid_n_before` drifts simply because time passes. You must know *why* a feature moves before reacting.
- Contrast with Experiment 6: **individual features drift, but the overall score distribution stayed stable.** The model's score is a mix of many features, and shifts partly cancel out. Another reason to monitor **features and performance**, not only scores.

---

## Resume-ready findings
- Simulated **partial fraud reporting**: when only 25% of missed fraud becomes a chargeback, analyst feedback's value grew **9×** (+0.79 vs +0.09 points of fraud caught) and preserved model PR-AUC (0.52 vs 0.50), explaining when human-in-the-loop labels matter.
- Showed a **PSI-based retraining trigger never fired** (score PSI ≤ 0.018) while model PR-AUC decayed from 0.54 to 0.48, so **concept drift was invisible to input monitoring**; recommended performance monitoring on fresh labels plus scheduled retraining.
- Designed a **hybrid review queue** capturing **75% of the maximum fraud count and 87% of the maximum fraud dollars** at a 1% review budget.
- Built weekly **feature-drift monitoring (PSI)**; identified a persistent product-mix shift (PSI 0.2–0.3) and slow drift in vendor time-gap features from week 9, matching when a frozen model began to underperform.

---

## Interview questions I can now answer
1. **When does analyst feedback matter?** When reporting is incomplete: its value grew 9× going from 100% to 25% reporting, because analyst labels are the only ones that never go missing.
2. **Did exploration fix selection bias?** No, not even at 25% reporting: random reviews find fraud only ~3.5% of the time. Next step: uncertainty-based exploration near the cut-off.
3. **Why didn't your drift trigger work?** Score PSI stayed ≤ 0.018 while PR-AUC decayed: concept drift, not data drift. Input monitoring alone can't catch it; you need performance on fresh labels.
4. **How would you design the review queue?** Hybrid: 75% of max count and 87% of max dollars, far above a linear compromise.
5. **What drifted in your data?** Product mix (PSI 0.2–0.3), slow drift in C13/D1/D15 from week 9 (when the frozen model fell behind), and short card-type spikes; history features drift by construction.
6. **Any surprising result?** Analyst feedback increased fraud count but *reduced* fraud dollars caught, likely because feedback from a probability-ordered queue reinforces small-amount fraud patterns.
