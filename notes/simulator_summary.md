# Production Fraud Simulator: Results Summary (Days 6–8)

*One page, README-ready. All numbers are from my own runs on IEEE-CIS (Kaggle), 3 seeds each, mean ± std where shown.*

## Why a simulator?
A static test score (PR-AUC 0.48 on days 141–182) says how good a model is **once**. A real fraud team lives with three constraints a static test ignores:
1. **Labels arrive late.** A missed fraud is only known when the chargeback comes in (days to weeks later).
2. **Analysts are limited.** Only a small share of payments can be reviewed each day.
3. **Labels depend on decisions.** Reviewed payments get a verdict today; unreviewed fraud may never be reported.

The simulator replays the data **day by day** with these rules and measures what a fraud team would actually catch.

## Setup
- Warm-up: days 1–60 train the first model. Replay: days 61–182 (~17 weeks).
- Each day: score payments → analysts review the top **K%** → reviewed frauds are blocked and labelled immediately; other labels arrive after **D days** (chargeback), and only a share of missed fraud is ever reported.
- Retraining: LightGBM (undersampling 1:5, 300 trees) on **only the labels known before that day** (enforced by unit tests).
- **Base setting:** D = 14 days, K = 1%/day, weekly retraining with analyst feedback, queue ordered by fraud probability.
- Context: fraud is ~3.5% of payments, so a 1% budget can catch **at most ~28%** of frauds.

## Key results

| # | Question | Result |
|---|---|---|
| 1 | How much does label delay hurt? | Daily model PR-AUC **0.59 → 0.53** from instant to 21-day labels; fraud $ caught 17.3% → 16.0% (−7%). Most of the loss happens in the first week of delay. |
| 2 | Is more analyst capacity worth it? | 1% → 2% review budget: frauds caught **23% → 39%** (1.67×, diminishing returns), fraud $ **16% → 31%** (~1.9×). |
| 3 | Is retraining worth it? | Weekly retraining vs frozen model: PR-AUC **0.48 → 0.54** (+12%), +1.3 to +1.8 pts fraud $; the gap grows after ~10 weeks. |
| 4 | Does analyst feedback help? | Not when every fraud is eventually reported (+0.09 pts, noise). |
| 5 | ...and when reporting is incomplete? | With only 25% of missed fraud reported, feedback's value grows **9×** (+0.79 pts) and keeps PR-AUC at 0.52 vs 0.50. |
| 6 | Does 15% random exploration fix selection bias? | No: −2.8 pts of frauds and no model gain, even at 25% reporting (random reviews are fraud only ~3.5% of the time). |
| 7 | Can a drift alarm decide when to retrain? | Score PSI stayed **0.002–0.018** all replay, so a PSI trigger almost never fired and behaved like "never retrain" (PR-AUC 0.48). Performance decayed anyway: **concept drift**, invisible to input/score monitoring. |
| 8 | How should the review queue be ordered? | By probability: 23.1% frauds / 16.0% fraud $. By expected loss: 9.8% / **38.1%** (2.4× the dollars). **Hybrid 50/50: 17.4% / 33.3%**, i.e. 75% of the max count and 87% of the max dollars. |

**Feature drift (weekly PSI vs warm-up):** ProductCD shifts 0.15–0.32 from the start (product mix changes); C13, D1 and D15 start drifting around week 9, which matches when the frozen model falls behind; card6 shows short spikes (weeks 4 and 14).

## Recommendations for a real fraud team
1. **Retrain on a fixed weekly schedule** when it is cheap; don't wait for a drift alarm.
2. **Monitor performance on newly arrived labels**, not only PSI on inputs or scores.
3. **Use a hybrid queue** and treat the probability/expected-loss split as a business dial (victims vs dollars).
4. **Analyst feedback is insurance** against under-reported fraud; exploration needs to be smarter (uncertainty-based, near the review cut-off) to pay off.
5. **Review capacity is a staffing decision with a measurable return** (1% → 2% ≈ 1.67× frauds, 1.9× dollars).

## Limitations (stated honestly)
- Offline replay of one public dataset (~6 months, one merchant); real label delays vary per payment.
- Blocking a reviewed fraud doesn't change future attacker behaviour in the simulation (no adaptive fraudsters).
- Partial reporting is random at a fixed rate; in reality small frauds are probably reported less often.
- Costs ($5 review, $10 friction, $15 chargeback fee) are assumptions; Day 6 showed conclusions hold for review costs from $2 to $10.

## Resume bullets
- Built a **day-by-day production simulator** for fraud detection (590k payments) modelling **chargeback delay, limited analyst capacity and partial fraud reporting**, with leakage-proof label timing enforced by unit tests.
- Quantified operations trade-offs: a 21-day label delay cut model PR-AUC from **0.59 to 0.53**; weekly retraining lifted PR-AUC **12%** over a frozen model; doubling analyst capacity caught **1.67×** the frauds.
- Showed that **drift alarms on score distributions missed concept drift** (PSI ≤ 0.02 while performance decayed), and recommended label-based performance monitoring.
- Designed a **hybrid review queue** capturing **75% of the max fraud count and 87% of the max fraud dollars** at a 1% review budget; showed analyst feedback becomes **9× more valuable** when only 25% of fraud is reported.
