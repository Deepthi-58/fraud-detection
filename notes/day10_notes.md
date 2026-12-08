# Day 10 Notes: Graph features inside the production simulator

## What I built
- `GraphLabelState` in `src/simulator.py`: keeps **known-fraud counters** per card details, device, email+address and customer, updated **day by day** with the labels the fraud team actually received:
  - reviewed by an analyst → known the same day (usable from the next day)
  - missed and reported → known as fraud after the chargeback delay
  - missed and **never reported** → after the delay it looks like a **good** payment
- How: a "mailbox" per arrival day. At the start of each day, earlier mailboxes are opened and added to the counters with `np.add.at`; today's 8 features are a look-up.
- The 4 label-free structure features from Day 9 are reused as they are. The ring label features were left out (ranked 50th and 76th of 89 on Day 9; rebuilding rings live would be much more code).
- `run_simulation(..., graph=True)`, `make_configs_day10()`: 8 settings × with/without graph. The 24 "without graph" runs were reused from Days 7–8 (old runs reproduce exactly with the new code). 4 new tests → **40 passed**.
- 24 new runs took **77 minutes** (a graph run is only ~10–15% slower).

## Result 1: graph features in real operations (base: D = 14, K = 1%, weekly retraining with feedback)
| | Fraud caught | Fraud $ caught | Daily PR-AUC |
|---|---|---|---|
| Without graph | 23.12% | 16.02% | 0.54 |
| **With graph** | **25.67%** (± 0.08) | **21.16%** | **0.66** |
| Gain | **+2.55 pts (+11%)** | **+5.14 pts (+32%)** | +0.12 |

- The gain is **~30× the seed spread** (0.08), so it's real, not noise.
- It holds up in operation: Day 9's static test gave +0.16 PR-AUC; with real label timing, analyst budgets and retraining it's **+0.12**.
- Context: with ~3.5% fraud, a 1% budget can catch at most ~28% of fraud. Going from 23.1% to 25.7% closes **more than half the remaining gap** to that ceiling.
- The dollar gain is bigger than the count gain: known-fraud links help find **larger** frauds that a probability queue used to rank lower.

## Result 2: live graph labels partly replace retraining ⭐
| | Fraud caught | Fraud $ caught | Daily PR-AUC |
|---|---|---|---|
| Never retrained, no graph | 22.34% | 14.70% | 0.48 |
| Retrained weekly, no graph | 23.12% | 16.02% | 0.54 |
| **Never retrained, WITH graph** | **24.65%** | **20.00%** | **0.62** |
| Retrained weekly, with graph | 25.67% | 21.16% | 0.66 |

- A model that is **never retrained** but gets **fresh known-fraud labels through its graph features** beats a model **retrained every week** without them (24.65% vs 23.12% of frauds, 20.0% vs 16.0% of fraud $).
- **Why:** retraining updates the model's *rules* once a week. Graph features update the model's *inputs* every day ("this card just got a confirmed fraud"). New fraud patterns mostly show up as new cards/devices/emails with fraud on them, and the graph carries that news immediately.
- Retraining still adds +1.0 pt on top, so you want both.
- **Interview line:** "Live label features are a form of continuous learning without retraining."

## Result 3: analyst feedback becomes more valuable with graph features ⭐
Extra fraud caught thanks to analyst feedback (P3 − P2, points):
| | Without graph | With graph |
|---|---|---|
| 100% of missed fraud reported | +0.09 | **+0.31** (3.4×) |
| 25% reported | +0.79 | **+1.25** (1.6×) |

- Without graphs, an analyst's verdict only mattered at the next weekly retrain, and barely (Day 7).
- With graphs, a confirmed fraud **updates the card/device/email/customer counters the next day**, so related payments rise in the queue. **One confirmed fraud helps find the next one.** That's the feedback loop I predicted, now measured.
- Combined with Day 8: feedback matters most when reporting is incomplete **and** the model can use it immediately.

## Result 4: graph features need fast labels
| Chargeback delay | PR-AUC without → with graph | Fraud caught without → with | Gain |
|---|---|---|---|
| 7 days | 0.556 → **0.700** | 23.27 → 26.07 | **+2.80** |
| 14 days | 0.543 → 0.662 | 23.12 → 25.67 | +2.55 |
| 21 days | 0.533 → 0.640 | 23.04 → 25.34 | +2.30 |

- The graph gain **shrinks as labels get slower** (+2.80 → +2.30 points; PR-AUC gain +0.144 → +0.107). Graph label features live on *known* fraud, so they suffer more from delay than ordinary features.
- Fraud $ caught at 7 days with graph: **23.9%** vs 21.2% at 14 days.
- **Business takeaway:** with a graph model, **faster chargeback processing (or more analyst reviews) is worth more** than before. It's an argument for investing in label speed, not just in models.
- Consistent with Day 9: instant labels would inflate PR-AUC to 0.85 statically; here each week of delay costs ~0.02–0.04 PR-AUC.

## Result 5: the final system
| System | Fraud caught | Fraud $ caught | Daily PR-AUC |
|---|---|---|---|
| Day 7 start: probability queue, no graph | 23.12% | 16.02% | 0.54 |
| Probability queue + graph | **25.67%** | 21.16% | 0.66 |
| Hybrid queue, no graph (Day 8) | 17.41% | 33.27% | 0.54 |
| **Hybrid queue + graph (final)** | 19.02% | **39.26%** | **0.67** |
| (Day 7: pure expected-loss queue, no graph) | 9.80% | 38.11% | 0.55 |

- **The final system catches more fraud dollars (39.3%) than the pure money-ordered queue without graphs (38.1%), while catching nearly twice as many frauds (19.0% vs 9.8%).** Graph features push the whole count-vs-dollars trade-off outward.
- Versus the Day 7 starting point: fraud $ caught **16.0% → 39.3% (2.45×)** with the same 1% review budget, at the cost of fewer frauds by count (23.1% → 19.0%). If count matters more, the probability queue + graph gives 25.7% / 21.2%, **better than the start on both**.

## Over time (weekly chart)
- Weeks 0–3: all lines nearly identical, because few frauds are known yet to spread through the graph.
- From week 4 the graph lines pull ahead, and the gap is largest in **weeks 10–14** (recall ~0.32 vs ~0.25–0.28, up to **+6–7 points**). That's when Day 8 saw feature drift and the frozen model falling behind: the graph's daily labels **counter drift**.
- `graph_frozen` (red dashed) stays **above** `nograph_base` (blue) in almost every week after week 3, the visual proof of Result 2.

## A detail worth knowing
At 25% reporting with graph features, P3 (feedback) catches **more frauds** but **fewer fraud dollars** than P2 (18.6% vs 21.1%). Same pattern as Day 8: feedback comes from the top of a probability queue, where frauds are smaller, so the feedback loop reinforces small-amount fraud. With a hybrid queue, feedback would also come from large-amount reviews. That's a good "future work" point.

## Resume-ready findings
- Integrated **leakage-safe graph features into a day-by-day fraud operations simulator**, fed only by labels the team actually received (same-day analyst verdicts, delayed chargebacks, unreported fraud as false negatives). Fraud dollars caught at a 1% review budget went from **16.0% to 21.2% (+32%)** and model PR-AUC from **0.54 to 0.66**.
- Showed that **live graph labels partly replace retraining**: a never-retrained model with graph features beat a weekly-retrained model without them (24.7% vs 23.1% of frauds, 20.0% vs 16.0% of fraud $).
- Showed graph features make **analyst feedback 3.4× more valuable** and **label speed more valuable** (gain +2.8 pts at a 7-day delay vs +2.3 at 21 days).
- Final system (weekly retraining + analyst feedback + graph features + hybrid queue): **39% of fraud dollars caught with a 1% review budget, 2.45× the baseline**, while catching ~2× the frauds of a pure money-ordered queue.

## Interview questions (answers)
1. **How do label-based graph features behave in production?** They only see received labels. In the simulator they still added +2.6 points of fraud caught, +5.1 points of fraud $ and +0.12 PR-AUC, close to the static gain.
2. **How did you keep the simulator honest?** A mailbox per arrival day; counters updated at the start of each day; tests prove a label is only usable the day after it arrives and unreported fraud counts as good.
3. **Does analyst feedback matter more with graph features?** Yes: 3.4× at full reporting (+0.31 vs +0.09) and 1.6× at 25% reporting (+1.25 vs +0.79), because a confirmed fraud updates related entities the next day.
4. **Can graph features replace retraining?** Partly: a frozen graph model beat a weekly-retrained model without graphs. Retraining still adds +1 point, so use both.
5. **What's your final system and how good is it?** Weekly retraining + feedback + graph features + hybrid queue: 39% of fraud $ with 1% reviews (2.45× baseline), more dollars than a pure money queue while catching twice the frauds.
6. **What would you do next?** Ring label features in the simulator; feedback from a hybrid queue to avoid the small-amount bias; uncertainty-based exploration.
