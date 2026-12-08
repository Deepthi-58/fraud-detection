# Day 9 Notes: Graph features and fraud rings

## What I built
- `src/graph.py`: past-only graph features. Customers (`uid`) are linked through three things they can share:
  - **device fingerprint**: DeviceInfo + id_30 (OS) + id_31 (browser) + id_33 (screen)
  - **email + address**: P_emaildomain + addr1
  - **card details**: card1, card2, card3, card5, card4, card6
- **Structure features** (no labels): how many *other* customers used this device / email+address / card before (`*_uids_before`), and the size of the customer's ring (`ring_uids`).
- **Label features** ("guilt by association"): frauds already **known** on the device / email+address / card / the customer itself / the ring, plus smoothed rates `(frauds + 0.035×20) / (labelled + 20)`.
- **Leakage rule:** a fraud at time t′ only counts after its chargeback, at t′ + 14 days, and only for payments strictly after that. Implemented with Day 2's `searchsorted` trick placed at the label **arrival** time. Tested: changing a later label never changes an earlier feature.
- **Rings over time** with **union-find**: at each payment, first read the ring (the features), then link. A label arrival adds 1 known fraud to the ring.
- 6 new tests → **36 passed**.

## Lesson 1: my first ring version created a giant blob ⚠️
The first run linked rings through all three entities with a hub cap of 20 customers per value. Result: **one ring held 74,511 customers (34% of everyone)**.
- Why: card details are shared by a median of **126** customers and email+address by **837**. Even with a cap per value, customers chained card → customer → other card → ... until almost everyone was connected.
- Fix: (1) rings link **only through the device fingerprint** (the most specific entity), (2) **max_ring = 50**, so two rings are never merged above 50 customers, and (3) the hub cap stays.
- After the fix: median ring size 1, 99th percentile 32, **largest 50 customers (0.0% of all customers)**.
- **Interview point:** "Naive connected components on weak links produce one giant component. You have to pick specific link types and cap growth." That's a real-world graph lesson.

## Sanity check (training period, days 1–100)
| Feature value | Payments | Fraud rate |
|---|---|---|
| Device used by 0 other customers before | 6,203 | 3.9% |
| ... by 1 | 4,489 | 7.2% |
| ... by 2–4 | 6,976 | 9.0% |
| ... by 5–19 | 13,809 | **9.4%** |
| ... by 20+ | 50,328 | 5.1% |
| Ring has **0** known frauds | 345,567 | 2.8% |
| Ring has **1** known fraud | 2,072 | **22.4%** |
| Ring has **2–4** | 1,920 | **29.1%** |
| Ring has **5+** | 4,157 | **29.4%** |
| Customer has **0** known frauds | 350,788 | 2.9% |
| Customer has **1+** known frauds | 2,928 | **61.5%** |

**What it means:**
- **Guilt by association works:** if the customer's ring already has a known fraud, the next payment is fraud **22–29%** of the time, **8–10× the 2.8% baseline**. This uses only information the bank had at that moment.
- **Repeat fraud on the same account is the strongest signal:** 61.5% vs 2.9% (21×).
- **Device sharing has a sweet spot:** shared by 2–19 customers = 9–9.4% fraud. Shared by 20+ = only 5.1%, because those are just common device setups (popular phone + browser + screen). That's why hub caps make sense.

## The static comparison (test days 141–182, same split and LightGBM as Day 5)
| Model | Features | PR-AUC | Precision @1% | Recall @1% | Money @1% | Recall @5% | Money @5% |
|---|---|---|---|---|---|---|---|
| A: Day 5 | 75 | 0.484 | 83.7% | 24.4% | 14.3% | 53.7% | 48.2% |
| B: + structure | 79 | 0.474 | 83.4% | 24.3% | 14.9% | 53.1% | 47.9% |
| **C: + known-fraud links (14-day delay)** | 89 | **0.643** | **92.6%** | **27.0%** | **20.1%** | **66.7%** | **58.3%** |
| E: C without the customer's own history | 87 | 0.631 | 91.2% | 26.6% | 20.5% | 66.2% | 58.5% |
| D: C with instant labels (unrealistic) | 89 | 0.848 | 98.9% | 28.8% | 26.2% | 84.6% | 78.4% |

### What it means
1. **The honest gain (C vs A): PR-AUC 0.48 → 0.64 (+33%).** In the top-1% queue, precision goes from 84% to **93%**, and fraud dollars caught go from 14% to **20%** (+40%). With a 5% budget, recall goes from 54% to **67%**.
2. **Sharing alone doesn't help (B ≈ A, even slightly worse).** Knowing *that* a device is shared isn't enough; knowing that *fraud* happened on it is what matters. The value is in the **labels flowing through the graph**.
3. **The network carries most of the gain (E vs C).** Without the customer's own fraud history, PR-AUC is still **0.631**, so the customer's own history adds only +0.012 on top. ⚠️ Honest caveat: the "card details" entity is close to the customer's own card, so part of what E captures is still "this card had fraud", just through a broader key. The model shifts to `card_fraud_rate` and `email_addr_fraud_rate` when `uid_fraud_*` is removed.
4. **The label-delay illusion (D vs C): +0.20 PR-AUC that would never happen in production.** If you forget that chargebacks take ~2 weeks, offline PR-AUC looks like 0.85 instead of 0.64. This is the biggest leakage trap in fraud ML, and my code + tests avoid it.
5. ⚠️ **Dataset caveat:** Vesta (who made the data) explained on Kaggle that once a chargeback is reported, later payments linked to the same account, email or address are also labelled fraud. So part of the gain from "known fraud on the same customer/card/email" reflects **how the dataset was labelled**. In a real bank, that card would usually be blocked after a chargeback. I state this openly instead of overselling the +33%.

## Which graph features matter (SHAP, model C, 20k-row test sample)
| Feature | Rank of 89 |
|---|---|
| `uid_fraud_rate` | **1** (by far: mean |SHAP| 0.88 vs 0.26 for #2) |
| `card_fraud_rate` | 14 |
| `card_fraud_known` | 17 |
| `email_addr_fraud_rate` | 19 |
| `email_addr_fraud_known` | 24 |
| `email_addr_uids_before` | 27 |
| `card_uids_before`, `device_uids_before`, `uid_fraud_known`, `ring_fraud_per_uid` | 47–50 |
| `device_fraud_known`, `device_fraud_rate`, `ring_fraud_known`, `ring_uids` | 56–83 |

- **Rates beat counts:** the smoothed rate is more informative than the raw count (`uid_fraud_rate` #1 vs `uid_fraud_known` #49), because 1 fraud out of 2 payments means more than 1 out of 200.
- **Ring and device features rank low** once the card/email/customer rates are in. Only ~20% of payments have device data, so device-based rings can only help that 20%.
- SHAP on a 20k random sample gives practically the same ranking as all 118k rows, and takes ~1 minute instead of 10+. **Lesson: sample for global explanations.**

## Top alerts in plain English
Of the 10 riskiest test payments (scores 0.994–0.996, **all 10 really fraud**):
- 5 are explained first by **"customer's known fraud rate 26–54%"**: repeat fraud on an account with known chargebacks.
- 5 are explained by Vesta's **C features** (C1, C11, C12, C14: counts like "how many addresses linked to this card"), with **no known fraud history at all**. The model still finds brand-new fraud, not just repeat offenders.
- Two of the top alerts sit in **device rings of 50 customers with ~60 known frauds**.

## Fraud rings found (final rings, analysis only)
| Ring size | Rings | Payments | Frauds | Fraud rate | Share of all fraud |
|---|---|---|---|---|---|
| 1 (alone) | 198,749 | 516,674 | 14,873 | 2.9% | 72.0% |
| 2–4 | 1,358 | 10,171 | 753 | **7.4%** | 3.6% |
| 5–19 | 486 | 11,415 | 932 | **8.2%** | 4.5% |
| 20+ | 283 | 52,280 | 4,105 | **7.9%** | 19.9% |

- Customers in device rings (12.5% of payments) commit **28% of all fraud**, at **2.6–2.8× the fraud rate** of customers on their own.
- The top rings: 50 customers with **182 frauds out of 607 payments (30%)**, 50 with 170/518 (33%), 50 with 133/444 (30%). That's **~10× the baseline fraud rate**.
- ⚠️ The top 10 rings all hit the **50-customer cap**, so some are probably common device setups that grew until they were stopped, not one fraudster each. A real investigation would add more specific links (IP, exact device ID), which this dataset doesn't have.
- `ring_id_final` uses future links, so it's **analysis only**, never a model feature (a test checks this).

## Resume-ready findings
- Built **leakage-safe graph features** (shared devices, cards and email/addresses; union-find fraud rings over time) where fraud labels only propagate after a **14-day chargeback delay**, enforced by unit tests. Raised test **PR-AUC from 0.48 to 0.64 (+33%)** and top-1% precision from **84% to 93%**.
- Showed that ignoring label delay would inflate offline PR-AUC to **0.85**, a **+0.20 illusion** that wouldn't survive production.
- Identified device-linked rings holding **28% of fraud on 12.5% of payments**; customers whose ring already had a known fraud were fraudulent **22–29%** of the time vs **2.8%** baseline.

## Interview questions (answers)
1. **Why graph features?** Fraudsters reuse devices, cards and emails across identities. Per-customer features can't see that. Graph label features raised PR-AUC 0.48 → 0.64; structure alone (who shares what) added nothing. The value is in labels flowing through the graph.
2. **How did you avoid leakage?** A fraud only counts after t′ + 14 days; searchsorted on label-arrival times; a test proves later labels can't change earlier features. Without the delay, offline PR-AUC would look like 0.85: a +0.20 illusion.
3. **How did you build rings over time?** Union-find over payment and label-arrival events in time order: read features, then link. Seconds for 590k payments.
4. **What went wrong first?** One giant component with 34% of customers, from chaining weak links (card details shared by a median of 126 customers). Fixed with specific links only (device fingerprint), a hub cap, and a max ring size of 50.
5. **Is the gain real?** Partly dataset-specific: Vesta labels later linked payments of a charged-back account as fraud, so "known fraud on this customer/card" is especially strong here. Even without the customer's own history (model E) PR-AUC is 0.63, but the card entity overlaps with the customer, so I present the result with that caveat.
6. **Why smoothed rates?** 1 fraud out of 1 payment isn't 100% risk; smoothing towards the 3.5% base rate makes small samples sensible. Rates ranked far above raw counts in SHAP.
