# Day 3 – Velocity features (past-only) + leakage tests
Date: 6 Dec 2026

---

## 1. The idea

**Velocity / history features** describe how a card has been behaving *recently*. Stolen cards are typically used **fast** (many payments close together) and **differently** (amounts unlike the owner's usual ones). Day 2 showed that the raw amount alone is weak, so today's features compare each payment to **that card's own history**.

### Pseudo card ID
The real customer/card ID is hidden in IEEE-CIS, so I approximate it:
`card_id = card1 _ card2 _ card3 _ card5 _ addr1` (missing values → -1)
- 42,946 different card_ids in 590k payments.
- It is an **approximation**: some IDs mix several real customers (see section 4).

### The golden rule (leakage)
A payment's features may only use payments from **strictly before** it, never itself and never the future. Otherwise the model sees information it would not have in production → great test score, fails in real life.

---

## 2. Code: `src/features.py`

| Function | What it does |
|---|---|
| `add_basic_features` | hour, day of week, log amount, cents (only looks at the payment itself) |
| `add_card_id` | builds the pseudo card ID |
| `add_velocity_features` | history features per card |
| `count_in_window` | counts a card's payments in [t − window, t), excluding time t |
| `build_features` | runs all of the above in order |

### Features created (11 new columns, 436 → 447)
| Feature | Meaning | How it's computed |
|---|---|---|
| hour, dow | hour of day, day of week | from TransactionDT |
| log_amt | log(1 + amount) | shrinks huge amounts |
| cents | 49.99 → 0.99 | `round(amt*100) % 100 / 100` |
| card_id | pseudo card ID | text key |
| card_n_before | number of this card's earlier payments | `groupby(card).cumcount()` |
| secs_since_prev | seconds since this card's previous payment | `TransactionDT − shift(1)` within card |
| card_mean_amt_before | average of this card's earlier amounts | (running sum − current) / count before |
| amt_vs_card_mean | this amount ÷ that average | 4.0 = 4× bigger than usual |
| n_last_1h, n_last_24h | card's payments in the last 1 h / 24 h | `count_in_window` |

### Key pandas tools learned
- `cumcount()`: numbers rows within each group 0, 1, 2… → "how many before me"
- `shift(1)`: the previous row in the same group → "previous payment" without using the current one
- `np.searchsorted`: fast counting in sorted time windows
- Bug I avoided: my first version used pandas `rolling(...)` and the results were wrongly aligned to rows. The **hand-checked test caught it**. Lesson: tests catch silent data bugs.

---

## 3. Tests: `tests/test_features.py` (6/6 passing in total)

1. **test_hand_checked_values**: 5 tiny payments with answers worked out by hand (e.g. at 10 min card A has 1 payment in the last hour; at 30 h it has 0 in the last 24 h).
2. **test_no_future_leakage** ⭐: build features on all payments, then again with later payments deleted. Earlier payments' features must be **identical**. If the future leaked in, they would change.
3. **test_current_payment_not_counted**: a card's first payment sees zero history.

---

## 4. Results on the real data

Built in **9.6 seconds**, shape **(590,540, 447)**.

### Why I built features BEFORE splitting
The features only look backwards in time (proven by the leakage test). The first payments of the validation period *should* see their card's history from the training period, like in real life. Splitting first would make every card "start fresh" on day 101, which is wrong.

### Checking one card by eye
Busiest card: `15885_545_185_138_-1`
- `card_n_before` goes 0, 1, 2…; `secs_since_prev` = gap between consecutive TransactionDT values; first row NaN ✅
- Its first 10 payments happen within ~40 minutes (9 in the last hour by the 10th) and **none are fraud**.
- `addr1 = -1` (missing address) → this "card" is probably **many customers lumped together** (or a merchant-like pattern), not one person. This shows the pseudo-ID's limits; Day 4 improves it.

### Do the features separate fraud? (train only, overall fraud rate 3.4%)

**secs_since_prev: the strongest signal**
| Gap since previous payment | Fraud rate | Count |
|---|---|---|
| < 1 min | **9.7%** | 6,619 |
| 1 min – 1 h | 4.8% | 82,008 |
| 1 h – 1 day | 3.3% | 118,465 |
| > 1 day | 2.3% | 111,784 |
→ Rapid-fire payments are **~4× riskier** than payments more than a day apart. Classic velocity.

**n_last_24h**
| Payments in last 24 h | Fraud rate |
|---|---|
| 0 | 2.4% |
| 1–2 | 3.6% |
| 3–9 | **4.6%** |
| 10+ | 4.3% |
→ Busier cards are ~2× riskier.

**amt_vs_card_mean**
| Amount vs card's usual | Fraud rate |
|---|---|
| < 0.5× | 2.75% |
| 0.5–1.5× | 3.7% |
| 1.5–3× | **4.4%** |
| > 3× | 3.7% |
→ Signal is moderate and **not a straight line** (risk peaks at 1.5–3× then drops). Tree models like LightGBM handle such non-linear patterns automatically; Logistic Regression can't.

**card_n_before: surprising result**
| Earlier payments | Fraud rate |
|---|---|
| 0 (new) | 2.4% |
| 1–4 | 2.6% |
| 5–19 | 2.9% |
| 20–99 | 3.6% |
| 100+ | **4.3%** |
→ I expected new cards to be riskier, but the data says the opposite. Two likely reasons:
1. Busy pseudo-IDs are often groups of many customers (e.g. missing address), which behave differently from single cards.
2. In IEEE-CIS, once an account is reported as fraud, its **later** payments are also labelled fraud, so cards with long histories accumulate fraud labels.
→ Lesson: **check intuition against data**. Report surprises honestly in the README.

### Overall takeaway
Every feature carries some signal, but none decides alone. The model's job is to **combine** them (e.g. "fast + unusual amount + product C + credit card").

---

## 5. Interview questions I can now answer
1. **What are velocity features and why do they work for fraud?**
   Counts and gaps of a card's recent activity. Stolen cards are used quickly: payments < 1 min after the previous one were 9.7% fraud vs 2.3% after > 1 day.
2. **How did you prevent leakage in rolling features?**
   Every window is [t − w, t), excluding the current payment, and a unit test rebuilds features with future rows deleted and asserts the past features don't change.
3. **Why compute features before the train/valid split?**
   They only look backwards, and validation payments need their card's training-period history, like in production.
4. **Did anything in the data surprise you?**
   Cards with long histories were riskier, not new ones, because the pseudo card ID merges customers and fraud labels propagate to an account's later payments.
5. **The real customer ID was hidden. What did you do?**
   Built an approximate card ID from card and address fields, documented it as an approximation, and inspected the busiest IDs to understand its limits.

---

## 6. Next (Day 4)
- [ ] Improve the card ID (add the account's start-day trick and email domain)
- [ ] More history features: distinct emails/devices seen per card, amount std
- [ ] Frequency encoding for high-cardinality columns
- [ ] Choose the final feature list for the models
