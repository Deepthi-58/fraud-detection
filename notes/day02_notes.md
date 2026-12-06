# Day 2 – Reusable split, tests, and key-column EDA
Date: 6 Dec 2026

---

## 1. Moved the time split into `src/split.py`

### Why
- Notebook code is hard to reuse. The simulator (Week 2), the API (Week 4) and the tests all need the **same** split, so it lives in one file and gets imported everywhere.
- Fixed Day 1's issue: days 101 and 141 were in two splits because I cut by row count. Now the cut snaps to the **start of a day**, so each day belongs to exactly one split.

### Files
- `src/__init__.py` (empty): makes `src` an importable package.
- `src/split.py`: `time_split(df, train_frac=0.6, valid_frac=0.2)`.

### Result
| Split | Rows | Days | Fraud rate |
|---|---|---|---|
| Train | 353,716 | 1–100 | 3.38% |
| Validation | 118,290 | 101–140 | 3.90% |
| Test | 118,534 | 141–182 | 3.44% |

No overlapping days ✅

### Using it from a notebook
```python
import sys; sys.path.append("..")   # notebooks/ is one level below src/
from src.split import time_split
```

---

## 2. First unit tests (`tests/test_split.py`)

### What a test is
A small piece of code that **proves** my code does what I claim. Data bugs in ML are silent (the model still trains, just on wrong data), so tests matter even more than in normal software.

### The 3 tests (on a tiny fake dataset of 10 days × 5 payments)
1. `test_no_rows_lost`: train + valid + test = all rows
2. `test_each_day_in_one_split_only`: no day appears in two splits
3. `test_past_before_future`: every train day < every valid day < every test day

**Why fake data:** tiny, fast, and I know the right answer in advance.

Run with: `python -m pytest -v` → **3 passed** ✅

### Problem I hit
`INTERNALERROR ... AttributeError: 'NodeId' object has no attribute '_str_cache'`
- The traceback only showed pytest's own files, none of mine, so it was a **tool/version bug, not my code**.
- Fix: `pip install "pytest==8.3.5"` (a known-good version).
- Lesson: pin versions → `pip freeze > requirements.txt`. Anyone can rebuild my setup with `pip install -r requirements.txt`.

---

## 3. Key-column EDA (train only!)

**Rule:** I only explore the **train** split. Looking at valid/test while making design decisions lets the "future" influence my choices, which is a subtle form of leakage.

Overall train fraud rate = **3.4%**. I look for groups far above it **and** with enough payments to be trustworthy.

### Missing values
| Column | Missing | Note |
|---|---|---|
| P_emaildomain | 16% | Treat "missing" as its own category |
| DeviceType | 73% | Matches the ~24% of payments with identity data |
| card4, card6 | 0.2% | Negligible |

### Product category (`ProductCD`)
| Product | Fraud rate | Count |
|---|---|---|
| **C** | **10.7%** | 41k |
| S | 6.0% | 6k |
| H | 4.3% | 27k |
| R | 3.2% | 28k |
| W | 2.1% | 252k (most payments) |

→ Product C is **3× riskier** than average. Very strong signal.

### Card type (`card6`) and network (`card4`)
- **Credit 6.3% vs debit 2.3%** → credit is ~2.7× riskier (stolen credit card numbers are the classic fraud).
- Discover 6.2% (smaller group of 4k), Visa/Mastercard ~3.3–3.6%.
- "charge card" (12 rows) and "debit or credit" (23 rows) show 0%, but **too few rows to mean anything**. Small groups give unreliable rates.

### Device (`DeviceType`)
- Mobile 9.1%, desktop 5.4%. Both above 3.4% because device info only exists when identity data exists (Day 1 insight: identity present → 7.8% fraud).

### Amount (`TransactionAmt`)
| | Mean | 25% | Median | 75% | Max |
|---|---|---|---|---|---|
| Normal | 134 | 44 | 70 | 125 | 31,937 |
| Fraud | 140 | 35 | 77 | 170 | 4,191 |

- **Averages are almost the same**, so the raw amount alone is a weak signal.
- Fraud is more spread out: more very small payments (often "test" charges to check a stolen card works) and more mid-large ones, but no huge ones.
- **Key idea:** what matters is whether the amount is unusual **for this card**, not the amount itself. $500 is normal for one customer and very suspicious for another. → This motivates the **per-card aggregate features** (Day 3).

### Email domain (`P_emaildomain`, domains with >1000 payments)
| Domain | Fraud rate |
|---|---|
| outlook.com | 8.5% |
| hotmail.com | 5.2% |
| gmail.com | 4.2% |
| yahoo.com | 2.3% |
| aol.com | 2.2% |

→ Free, easy-to-create email accounts (outlook/hotmail) are riskier. Domain is useful. Rare domains will be handled with **frequency encoding** (replace the domain by how often it appears).

---

## 4. Feature ideas this gives me
1. Keep categoricals as features: ProductCD, card4, card6, DeviceType, P_emaildomain (with "missing" as its own value).
2. `has_identity` flag (Day 1).
3. Amount features: log(amount), cents part of the amount.
4. **Amount relative to the card's own history** (Day 3).
5. **Velocity features**: how many payments this card made in the last 1h / 24h, time since its previous payment (Day 3).
6. Frequency encoding for high-cardinality columns like email domain.

---

## 5. Interview questions I can now answer
1. **Why did you put the split in a module with tests?**
   The same split is reused by training, the simulator and the API; tests prove there's no day overlap and no future data in training.
2. **Is transaction amount a good fraud predictor?**
   On its own, weakly: mean fraud and normal amounts are nearly identical. It becomes useful relative to the card's own spending history.
3. **What was the riskiest segment you found?**
   Product C (10.7% fraud, 3× average) and credit cards (6.3% vs 2.3% for debit).
4. **Why didn't you trust the 0% fraud rate for "charge card"?**
   Only 12 payments. Rates from tiny groups are noise.

---

## 6. Next (Day 3)
- [ ] Build a pseudo card ID from card1, card2, addr1 (an approximation; the real customer ID is hidden)
- [ ] Velocity features using **past data only**
- [ ] A test that proves no feature uses the current or future payments
