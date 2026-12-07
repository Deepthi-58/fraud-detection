# Day 4 Guide – Better customer ID, more history features, model-ready data
Time: ~3 hours · Files: `features.py` (updated), `test_features_day4.py`, `model_data.py`, `test_model_data.py`

All code below was tested on my side: 12/12 tests pass, and the full feature build runs on 590k rows in ~10 seconds.

---

## PART A – Understand the ideas (read first, ~20 min)

### Idea 1: a sharper customer ID (`uid`)
Yesterday your busiest "card" had a missing address and made 10 payments in 40 minutes. It was really **many people lumped together**, because `card_id` only uses card and address fields.

The dataset has a hidden column **D1 = "days since this card/account started"**. That number grows by 1 every day for the same account. So:

```
start_day = day − D1
```

stays **the same for every payment of one account**, like a birthday. Two different people who share `card1` and `addr1` almost always opened their accounts on different days, so adding the start day splits them apart:

```
uid = card1 _ addr1 _ start_day      e.g. "13926_315_-12"
```

This trick was one of the most important discoveries in the original Kaggle competition. In your README, say that it's an approximation.

### Idea 2: more history features for the uid (past payments only)
| Feature | Meaning |
|---|---|
| `uid_n_before` | how many earlier payments this customer made |
| `uid_secs_since_prev` | seconds since this customer's previous payment |
| `uid_n_last_24h` | customer's payments in the last 24 h |
| `uid_mean_amt_before` | customer's average earlier amount |
| `uid_std_amt_before` | how much the customer's amounts usually **vary** (std = standard deviation) |
| `uid_amt_vs_mean` | this amount ÷ customer's average |

**Why std matters:** $500 is unusual for someone who always pays $20 ± $5, but normal for someone who pays $50–$1000. The mean alone can't tell the difference; mean + std can.

**How std is computed without the current payment:**
```
variance = (sum of earlier amounts²) / n − (mean of earlier amounts)²
std = √variance
```
Both sums are "running sum minus the current payment", exactly like yesterday's mean.

### Idea 3: "has this customer ever used this before?"
| Feature | Meaning |
|---|---|
| `uid_email_distinct_before` | how many **different** email domains this customer used before |
| `uid_email_is_new` | 1 if this payment uses an email domain the customer **never used before** |
| `uid_device_distinct_before` | how many different devices before |
| `uid_device_is_new` | 1 if this is a never-seen device for this customer |

**Why:** a fraudster who steals a card uses **their own** phone and email. So "a known customer suddenly appears with a new device and a new email" is a classic fraud pattern.

**How it's computed:** in time order, mark each (customer, email) pair the first time it appears. A running count of those marks, minus the current one, gives "distinct before".

### Idea 4: making the data model-ready (`model_data.py`)
Models need a table of numbers (X) and the answers (y = isFraud). Three kinds of columns:

1. **Numbers** (amount, C1–C14, D1–D15, dist, all engineered features). Kept as numbers. LightGBM handles missing values (NaN) by itself.
2. **Low-cardinality text** (ProductCD, card4, card6, DeviceType, M1–M9). These have only a few possible values, so they become LightGBM **categories**.
3. **High-cardinality columns** (card1, addr1, emails, DeviceInfo). These have thousands of values, so we use **frequency encoding**: replace each value by *how common it is in train*. E.g. gmail.com → 0.38, a rare domain → 0.0001. Rare values are often riskier.

**Two rules you must be able to explain:**
- **Encoders are fitted on TRAIN only.** Frequencies and the list of categories come from training data. A value that first appears in valid/test gets frequency 0 / "missing", exactly as it would in production, where you can't know the future.
- **No ID or time columns as features** (`TransactionID`, `TransactionDT`, `day`). They say *when* a payment happened, not *what it looks like*. The model would learn "later days = more fraud", which doesn't hold in the future.

**Why we skip the 339 V columns for now:** they're anonymised, highly redundant (many are near-copies of each other), and they'd make the simulator in Week 2 slow on a laptop. We start with ~75 understandable features. Checking whether V columns add value can be a stretch experiment later.

---

## PART B – Put the files in place (~10 min)

1. Download the 4 files from the thread.
2. **Replace** `src\features.py` with the new `features.py`. (It contains all of Day 3, unchanged, plus the Day 4 functions at the bottom.)
3. Put `model_data.py` in `src\`.
4. Put `test_features_day4.py` and `test_model_data.py` in `tests\`.
5. Check:
```
cd %USERPROFILE%\fraud-detection
dir src tests
```
**Expected:**
- `src`: `__init__.py`, `features.py`, `model_data.py`, `split.py`
- `tests`: `test_features.py`, `test_features_day4.py`, `test_model_data.py`, `test_split.py`

---

## PART C – Read the code (~30 min)

Open each file in Jupyter and read it slowly.

**`features.py`, bottom section "Day 4":**
- `add_uid`: find `start_day = (df["day"] - df["D1"])`. That's the "birthday" trick.
- `add_uid_features`: compare it with yesterday's `add_velocity_features`. Same ideas (`cumcount`, `shift(1)`, running sums), plus `prev_sq` for the std.
- `add_distinct_before`: `duplicated()` marks a (customer, value) pair that was seen before, so `~duplicated()` means "first time". Then a running count.
- `build_features`: now calls the Day 4 functions too. `if "D1" in df.columns` lets Day 3's tiny test data (which has no D1) still work.

**`model_data.py`:**
- The four lists at the top (`CATEGORICAL`, `FREQ_ENCODE`, `RAW_NUMERIC`, `ENGINEERED`) **are your final feature list**. Read them.
- `fit_frequency_maps` (learns from train) and `apply_frequency_maps` (uses what was learned).
- `to_category`: values never seen in train become missing.
- `prepare(train, valid, test)`: the one function you'll call on Day 5.

**The tests:** open `test_features_day4.py`. The fake data has **two people who share the same card1 and address** but opened accounts on different days. The test checks that `uid` separates them, and that "hotmail.com" is flagged as a new email for person X.

---

## PART D – Run the tests (~5 min)

In your second Command Prompt (with `.venv` active):
```
python -m pytest -v
```
**Expected: 12 passed**
- 3 split tests
- 3 Day 3 feature tests
- 4 Day 4 feature tests
- 2 model-data tests

If anything fails, paste the output here.

---

## PART E – Rebuild the features on real data (`02_features` notebook, ~30 min)

### Step 1: restart the kernel (important!)
Python remembers the **old** `features.py` until you restart. In the `02_features` tab: **Kernel → Restart Kernel…** → Restart.

### Step 2: re-run Cell 1 (imports + load) and Cell 2 (build)
Just click into each cell and press Shift+Enter.
**Expected:** built in about 15–40 s, shape **(590540, 458)**. That's 447 from yesterday plus 11 new: `uid` + 10 uid features.

### Step 3: new cell, compare the IDs
```python
print("card_ids:", feats["card_id"].nunique())
print("uids:    ", feats["uid"].nunique())

# yesterday's busiest card: how many uids is it really?
busy = "15885_545_185_138_-1"
print("uids inside the busiest card_id:", feats.loc[feats.card_id == busy, "uid"].nunique())
```
**What you're checking:** there should be **many more uids than card_ids**, and yesterday's busy "card" should split into several uids. This confirms the lumping problem and the fix.

### Step 4: new cell, look at one customer's history
```python
cols = ["TransactionDT", "TransactionAmt", "P_emaildomain", "DeviceInfo",
        "uid_n_before", "uid_mean_amt_before", "uid_std_amt_before",
        "uid_email_distinct_before", "uid_email_is_new", "uid_device_is_new", "isFraud"]
some_uid = feats.loc[feats.uid_n_before == 10, "uid"].iloc[0]
feats.loc[feats.uid == some_uid, cols].head(12)
```
**Check by hand:**
- `uid_n_before` goes 0, 1, 2…
- `uid_email_is_new` is 1 only on a row where the email is different from all the rows above it
- The first row has NaN mean/std

### Step 5: new cell, do the new features separate fraud? (train only)
```python
train, valid, test = time_split(feats)

def fraud_by_bucket(col, bins, labels):   # same helper as yesterday (the restart erased it)
    b = pd.cut(train[col], bins=bins, labels=labels, right=False)
    out = train.groupby(b, observed=False)["isFraud"].agg(["mean", "count"])
    out["mean"] = out["mean"].round(4)
    print(f"\n=== {col} ===\n", out)

for col in ["uid_email_is_new", "uid_device_is_new"]:
    print(f"\n=== {col} ===")
    print(train.groupby(col)["isFraud"].agg(["mean", "count"]).round(4))

fraud_by_bucket("uid_n_before", [0, 1, 5, 20, np.inf], ["0 (new)", "1-4", "5-19", "20+"])
fraud_by_bucket("uid_email_distinct_before", [0, 1, 2, 3, np.inf], ["0", "1", "2", "3+"])
```
**How to read it:** compare each group's `mean` with 3.4%. Pay special attention to `uid_n_before`: yesterday new *card_ids* were **safer** (2.4%). Does that change now that the ID is sharper?

### Step 6: save
```python
feats.to_parquet("../data/features.parquet")
print("saved")
```
This overwrites yesterday's file with the richer version.

---

## PART F – Check the model-ready data (~15 min)

New cell in `02_features`:
```python
from src.model_data import prepare

X_tr, X_va, X_te, y_tr, y_va, y_te = prepare(train, valid, test)
print("X_train:", X_tr.shape, " X_valid:", X_va.shape, " X_test:", X_te.shape)
print("fraud share train/valid/test:", y_tr.mean().round(4), y_va.mean().round(4), y_te.mean().round(4))
print(X_tr.dtypes.value_counts())

# safety check: no ID/time columns sneaked in
for bad in ["TransactionID", "TransactionDT", "day", "isFraud", "card_id", "uid"]:
    assert bad not in X_tr.columns, bad
print("no ID/time/label columns ✅")
print(list(X_tr.columns))
```
**Expected:**
- About **75 columns**: ~62 float32 numbers and 13 categories.
- Fraud shares 0.0338 / 0.0390 / 0.0344 (same as before).
- The ✅ line. If an assert fails, it means a forbidden column got in. Tell me.

**Why the safety check:** `isFraud` inside X would be the ultimate leakage, since the model would just read the answer. Always assert it.

---

## PART G – Save your work (~5 min)
**File → Save**, then:
```
git add .
git commit -m "Day 4: uid features, distinct-before features, model-ready data"
git push
```

---

## Send me
1. The pytest result
2. Output of Part E Steps 2, 3 and 5
3. Output of Part F

I'll explain the results and write your Day 4 notes, then you start Day 5.

---

## Interview questions Day 4 prepares you for
1. **The customer ID was hidden. How did you identify customers?**
   card1 + addr1 + account start day (day − D1). The start day is constant per account, so it separates people who share card and address fields.
2. **What's frequency encoding and why use it?**
   Replacing a high-cardinality value by how often it occurs in train. It's compact (one column instead of thousands) and rare values are often riskier.
3. **How do you avoid leakage when encoding?**
   Fit encoders on train only; values first seen later get 0/missing, like in production.
4. **Why didn't you use TransactionDT as a feature?**
   It says when, not what; the model would learn time trends that don't carry into the future.
5. **Why did you drop the V columns?**
   339 anonymised, highly redundant columns that are hard to explain and slow for the simulator; started with ~75 interpretable features.
