# Day 1 – Setup, Data and First Look
*Fraud Detection Under Delayed Labels and Limited Analyst Capacity*
Date: 6 Dec 2026 · Time spent: ~2 hours

---

## 0. Project in one paragraph (for quick revision)

I am building a fraud detection system on the IEEE-CIS dataset (590k real card payments). Instead of stopping at "train a model, report a score", the project simulates how a fraud system behaves in production over 6 months: fraud labels (chargebacks) arrive weeks late, and analysts can only review about 1% of payments per day. I measure which retraining strategy keeps catching the most fraud. I also add graph features (shared devices, emails, addresses) to detect fraud rings, explain each alert with SHAP, and serve everything through an API and a dashboard.

---

## 1. My machine

| Part | Value | What it means for the project |
|---|---|---|
| CPU | Intel i5-1235U (10 cores) | LightGBM can use all cores; training is fine on CPU |
| RAM | 16 GB | Enough for the full dataset after shrinking to float32 (~1.1 GB) |
| GPU | Intel Iris Xe (integrated) | No CUDA GPU → no deep learning focus; LightGBM is CPU-based anyway |
| Disk | 477 GB, ~320 GB free | No problem |

---

## 2. Environment setup

### What I did
```
mkdir fraud-detection
cd fraud-detection
mkdir data notebooks src tests notes
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install pandas numpy pyarrow scikit-learn lightgbm shap matplotlib seaborn jupyter kaggle
python -c "import pandas, sklearn, lightgbm, shap; print('all good')"
```

### Why it matters
- **Folder structure** separates raw data (`data`), experiments (`notebooks`), reusable code (`src`), tests (`tests`) and documentation (`notes`). This is how real ML projects are organised, and it makes the repo easy to read for a recruiter.
- **Virtual environment (`.venv`)** = a private set of libraries just for this project. Prevents version clashes with other projects and makes the project reproducible.
- Must re-activate it every new terminal: `.venv\Scripts\activate` → prompt shows `(.venv)`.

### Libraries and their job
| Library | Job |
|---|---|
| pandas, numpy | Tables and numeric arrays |
| pyarrow | Fast Parquet file format |
| scikit-learn | Logistic Regression, Isolation Forest, calibration, metrics |
| lightgbm | Main model (gradient boosted trees) |
| shap | Explains why the model flagged a payment |
| matplotlib, seaborn | Plots |
| jupyter | Notebooks for exploring |
| kaggle | Downloading the dataset from the command line |

---

## 3. Getting the data

### What I did
1. Created a Kaggle API key (Settings → **Legacy API Credentials** → downloads `kaggle.json`).
   - Note: the newer "Generate New Token" button only shows a token on screen, it does not download a file.
2. Put the key in `C:\Users\LENOVO\.kaggle\kaggle.json`
   ```
   mkdir "%USERPROFILE%\.kaggle"
   move "%USERPROFILE%\Downloads\kaggle.json" "%USERPROFILE%\.kaggle\"
   ```
3. Accepted the competition rules on Kaggle (IEEE-CIS Fraud Detection → "I Understand and Accept").
4. Downloaded and unzipped:
   ```
   kaggle competitions download -c ieee-fraud-detection -p data
   tar -xf data\ieee-fraud-detection.zip -C data
   ```

### Problems I hit and how I fixed them (good to remember)
| Error | Cause | Fix |
|---|---|---|
| No kaggle.json in Downloads | Clicked the new "Generate New Token" button | Used "Legacy API Credentials" instead |
| `tar: Error opening archive` | The zip had not been downloaded yet | Ran the download first |
| `403 Client Error: Forbidden` | Competition rules not accepted | Clicked "I Understand and Accept" on the competition page |

### Files I use
- `train_transaction.csv` (683 MB): one row per payment, includes the label `isFraud`
- `train_identity.csv` (26 MB): device / browser info, only for some payments
- I do **not** use the `test_*` files: their labels are hidden, so they can't be used to measure anything. I make my own train / validation / test split from the labelled data.

---

## 4. Git

### What I did
```
.gitignore contains:
data/
.venv/

git init
git add .
git commit -m "Project setup"
```

### Why it matters
- The data is ~1.4 GB (too big for GitHub) and Kaggle's rules don't allow re-sharing it. Anyone can download it themselves.
- `.venv` is recreated from `requirements.txt`, never committed.
- Git ignores empty folders, so only `.gitignore` was in the first commit. That's normal.

---

## 5. First look at the data (notebook `notebooks/01_eda.ipynb`)

### Code
```python
import pandas as pd
tr = pd.read_csv("../data/train_transaction.csv")
idn = pd.read_csv("../data/train_identity.csv")
print("transactions:", tr.shape)
print("identity:", idn.shape)
print("fraud rate:", tr["isFraud"].mean())
print("time range:", tr["TransactionDT"].min(), "to", tr["TransactionDT"].max())
print("memory (MB):", tr.memory_usage().sum() / 1e6)
```

### Results and what they mean
| Result | Meaning |
|---|---|
| transactions: (590540, 394) | 590k payments, 394 columns (amount, card fields, email domains, anonymised C/D/M/V columns) |
| identity: (144233, 41) | Device/browser info for only **~24%** of payments |
| fraud rate: 0.035 | **3.5% fraud** (~20,700 frauds) → strongly imbalanced |
| time range: 86,400 → 15,811,131 | `TransactionDT` = seconds from a hidden start date. 86,400 s = 1 day → data covers **~183 days (6 months)** |
| memory: 1,861 MB | pandas stores numbers as 64-bit by default; can be shrunk |

### Key concept: class imbalance
A model that always predicts "not fraud" would be **96.5% accurate** and catch **zero** fraud. So:
- ❌ Never use accuracy.
- ✅ Use **PR-AUC** (precision-recall area), **recall at a fixed review budget** (e.g. top 1% of payments), and **expected cost / money saved**.

---

## 6. Merging the tables

### Code
```python
df = tr.merge(idn, on="TransactionID", how="left")
df["day"] = df["TransactionDT"] // 86400
df["has_identity"] = df["TransactionID"].isin(idn["TransactionID"]).astype(int)
```

### Why a *left* join
A left join keeps **every** payment, even those with no identity row (their identity columns become empty/NaN). An inner join would throw away 76% of the data.

### Results
| Result | Meaning |
|---|---|
| merged shape: (590540, 436) | No rows lost; 394 + 41 − 1 shared ID column + 2 new columns = 436 |
| fraud rate **with** identity: **7.8%** | |
| fraud rate **without** identity: **2.1%** | |

### Insight 1: missing data is a signal
Payments that have device/identity info are **~3.7× more likely to be fraud**. (Probably because identity data is collected mostly for online / card-not-present payments, which are riskier.) So I keep `has_identity` as a feature instead of just dropping or filling missing values.

---

## 7. Fraud over time

### Code
```python
df.groupby("day")["isFraud"].mean().plot(title="Fraud rate per day", figsize=(10,3))
```

### What the plot showed
- Days 1–25: fraud rate around **2–3%**
- After ~day 25: mostly **3–5%**
- Day-to-day swings from **~1% to ~7%**

### Insight 2: the data drifts
The fraud pattern changes over time. This is called **drift** (concept drift / data drift).
- **Why it matters for evaluation:** if I shuffled rows randomly into train/test, the model would learn from the future and the score would look unrealistically good. I must split by **time**.
- **Why it matters for the project:** drift is exactly why retraining strategies matter. It is the reason the production simulator (Week 2) is interesting.

---

## 8. Time-based split

### Code
```python
df = df.sort_values("TransactionDT").reset_index(drop=True)
n = len(df)
train = df.iloc[:int(0.6*n)]
valid = df.iloc[int(0.6*n):int(0.8*n)]
test  = df.iloc[int(0.8*n):]

float_cols = df.select_dtypes("float64").columns
df[float_cols] = df[float_cols].astype("float32")
df.to_parquet("../data/merged.parquet")
```

### Results
| Split | Rows | Days | Fraud rate | Used for |
|---|---|---|---|---|
| Train | 354,324 | 1–101 | 3.38% | Learning model parameters |
| Validation | 118,108 | 101–141 | 3.90% | Tuning, early stopping, choosing the threshold |
| Test | 118,108 | 141–182 | 3.44% | Final honest score, used **once** at the very end |

- Fraud rates are similar in all three, so no split is unusually easy or hard.
- **Rule:** never look at the test set until the end. If I tune on it, the final score is no longer honest.
- **Small issue to fix on Day 2:** days 101 and 141 appear in two splits because I cut by row count. I'll write `src/split.py` that cuts on whole-day boundaries.

### Memory optimisation
- Converting 64-bit floats → 32-bit floats: **1.9 GB → 1.1 GB**. Precision loss is irrelevant for this data.
- Saved as **Parquet**: loads in seconds instead of ~1 minute for CSV, keeps column types.

---

## 9. Key concepts learned today (glossary)

| Term | Simple meaning |
|---|---|
| Class imbalance | One class (fraud) is much rarer than the other |
| Accuracy trap | High accuracy is meaningless when one class is rare |
| PR-AUC | How well the model ranks fraud above non-fraud, focusing on the rare class |
| Left join | Merge that keeps all rows from the main table |
| Missingness as signal | The fact that a value is missing can itself predict the target |
| Drift | The data or fraud patterns change over time |
| Time-based split | Train on the past, validate and test on the future |
| Data leakage | The model accidentally uses information it wouldn't have at prediction time |
| Train / validation / test | Learn / tune / final score |
| Parquet | Fast, compressed column-based file format |

---

## 10. Interview questions I can now answer

1. **Why didn't you use accuracy?**
   Fraud is 3.5% of the data; predicting "no fraud" always gives 96.5% accuracy and catches nothing. I used PR-AUC and recall at a fixed review budget.
2. **Why did you split by time instead of randomly?**
   Fraud patterns drift (daily fraud rate moves between ~1% and ~7%). A random split lets the model see future patterns, inflating the score. A time split mirrors production: train on the past, predict the future.
3. **How did you handle the identity table where most rows were missing?**
   Left join to keep every payment, and I created a `has_identity` flag because fraud is 7.8% with identity vs 2.1% without, so missingness itself is informative.
4. **How did you handle memory on a laptop?**
   Downcast float64 → float32 (1.9 GB → 1.1 GB) and stored the merged data as Parquet.

---

## 11. Open questions / to do next
- [ ] Day 2: write `src/split.py` with whole-day boundaries
- [ ] Day 2: look at the main columns (TransactionAmt, ProductCD, card1–6, addr1, P_emaildomain, DeviceType)
- [ ] Days 3–4: velocity features ("how many payments did this card make in the last hour?") using **past data only**, plus a test that proves there is no leakage
