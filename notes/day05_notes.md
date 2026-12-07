# Day 5 – First models: Logistic Regression vs LightGBM vs Isolation Forest
Date: 7 Dec 2026 · Evaluated on **validation only** (days 101–140, fraud rate 3.9%). Test (days 141–182) is still locked.

---

## 1. What I built
- `src/metrics.py`: PR-AUC, ROC-AUC, recall / precision / money caught at a review budget (top 1%, top 5%)
- `src/models.py`: Logistic Regression (median fill → signed log → scaling → one-hot), LightGBM (early stopping on validation PR-AUC), Isolation Forest (no labels), undersampling
- `tests/test_metrics.py`: hand-checked metric tests → **15/15 tests pass**
- `notebooks/03_models.ipynb`, results saved in `results/*.csv`

---

## 2. Model comparison (validation)

| Model | PR-AUC | ROC-AUC | recall@1% | precision@1% | money@1% | recall@5% | money@5% |
|---|---|---|---|---|---|---|---|
| Random guess | 0.039 | 0.49 | 1.0% | 4.1% | 0.9% | 5.0% | 5.0% |
| Amount only | 0.048 | 0.51 | 1.1% | 4.2% | 12.1% | 11.1% | 51.8% |
| Logistic Regression | 0.461 | 0.879 | 21.9% | 85.5% | 11.1% | 49.1% | 42.3% |
| **LightGBM** | **0.601** | **0.924** | **23.2%** | **90.6%** | **15.1%** | **62.3%** | **60.1%** |
| Isolation Forest (no labels) | 0.101 | 0.661 | 7.4% | 28.9% | 4.2% | 16.7% | 14.0% |

### What it means
1. **LightGBM wins clearly.** PR-AUC 0.601 = **15.6× random** (0.039).
2. **LightGBM vs Logistic Regression (+0.14 PR-AUC)** = the value of non-linear patterns and interactions (e.g. Day 3's amount ratio that peaks at 1.5–3×, which a straight-line model can't express).
3. **Isolation Forest (0.101, only 2.6× random)** = what you get **without labels**. The gap to LightGBM is **the value of labels**. Unsupervised methods are still useful for brand-new fraud types with no labels yet.
4. **Top 1% review:** 90.6% of reviewed payments are real fraud, and 23.2% of all fraud is caught.
   - Fraud is 3.9% of payments, so a 1% review can catch **at most ~25.6%**. LightGBM reaches **~90% of the maximum possible**.
5. **Top 5% review:** catches **62% of all fraud** and **60% of fraud money**.
6. **Money (15%) < count (23%) at 1%:** the model's top picks are mostly *smaller* frauds; the big-dollar ones rank lower. "Amount only" catches 12% of fraud money with no skill at all. → **Day 6 makes decisions by money, not by count.**
7. ROC-AUC (0.92) looks great even for Logistic Regression (0.88). That's why PR-AUC is the main metric on imbalanced data.

---

## 3. Imbalance handling (LightGBM, validation)

Ratio in train: **28.5 normal payments per fraud.**

| Strategy | PR-AUC | recall@1% | money@5% |
|---|---|---|---|
| **No handling** | **0.601** | 23.2% | **60.1%** |
| Class weights (×28.5) | 0.363 | 19.2% | 27.2% |
| Undersampling 1:5 (71,826 rows) | 0.590 | 23.3% | 56.7% |

### What it means
- **Class weights hurt badly.** Making every fraud count 28× more distorts training: the trees over-react to the few fraud rows. A common, honest finding for boosted trees.
- **Undersampling ≈ no handling** while training on **1/5 of the data**, so it's much faster. Useful for the Week 2 simulator, which retrains many times.
- **Decision:** LightGBM without re-weighting. Imbalance is handled at the **decision threshold** (Day 6).
- **SMOTE not used:** synthetic rows are unrealistic with categorical and time-dependent features.

---

## 4. Feature importance (gain share)

Top 10: C1 (8.1%), C13 (6.5%), C14, C4, C8 (3.9% each), card2 (3.8%), card1_freq (3.7%), D2 (3.6%), D15 (2.9%), C7 (2.5%).

- **No leakage warning sign:** the top feature has only 8%; importance is spread out. (One feature > 50% would be suspicious.)
- **C columns** = Vesta's anonymised **counts** (e.g. how many cards/addresses are linked). **D columns** = **time gaps in days** (e.g. days since previous payment). The payment company had already pre-computed velocity-style features.
- My best engineered features: card_mean_amt_before (2.2%, #14), card_n_before (1.9%, #16), uid_mean_amt_before, uid_std_amt_before, uid_secs_since_prev (~1.3% each).
- uid_device_is_new and uid_email_is_new: **0 importance**. Even though new devices were 2× riskier on Day 4, that information is already carried by other columns (DeviceInfo_freq, uid_device_distinct_before, has_identity).

---

## 5. Ablation: are my engineered features worth it? ⭐

Same LightGBM, trained with and without the 20 engineered features (Days 3–4):

| | PR-AUC | recall@1% | money@1% | recall@5% | money@5% |
|---|---|---|---|---|---|
| All features | 0.6012 | 23.2% | **15.1%** | 62.3% | **60.1%** |
| Without my features | 0.6028 | 23.5% | 14.2% | 61.9% | 58.0% |
| Difference | −0.002 | −0.3 pt | **+0.9 pt** | +0.4 pt | **+2.1 pt** |

### Honest interpretation
- **Ranking quality (PR-AUC, recall): no real difference.** ±0.002 is within run-to-run noise. The vendor's C and D columns already encode most of the velocity information I engineered.
- **Money caught: small gain** (+0.9 pt at 1%, +2.1 pt at 5%). My amount-vs-history features help the model rank **bigger** frauds higher. That's the business-relevant direction.
- **One run only:** to be sure the money gain is real, repeat with 3 random seeds and compare the spread. (Good habit; also planned for the simulator.)
- **Decision: keep the features**, because:
  1. They slightly improve money caught.
  2. They're **explainable**. For SHAP reasons on Day 7, "3 payments in the last hour" or "amount 4× this customer's average" means something to an analyst; "C1 = 14" doesn't.
  3. They're computed from data **we fully control and understand**, unlike anonymised vendor columns.
- **Lesson:** feature engineering doesn't always beat strong existing columns, and measuring it with an ablation is what separates a careful project from a tutorial.

---

## 6. Resume-ready numbers (validation; final numbers come from the test set)
- LightGBM PR-AUC **0.60** on a time-based split (**15.6× random**; +0.14 over Logistic Regression)
- Reviewing the top 1% of payments: **91% precision**, ~90% of the maximum achievable recall
- Reviewing the top 5%: **62% of fraud** and **60% of fraud dollars** caught
- Showed class weighting **reduced** PR-AUC from 0.60 to 0.36; undersampling matched the baseline with 5× less data

---

## 7. Interview questions I can now answer
1. **Why LightGBM?** +0.14 PR-AUC over Logistic Regression; captures non-linear effects and interactions, handles missing values and categories natively.
2. **Why Isolation Forest?** To measure the value of labels (0.10 vs 0.60), and because unsupervised detection matters for new fraud types.
3. **How did you handle imbalance?** Compared none / class weights / undersampling; weights hurt (0.36), undersampling matched with 1/5 of the data; kept no re-weighting and moved the imbalance handling to a cost-based threshold.
4. **Why is recall@1% "only" 23%?** Fraud is 3.9% of payments, so 1% of reviews can catch at most ~26%. We reach ~90% of that, with 91% precision.
5. **Did your feature engineering help?** Honestly, ranking was unchanged (vendor columns already encode velocity), but money caught improved by ~2 points at a 5% review rate, and the features make explanations human-readable. I measured it with an ablation instead of assuming.
6. **Why not report accuracy?** "Always normal" scores 96% accuracy and catches nothing.

---

## 8. Next (Day 6)
- **Calibration:** turn scores into trustworthy probabilities
- **Cost-based threshold:** approve / review / block decisions chosen by **money saved**, compared with "flag nothing", "flag everything" and the F1-optimal threshold
- A review-capacity view and a cost sensitivity check
