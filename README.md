# Fraud detection under delayed labels and limited analyst capacity

**Live demo:** https://fraud-detection-app-wxpu.onrender.com/ (free hosting: the first visit can take about a minute to wake up)

Most fraud projects stop at "train a model, report an AUC". This one asks what happens **after** deployment:
- Fraud labels (chargebacks) arrive **weeks late**.
- Analysts can only review about **1% of payments per day**.
- Some fraud is **never reported** at all.
- Fraudsters work in **rings** that share devices.

I built a LightGBM model with past-only customer-history and graph features, turned its scores into **money-based decisions** and **replayed 6 months of production** in a simulator to measure what really drives fraud caught. The model is served by FastAPI with a React analyst console.

![Review queue](docs/screenshots/queue.png)

---

## Key results

| | Result |
|---|---|
| Final model (test days 141–182) | **PR-AUC 0.643** (random 0.034), ROC-AUC 0.945 |
| Reviewing the top 1% of payments | **93% precision**, catches 27% of all fraud (the max possible at 1% is about 29%) |
| Reviewing the top 5% | catches **67% of fraud** and **58% of fraud dollars** |
| Amount-aware decision rule | saves **55% of fraud-related costs** vs no model (best F1 threshold: 31%) |
| Graph ("fraud ring") features | test PR-AUC **0.48 → 0.64**; 6-month replay: fraud $ caught **16.0% → 21.2%** |
| Label delay 0 → 21 days | daily model PR-AUC **0.59 → 0.53** |
| **Final system** in the 6-month replay (weekly retraining + feedback + graph + hybrid queue) | **39% of fraud dollars caught with a 1% review budget, 2.45× the baseline** |
| Analyst feedback, when only 25% of missed fraud is reported | **+0.79 points** of fraud caught (vs +0.09 with full reporting) |

<p>
<img src="docs/figures/1_graph_features.png" width="49%">
<img src="docs/figures/2_fraud_rings.png" width="49%">
<img src="docs/figures/3_decision_policies.png" width="49%">
<img src="docs/figures/4_simulator.png" width="49%">
</p>

---

## What's inside

### 1. Leakage-safe data and features
- **Time split**, never random: train days 1–100, validation 101–140, test 141–182. Each day belongs to exactly one split.
- **Customer ID** (`uid` = card1 + addr1 + account start day from D1). It separates customers that a card-only key lumps together: the busiest "card" was really about 478 customers.
- **Past-only history features:** payments in the last hour and 24 hours, seconds since the previous payment, amount vs the customer's usual amount, new device or email for this customer. Unit tests prove that deleting future rows never changes a past feature.

### 2. Models
| Model (validation) | PR-AUC |
|---|---|
| Random | 0.039 |
| Isolation Forest (no labels) | 0.101 |
| Logistic Regression | 0.461 |
| **LightGBM** | **0.601** |

Class weights hurt badly (PR-AUC 0.36), undersampling 1:5 matched no handling (0.59) while training on a fifth of the data (used in the simulator), and LightGBM's raw probabilities were already well calibrated. Imbalance is handled at the decision step instead.

### 3. Decisions by money, explained
- **Expected-cost rule:** review a payment when `p × amount × chargeback cost` is higher than the review and customer-friction costs. Big payments get reviewed at lower probabilities.
- **Explanations:** every alert shows its top 3 reasons from SHAP values, e.g. *"amount is 4.2× this customer's usual amount"*.

### 4. Production simulator
It replays days 61–182 day by day:
- Weekly retraining.
- Chargebacks arrive after a configurable delay.
- Analysts review the top K% of payments, and their verdicts become labels immediately.
- Only a share of missed fraud gets reported.

I ran 3 seeds per setting (mean ± std) and compared delays, budgets, retraining triggers, queue orderings (probability vs expected loss vs hybrid) and drift monitoring (PSI).
- Doubling analyst capacity from 1% to 2% catches **1.67×** the fraud.
- When reporting is poor, unreported fraud is trained on as "legit" (**selection bias**). Analyst feedback is then the only label source that never goes missing.
- Random "exploration" reviews never paid for themselves (fraud is only about 3.5% of payments).

<img src="docs/figures/5_feedback_value.png" width="49%">

### 5. Graph features and fraud rings
- Customers are linked through shared **device fingerprints**, **email + billing address** and **card details**.
- Features count other customers on the same entity and the frauds **already known** there. A fraud only counts after its chargeback arrives (+14 days), so the features stay realistic.
- Rings are built over time with **union-find**. A naive version that linked through all entities produced one ring containing 34% of all customers. Linking only through devices and capping rings at 50 customers fixed it.
- 12.5% of payments are in rings, and they hold 28% of the fraud.

### 6. Serving and MLOps
- **FastAPI**: `/score`, `/queue`, `/payments/{id}`, `/rings`, `/feedback` and more, with pydantic validation. Interactive docs are at `/docs`.
- **React analyst console** (Vite, React Router, Recharts): overview, daily review queue, payment lookup with reasons, scoring form, model performance and fraud rings. Verdicts are saved as feedback.
- **One model bundle** (joblib): model + encoders + feature list + metrics, so the API scores exactly like the notebook.
- **MLflow** tracks every training run and backfills all earlier experiment tables.
- **Docker** image with pinned library versions, a non-root user and a `$PORT`-aware start command, deployed on **Render**.
- **Privacy:** the competition data may not be redistributed, so the public demo uses synthetic payments. Columns are shuffled within groups of similar risk, product and label, and IDs are made up. A check confirms 0 real rows.
- **53 unit tests** (pytest): splits, leakage, metrics, decisions, simulator, graph features, API and deployment.

---

## Architecture

```mermaid
flowchart LR
    A[IEEE-CIS data<br/>590k payments] --> B[Past-only features<br/>history + graph]
    B --> C[LightGBM<br/>time-split training]
    C --> D[Model bundle<br/>joblib]
    C -. runs, metrics .-> M[(MLflow)]
    B --> S[Production simulator<br/>delays, budget, feedback]
    D --> E[FastAPI<br/>scoring + queue + feedback]
    E --> F[React analyst console]
    D --> G[Docker image<br/>+ synthetic demo data]
    G --> H[Render<br/>live demo]
```

---

## Run it locally

You need Python 3.10+ and Node 20+. The data is the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) competition data; download it into `data/`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q               # 53 tests

# build features and train: notebooks 01-11, then
cd frontend && npm install && npm run build && cd ..
uvicorn api.main:app --reload     # open http://127.0.0.1:8000
```

Deployment: `python scripts/build_deploy.py` builds `deploy/` (Dockerfile, model, synthetic demo data), and Render builds that folder on every push.

## Project structure
```
src/          features, graph features, models, metrics, decisions, simulator, serving, tracking
api/          FastAPI app
frontend/     React analyst console
app/          earlier Streamlit version of the console
notebooks/    one notebook per step, in order
tests/        pytest unit tests
scripts/      deploy builder, README figures
results/      experiment tables (CSV)
notes/        daily notes: what I did, results, what I learned
deploy/       the Docker app that runs online (synthetic data only)
docs/         figures and screenshots
```

## Limitations and next steps
- `uid` is an approximation of a real customer ID, because the true IDs are hidden in the dataset.
- Vesta masked most columns (C, D, M, V), so some explanations can only say what *kind* of signal it is.
- The simulator replays historical data: it can't show how fraudsters would adapt to the model.
- Next steps:
  - Smarter exploration (reviewing uncertain payments instead of random ones).
  - Feedback stored in a database.
  - A model registry with staged rollouts.
  - Live drift alerts.

## Data
IEEE-CIS Fraud Detection (Vesta Corporation, Kaggle). The data is not included in this repository. The live demo shows synthetic payments only.
