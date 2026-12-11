# Day 12 notes: MLflow, Docker, live deployment

**Live app:** https://fraud-detection-app-wxpu.onrender.com/
(Free Render plan: it sleeps after about 15 minutes without visitors. Open it about a minute before you show it to anyone.)

## What I built
- **Experiment tracking (MLflow):** the final model is logged as a run with its params, test metrics, the model file and its feature importance. The Day 5, 9 and 10 results tables are backfilled as runs, so every experiment can be compared in one UI (`mlflow ui --backend-store-uri sqlite:///mlflow.db`, then switch to "Model training").
- **Synthetic demo data:** Kaggle rules forbid re-sharing the competition data. The public demo uses payments where each column was shuffled inside groups of similar risk, product and label. IDs and customer names are made up. The privacy check found 0 exact copies of real rows.
- **Docker:** one image runs FastAPI, which serves both the API and the React app. It uses pinned library versions (read from my venv), runs as a non-root user and takes its port from `$PORT`.
- **Deployment:** Render free plan (512 MB RAM), building from the `deploy/` folder of my GitHub repo. Every `git push` redeploys. The demo keeps 7 days of payments to fit the memory; I measured about 350 MB peak.
- Hugging Face Spaces was the first plan, but Docker Spaces now need a paid plan (402 error), so I switched hosts.

## My results (logged in MLflow)
Final model, graph model C, on the test period (days 141–182):

| Metric | Value | Meaning |
|---|---|---|
| PR-AUC | **0.643** | main score for rare fraud (random guess ≈ 0.035) |
| ROC-AUC | 0.945 | ranks a random fraud above a random legit payment 94.5% of the time |
| precision@1% | **0.926** | of the top 1% flagged, 93% are really fraud |
| recall@1% | 0.270 | reviewing just 1% of payments catches 27% of all fraud |
| money@1% | 0.201 | ...and 20% of the fraud dollars |
| recall@5% | 0.667 | reviewing 5% catches two thirds of fraud |
| money@5% | 0.583 | ...and 58% of the fraud dollars |

The Day 9 table read back from MLflow matches the original exactly (A 0.484, B 0.474, C 0.643, E 0.631, D 0.848). That confirms the backfill is faithful.

## Things I learned
- The 402 from Hugging Face was a pricing change, not a bug. Read the error message's last line first.
- In cmd you set a variable with `set NAME=value`; in PowerShell it's `$env:NAME="value"`.
- An access token pasted anywhere public must be deleted and replaced.
- `.gitignore` rules like `models/` match that folder name at **any** depth. `!deploy/models/` makes an exception. A rule with a slash in the middle, like `frontend/dist/`, only matches from the repo root.
- Free hosting has trade-offs: memory (so I cut the demo to 7 days) and cold starts.

## Resume line (draft, polished on Day 13)
"Deployed the fraud model as a Dockerised FastAPI + React app on Render, with MLflow experiment tracking and a privacy-preserving synthetic demo dataset (0 real rows exposed)."
