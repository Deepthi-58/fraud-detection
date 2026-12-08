"""Day-by-day production simulator.

Replays the data one day at a time, like a real fraud team would live it:
  1. score today's payments with the current model
  2. analysts review the top-K% (their labels are known TODAY)
  3. every other label only becomes known after D days (chargeback delay)
  4. every `retrain_every` days, retrain on the labels known so far
  5. log what happened today

Retraining policies:
  "never"    - P1: train once on the warm-up period, never update
  "delayed"  - P2: retrain, but only with chargeback labels (ignores analyst feedback)
  "feedback" - P3: retrain with chargeback labels + analyst review labels
  "explore"  - P4: like P3, but part of the review budget goes to RANDOM payments
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

from src.model_data import fit_categories, fit_frequency_maps, make_lgbm_matrix


# ---------------------------------------------------------------- small building blocks
def choose_reviews(scores, budget, explore=0.0, rng=None):
    """Which of today's payments do analysts review?
    budget  = share of today's payments they can check (e.g. 0.01 = 1%)
    explore = share of that budget spent on random payments instead of the top scores"""
    n = len(scores)
    k = int(np.ceil(budget * n))
    reviewed = np.zeros(n, dtype=bool)
    if k == 0:
        return reviewed
    k_explore = int(round(explore * k))
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    reviewed[order[: k - k_explore]] = True
    if k_explore > 0:
        rng = rng or np.random.default_rng(0)
        rest = np.flatnonzero(~reviewed)
        reviewed[rng.choice(rest, size=min(k_explore, len(rest)), replace=False)] = True
    return reviewed


def label_known_days(days, reviewed, delay):
    """Day on which each payment's true label becomes known:
    reviewed -> the same day; not reviewed -> day + delay (chargeback or silence)."""
    days = np.asarray(days)
    return np.where(reviewed, days, days + delay)


def training_mask(known_day, current_day):
    """Rows the model may train on at the start of `current_day`:
    only labels that became known BEFORE today."""
    return np.asarray(known_day) < current_day


def fit_fast_lgbm(train_df, normal_per_fraud=5, seed=0):
    """Fast LightGBM for frequent retraining: undersampling 1:5 (Day 5 showed it
    matches the full data) and a fixed number of trees (no validation set here)."""
    rng = np.random.default_rng(seed)
    y = train_df["isFraud"].to_numpy()
    fraud = np.flatnonzero(y == 1)
    normal = np.flatnonzero(y == 0)
    keep = np.concatenate([fraud, rng.choice(normal, min(len(normal), normal_per_fraud * len(fraud)),
                                             replace=False)])
    part = train_df.iloc[np.sort(keep)]
    maps, cats = fit_frequency_maps(part), fit_categories(part)
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=64,
                               min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(make_lgbm_matrix(part, maps, cats), part["isFraud"].to_numpy())
    return model, maps, cats


# ---------------------------------------------------------------- the simulation
def run_simulation(feats, delay=14, budget=0.01, policy="feedback", explore=0.15,
                   warmup_days=60, retrain_every=7, seed=0, rank_by="prob", verbose=True):
    """Returns (daily_log, retrain_log). Each row of daily_log = one simulated day.

    rank_by="prob": analysts review the payments with the highest fraud probability
    rank_by="loss": analysts review the highest EXPECTED LOSS = probability x amount
    """
    feats = feats.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    days = feats["day"].to_numpy()
    first_day = days.min()
    replay_start = first_day + warmup_days
    rng = np.random.default_rng(seed)

    # warm-up history: all its labels are known before the replay starts
    known_day = np.where(days < replay_start, days, np.inf)
    model, maps, cats = fit_fast_lgbm(feats[days < replay_start], seed=seed)

    daily, retrains = [], []
    for d in range(replay_start, days.max() + 1):
        # ---- retrain at the start of the day (weekly), using only known labels
        if policy != "never" and d > replay_start and (d - replay_start) % retrain_every == 0:
            mask = training_mask(known_day, d)
            model, maps, cats = fit_fast_lgbm(feats[mask], seed=seed + d)
            retrains.append({"day": d, "train_rows": int(mask.sum()),
                             "max_known_day_used": float(known_day[mask].max())})
            if verbose:
                print(f"day {d}: retrained on {mask.sum():,} rows")

        # ---- score today's payments
        today = np.flatnonzero(days == d)
        if len(today) == 0:
            continue
        rows = feats.iloc[today]
        scores = model.predict_proba(make_lgbm_matrix(rows, maps, cats))[:, 1]

        # ---- analysts review part of them
        amt_today = rows["TransactionAmt"].to_numpy(dtype="float64")
        queue = scores * amt_today if rank_by == "loss" else scores
        reviewed = choose_reviews(queue, budget, explore if policy == "explore" else 0.0, rng)

        # ---- when do the labels become known?
        if policy == "delayed":
            known_day[today] = days[today] + delay  # analyst labels are not fed back
        else:
            known_day[today] = label_known_days(days[today], reviewed, delay)

        # ---- log today
        y = rows["isFraud"].to_numpy()
        amt = rows["TransactionAmt"].to_numpy(dtype="float64")
        daily.append({
            "day": d, "payments": len(today), "frauds": int(y.sum()),
            "reviewed": int(reviewed.sum()),
            "fraud_caught": int((y[reviewed] == 1).sum()),
            "fraud_$": float((amt * y).sum()),
            "fraud_$_caught": float((amt * y)[reviewed].sum()),
            # model quality today, independent of the review budget
            "pr_auc": float(average_precision_score(y, scores)) if 0 < y.sum() < len(y) else np.nan,
        })

    log = pd.DataFrame(daily).set_index("day")
    log["recall@budget"] = log["fraud_caught"] / log["frauds"].replace(0, np.nan)
    return log, pd.DataFrame(retrains)


def weekly_summary(log):
    """Group the daily log into weeks of the replay."""
    week = (log.index - log.index.min()) // 7
    w = log.groupby(week)[["frauds", "fraud_caught", "fraud_$", "fraud_$_caught"]].sum()
    w["recall@budget"] = w["fraud_caught"] / w["frauds"]
    w["money_caught_%"] = 100 * w["fraud_$_caught"] / w["fraud_$"]
    w.index.name = "week"
    return w.round(3)
