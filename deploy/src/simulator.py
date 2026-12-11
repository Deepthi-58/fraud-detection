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


def believed_labels(y, reviewed, reported, use_feedback=True):
    """What the fraud team will eventually believe about each payment.
    - reviewed by an analyst (and feedback is used): the truth
    - otherwise: fraud is only discovered if the victim reports it (chargeback);
      unreported fraud silently looks like a good payment (0)."""
    y = np.asarray(y).astype(int)
    found_by_chargeback = y & np.asarray(reported).astype(int)
    if not use_feedback:
        return found_by_chargeback
    return np.where(np.asarray(reviewed), y, found_by_chargeback)


def training_mask(known_day, current_day):
    """Rows the model may train on at the start of `current_day`:
    only labels that became known BEFORE today."""
    return np.asarray(known_day) < current_day


def fit_fast_lgbm(train_df, labels=None, normal_per_fraud=5, seed=0, extra=()):
    """Fast LightGBM for frequent retraining: undersampling 1:5 (Day 5 showed it
    matches the full data) and a fixed number of trees (no validation set here).
    `labels` = the labels the fraud team BELIEVES (may differ from the truth when
    some fraud is never reported). Default: the true isFraud column."""
    rng = np.random.default_rng(seed)
    y = train_df["isFraud"].to_numpy() if labels is None else np.asarray(labels)
    fraud = np.flatnonzero(y == 1)
    normal = np.flatnonzero(y == 0)
    keep = np.sort(np.concatenate([fraud, rng.choice(normal, min(len(normal), normal_per_fraud * len(fraud)),
                                                     replace=False)]))
    part = train_df.iloc[keep]
    maps, cats = fit_frequency_maps(part), fit_categories(part)
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=64,
                               min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, random_state=seed, n_jobs=-1, verbose=-1)
    model.fit(make_lgbm_matrix(part, maps, cats, extra), y[keep])
    return model, maps, cats


def psi(reference, current, bins=10):
    """Population Stability Index: how much has a distribution shifted?
    Bins come from the reference's quantiles. Rule of thumb:
    < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 big shift."""
    reference = np.asarray(reference, dtype="float64")
    current = np.asarray(current, dtype="float64")
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return np.nan
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def hybrid_queue(scores, amounts, budget, share_prob=0.5):
    """Spend `share_prob` of the budget on the highest probabilities and the
    rest on the highest expected loss (probability x amount)."""
    n = len(scores)
    k = int(np.ceil(budget * n))
    k_prob = int(round(share_prob * k))
    reviewed = np.zeros(n, dtype=bool)
    reviewed[np.argsort(-scores, kind="mergesort")[:k_prob]] = True
    loss = np.where(reviewed, -np.inf, scores * amounts)
    reviewed[np.argsort(-loss, kind="mergesort")[: k - k_prob]] = True
    return reviewed



# ---------------------------------------------------------------- Day 10: graph labels live
SIM_GRAPH_KEYS = {"device": "ent_device", "email_addr": "ent_email_addr",
                  "card": "ent_card", "uid": "uid"}
SIM_GRAPH_LABELS = [f"{k}_{s}" for k in SIM_GRAPH_KEYS for s in ("fraud_known", "fraud_rate")]


class GraphLabelState:
    """Known-fraud counts per device / email+address / card / customer, kept
    up to date DAY BY DAY with the labels the fraud team has actually received.

    In Day 9 (static) a fraud became known exactly 14 days later. Inside the
    simulator it depends on what happened:
      - reviewed by an analyst      -> known the same day (from tomorrow's scoring)
      - missed and reported         -> known as fraud after the chargeback delay
      - missed and NEVER reported   -> after the delay it looks like a GOOD payment
    So the graph features now see the team's BELIEVED labels at the time they
    arrived, never the hidden truth.

    How: every payment is put in a "mailbox" for the day its label arrives.
    At the start of each day we open the mailboxes of all earlier days and add
    the labels to running counters per key (np.add.at = vectorised "+= 1").
    Today's features are then just a look-up in those counters.
    """

    def __init__(self, feats, prior=0.035, strength=20.0):
        self.prior, self.strength = prior, strength
        self.codes, self.frauds, self.labelled = {}, {}, {}
        for name, col in SIM_GRAPH_KEYS.items():
            code, vals = pd.factorize(feats[col])          # missing -> -1
            self.codes[name] = code
            self.frauds[name] = np.zeros(len(vals) + 1)     # last slot collects "missing"
            self.labelled[name] = np.zeros(len(vals) + 1)
        self.mail = {}            # arrival day -> list of (rows, believed labels)
        self.opened_until = -np.inf

    def post(self, rows, arrival_day, labels):
        """Schedule labels of `rows` to arrive on `arrival_day` (array)."""
        for day in np.unique(arrival_day):
            m = arrival_day == day
            self.mail.setdefault(float(day), []).append((rows[m], np.asarray(labels)[m]))

    def open_mail(self, today):
        """Add every label that arrived BEFORE today to the counters."""
        for day in sorted(k for k in self.mail if k < today):
            for rows, labels in self.mail.pop(day):
                for name in SIM_GRAPH_KEYS:
                    c = self.codes[name][rows]
                    c = np.where(c < 0, len(self.frauds[name]) - 1, c)
                    np.add.at(self.labelled[name], c, 1)
                    np.add.at(self.frauds[name], c, labels)

    def features(self, rows):
        """Known-fraud count and smoothed rate per key for these rows (NaN if key missing)."""
        out = {}
        for name in SIM_GRAPH_KEYS:
            c = self.codes[name][rows]
            missing = c < 0
            c = np.where(missing, 0, c)
            fk = self.frauds[name][c].astype(float)
            lab = self.labelled[name][c].astype(float)
            rate = (fk + self.prior * self.strength) / (lab + self.strength)
            fk[missing], rate[missing] = np.nan, np.nan
            out[f"{name}_fraud_known"], out[f"{name}_fraud_rate"] = fk, rate
        return out

# ---------------------------------------------------------------- the simulation
def run_simulation(feats, delay=14, budget=0.01, policy="feedback", explore=0.15,
                   warmup_days=60, retrain_every=7, seed=0, rank_by="prob",
                   report_rate=1.0, psi_threshold=0.1, hybrid_share=0.5, graph=False,
                   verbose=True):
    """Returns (daily_log, retrain_log). Each row of daily_log = one simulated day.

    rank_by="prob":   analysts review the highest fraud probabilities
    rank_by="loss":   analysts review the highest EXPECTED LOSS = probability x amount
    rank_by="hybrid": `hybrid_share` of the budget by probability, the rest by loss
    report_rate:      share of NOT-reviewed frauds that ever become a chargeback.
                      Unreported fraud is never discovered: after the delay it
                      silently looks like a good payment (label 0) in training.
    policy="triggered": check every `retrain_every` days, but retrain ONLY if the
                      score distribution drifted (PSI > psi_threshold). The first
                      week after each training is the "reference" week; later
                      weeks are compared with it.
    graph=True:       Day 10. Add graph features: the 4 label-free structure
                      features from Day 9 (precomputed) and 8 known-fraud
                      features rebuilt LIVE from the labels the team received
                      (see GraphLabelState). Needs features_graph.parquet.
    """
    feats = feats.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    days = feats["day"].to_numpy()
    extra = []
    if graph:
        from src.graph import GRAPH_STRUCTURE, add_entities
        extra = GRAPH_STRUCTURE + SIM_GRAPH_LABELS
        feats = add_entities(feats) if "ent_card" not in feats.columns else feats.copy()
        for c in SIM_GRAPH_LABELS:
            feats[c] = np.nan   # throw away Day 9's static version: rebuilt live below
        graph_state = GraphLabelState(feats)
    truth = feats["isFraud"].to_numpy()
    first_day = days.min()
    replay_start = first_day + warmup_days
    rng = np.random.default_rng(seed)
    # who would file a chargeback if their fraud is missed? drawn once, from its own
    # random generator, so every policy with the same seed faces the same victims
    reported = np.random.default_rng(seed + 1000).random(len(feats)) < report_rate

    # the labels the fraud team will eventually believe (starts as the truth)
    believed = truth.copy()
    # warm-up history: all its labels are known (and correct) before the replay starts
    known_day = np.where(days < replay_start, days, np.inf)
    if graph:
        # warm-up: labels arrive after the chargeback delay, as in Day 9
        # (day-level here: a label is usable from the day AFTER it arrives)
        for d in range(first_day, replay_start):
            rows_d = np.flatnonzero(days == d)
            if len(rows_d) == 0:
                continue
            graph_state.open_mail(d)
            for c, v in graph_state.features(rows_d).items():
                feats.loc[rows_d, c] = v
            graph_state.post(rows_d, days[rows_d] + delay, truth[rows_d])
    model, maps, cats = fit_fast_lgbm(feats[days < replay_start], seed=seed, extra=extra)

    all_scores = np.full(len(feats), np.nan)
    reference_scores = None          # scores of the first week after the last training
    last_train_day = replay_start

    daily, retrains = [], []
    for d in range(replay_start, days.max() + 1):
        # ---- weekly check: retrain at the start of the day, using only known labels
        if policy != "never" and d > replay_start and (d - replay_start) % retrain_every == 0:
            drift = np.nan
            do_retrain = True
            if policy == "triggered":
                recent = all_scores[(days >= d - retrain_every) & (days < d)]
                drift = psi(reference_scores, recent) if reference_scores is not None else 0.0
                do_retrain = drift > psi_threshold
            if do_retrain:
                mask = training_mask(known_day, d)
                model, maps, cats = fit_fast_lgbm(feats[mask], labels=believed[mask], seed=seed + d,
                                                  extra=extra)
                last_train_day = d
                reference_scores = None
            retrains.append({"day": d, "retrained": do_retrain, "psi": drift,
                             "train_rows": int(training_mask(known_day, d).sum()),
                             "max_known_day_used": float(known_day[training_mask(known_day, d)].max())})
            if verbose and do_retrain:
                print(f"day {d}: retrained")

        # ---- score today's payments
        today = np.flatnonzero(days == d)
        if len(today) == 0:
            continue
        if graph:
            # today's known-fraud features, from labels that arrived before today
            graph_state.open_mail(d)
            for c, v in graph_state.features(today).items():
                feats.loc[today, c] = v
        rows = feats.iloc[today]
        scores = model.predict_proba(make_lgbm_matrix(rows, maps, cats, extra))[:, 1]
        all_scores[today] = scores
        if reference_scores is None and d >= last_train_day + retrain_every - 1:
            reference_scores = all_scores[(days >= last_train_day) & (days <= d)]

        # ---- analysts review part of them
        amt = rows["TransactionAmt"].to_numpy(dtype="float64")
        if rank_by == "hybrid":
            reviewed = hybrid_queue(scores, amt, budget, hybrid_share)
        else:
            queue = scores * amt if rank_by == "loss" else scores
            reviewed = choose_reviews(queue, budget, explore if policy == "explore" else 0.0, rng)

        # ---- when do labels become known, and what will the team believe?
        y = truth[today]
        if policy == "delayed":
            # analyst verdicts are not fed back: everything goes through chargebacks
            known_day[today] = days[today] + delay
            believed[today] = believed_labels(y, reviewed, reported[today], use_feedback=False)
        else:
            known_day[today] = label_known_days(days[today], reviewed, delay)
            believed[today] = believed_labels(y, reviewed, reported[today])
        if graph:
            # the same labels, on the same days, flow into the graph counters
            graph_state.post(today, known_day[today], believed[today])

        # ---- log today (always judged against the TRUTH)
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
