"""Turn the feature table into model-ready matrices (X) and labels (y).

Rules:
- Encoders are FITTED ON TRAIN ONLY, then applied to valid/test.
- ID and time columns are never used as features (TransactionID, TransactionDT,
  day): they identify WHEN a payment happened, not WHAT it looks like, and the
  model would learn "late days = more fraud", which won't hold in the future.
"""
import numpy as np
import pandas as pd

# low-cardinality text columns -> LightGBM categories / one-hot for Logistic Regression
CATEGORICAL = ["ProductCD", "card4", "card6", "DeviceType"] + [f"M{i}" for i in range(1, 10)]

# high-cardinality columns -> replaced by "how common is this value in train"
FREQ_ENCODE = ["card1", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo"]

RAW_NUMERIC = (
    ["TransactionAmt", "card2", "card3", "card5", "addr2", "dist1", "dist2", "has_identity"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
)

ENGINEERED = [
    "hour", "dow", "log_amt", "cents",
    "card_n_before", "secs_since_prev", "card_mean_amt_before", "amt_vs_card_mean",
    "n_last_1h", "n_last_24h",
    "uid_n_before", "uid_secs_since_prev", "uid_n_last_24h",
    "uid_mean_amt_before", "uid_std_amt_before", "uid_amt_vs_mean",
    "uid_email_distinct_before", "uid_email_is_new",
    "uid_device_distinct_before", "uid_device_is_new",
]


def fit_frequency_maps(train, cols=FREQ_ENCODE):
    """For each column: value -> share of TRAIN payments with that value."""
    return {c: train[c].astype(object).fillna("MISSING").value_counts(normalize=True)
            for c in cols}


def apply_frequency_maps(df, maps):
    out = pd.DataFrame(index=df.index)
    for c, freq in maps.items():
        vals = df[c].astype(object).fillna("MISSING")
        out[f"{c}_freq"] = vals.map(freq).astype("float64").fillna(0.0)  # unseen in train -> 0
    return out


def make_lgbm_matrix(df, freq_maps, categories, extra=()):
    """Features for LightGBM: numbers stay numbers (NaN is fine),
    text columns become pandas 'category' with the categories seen in train.
    `extra` = additional numeric columns (Day 9: graph features)."""
    X = df[RAW_NUMERIC + ENGINEERED + list(extra)].astype("float32")
    X = X.join(apply_frequency_maps(df, freq_maps).astype("float32"))
    for c in CATEGORICAL:
        X[c] = to_category(df[c], categories[c])
    return X


def to_category(series, cats):
    """Text column -> category type. Values never seen in train become missing."""
    vals = series.astype(object)
    vals = vals.where(vals.isin(cats))
    return pd.Categorical(vals, categories=cats)


def fit_categories(train):
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in CATEGORICAL}


def prepare(train, valid, test, extra=()):
    """Returns X_train, X_valid, X_test (LightGBM format) and y_train, y_valid, y_test.
    `extra` = additional numeric feature columns to include (default: none, as before)."""
    freq_maps = fit_frequency_maps(train)
    cats = fit_categories(train)
    Xs = [make_lgbm_matrix(d, freq_maps, cats, extra) for d in (train, valid, test)]
    ys = [d["isFraud"].to_numpy() for d in (train, valid, test)]
    return Xs[0], Xs[1], Xs[2], ys[0], ys[1], ys[2]
