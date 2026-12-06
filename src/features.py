"""Feature engineering for fraud detection.

Golden rule: every feature for a payment may only use information from
payments that happened STRICTLY BEFORE it. Never the payment itself,
never the future.
"""
import numpy as np
import pandas as pd

CARD_COLS = ["card1", "card2", "card3", "card5", "addr1"]


def add_basic_features(df):
    """Features that only look at the payment itself (no history needed)."""
    df = df.copy()
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["dow"] = (df["TransactionDT"] // 86400) % 7
    amt = df["TransactionAmt"].astype("float64")
    df["log_amt"] = np.log1p(amt)
    df["cents"] = (np.round(amt * 100) % 100) / 100  # e.g. 49.99 -> 0.99
    return df


def add_card_id(df):
    """Approximate 'which card/customer is this?' (the real ID is hidden)."""
    df = df.copy()
    # missing values become -1, then numbers are glued into one text key,
    # e.g. card1=13926, card2=missing, ... -> "13926_-1_150_142_315"
    parts = df[CARD_COLS].fillna(-1).astype("int64").astype(str)
    card_id = parts[CARD_COLS[0]]
    for c in CARD_COLS[1:]:
        card_id = card_id + "_" + parts[c]
    df["card_id"] = card_id
    return df


def add_velocity_features(df):
    """History features per card, using only EARLIER payments of that card."""
    df = df.sort_values("TransactionDT", kind="mergesort").copy()
    g = df.groupby("card_id", sort=False)
    amt = df["TransactionAmt"].astype("float64")

    # how many payments this card made before this one
    df["card_n_before"] = g.cumcount()

    # seconds since this card's previous payment (NaN for its first payment)
    df["secs_since_prev"] = df["TransactionDT"] - g["TransactionDT"].shift(1)

    # average amount of this card's previous payments
    prev_sum = amt.groupby(df["card_id"]).cumsum() - amt
    df["card_mean_amt_before"] = prev_sum / df["card_n_before"].replace(0, np.nan)
    df["amt_vs_card_mean"] = amt / df["card_mean_amt_before"]

    # number of this card's payments in the last 1 hour / 24 hours, BEFORE this one
    df["n_last_1h"] = count_in_window(df, 3600)
    df["n_last_24h"] = count_in_window(df, 86400)

    return df


def count_in_window(df, seconds):
    """For each payment at time t, count the SAME card's payments in [t - seconds, t).

    Trick: give every payment one number, key = card_number * BIG + time.
    BIG is larger than any time value, so after sorting all payments of a card
    sit together, in time order. np.searchsorted then finds, for each payment,
    where "t - seconds" and "t" would fall in that sorted list. The gap between
    the two positions = how many earlier payments of the card are in the window.
    Payments at exactly time t (including itself) are NOT counted.
    """
    BIG = 10**9  # TransactionDT is at most ~1.6e7, so this keeps cards apart
    card_num = pd.factorize(df["card_id"])[0].astype("int64")
    key = card_num * BIG + df["TransactionDT"].to_numpy().astype("int64")

    order = np.argsort(key, kind="mergesort")
    sorted_key = key[order]
    start = np.searchsorted(sorted_key, sorted_key - seconds, side="left")
    now = np.searchsorted(sorted_key, sorted_key, side="left")

    counts = np.empty(len(df), dtype="int64")
    counts[order] = now - start  # put results back in the original row order
    return counts


def build_features(df):
    df = add_basic_features(df)
    df = add_card_id(df)
    df = add_velocity_features(df)
    return df
