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


def count_in_window(df, seconds, key="card_id"):
    """For each payment at time t, count the SAME card's payments in [t - seconds, t).

    Trick: give every payment one number, key = card_number * BIG + time.
    BIG is larger than any time value, so after sorting all payments of a card
    sit together, in time order. np.searchsorted then finds, for each payment,
    where "t - seconds" and "t" would fall in that sorted list. The gap between
    the two positions = how many earlier payments of the card are in the window.
    Payments at exactly time t (including itself) are NOT counted.
    """
    BIG = 10**9  # TransactionDT is at most ~1.6e7, so this keeps cards apart
    card_num = pd.factorize(df[key])[0].astype("int64")
    key = card_num * BIG + df["TransactionDT"].to_numpy().astype("int64")

    order = np.argsort(key, kind="mergesort")
    sorted_key = key[order]
    start = np.searchsorted(sorted_key, sorted_key - seconds, side="left")
    now = np.searchsorted(sorted_key, sorted_key, side="left")

    counts = np.empty(len(df), dtype="int64")
    counts[order] = now - start  # put results back in the original row order
    return counts


# ---------------------------------------------------------------- Day 4

def add_uid(df):
    """A sharper customer ID: card1 + addr1 + the day the account was opened.

    D1 = "days since the card/account started" (a hidden Vesta field).
    day - D1 = the account's START day, which stays the same for every
    payment of the same account. Two different people who share card1 and
    addr1 usually have different start days, so this splits them apart.
    """
    df = df.copy()
    start_day = (df["day"] - df["D1"]).fillna(-1).round().astype("int64")
    parts = df[["card1", "addr1"]].fillna(-1).astype("int64").astype(str)
    df["uid"] = parts["card1"] + "_" + parts["addr1"] + "_" + start_day.astype(str)
    return df


def add_uid_features(df):
    """History features for the sharper uid (past payments only)."""
    df = df.sort_values("TransactionDT", kind="mergesort").copy()
    g = df.groupby("uid", sort=False)
    amt = df["TransactionAmt"].astype("float64")

    df["uid_n_before"] = g.cumcount()
    df["uid_secs_since_prev"] = df["TransactionDT"] - g["TransactionDT"].shift(1)
    df["uid_n_last_24h"] = count_in_window(df, 86400, key="uid")

    # mean and standard deviation of the uid's EARLIER amounts
    n = df["uid_n_before"].replace(0, np.nan)
    prev_sum = amt.groupby(df["uid"]).cumsum() - amt
    prev_sq = (amt ** 2).groupby(df["uid"]).cumsum() - amt ** 2
    mean = prev_sum / n
    var = (prev_sq / n - mean ** 2).clip(lower=0)
    df["uid_mean_amt_before"] = mean
    df["uid_std_amt_before"] = np.sqrt(var)
    df["uid_amt_vs_mean"] = amt / mean
    return df


def add_distinct_before(df, key, col, name):
    """How many DIFFERENT values of `col` this key used before this payment,
    and whether this payment uses a value never seen before for this key.

    Example: key = uid, col = P_emaildomain -> "how many different email
    domains has this customer used so far?" Missing values count as one value.
    """
    df = df.sort_values("TransactionDT", kind="mergesort").copy()
    val = df[col].astype(object).fillna("MISSING").astype(str)
    first_time = ~pd.DataFrame({"k": df[key], "v": val}).duplicated()
    seen_before = first_time.astype(int).groupby(df[key]).cumsum() - first_time.astype(int)
    df[f"{name}_distinct_before"] = seen_before
    # new value for a key that already has history = suspicious change
    has_history = df.groupby(key, sort=False).cumcount() > 0
    df[f"{name}_is_new"] = (first_time & has_history).astype(int)
    return df


def build_features(df):
    df = add_basic_features(df)
    df = add_card_id(df)
    df = add_velocity_features(df)
    if "D1" in df.columns:  # Day 4 features (skipped for tiny test data without D1)
        df = add_uid(df)
        df = add_uid_features(df)
        df = add_distinct_before(df, "uid", "P_emaildomain", "uid_email")
        df = add_distinct_before(df, "uid", "DeviceInfo", "uid_device")
    return df
