import numpy as np
import pandas as pd
from src.features import build_features


def make_df():
    # Two different people share card1=111 and addr1=5, but opened their
    # accounts on different days (start day 0 vs start day 3).
    rows = [
        # id, time(s),  amt,  card1, D1, email,        device
        (1, 1 * 86400,  100.0, 111,   1, "gmail.com",   "iOS"),      # person X, start day 0
        (2, 2 * 86400,  300.0, 111,   2, "gmail.com",   "iOS"),      # person X
        (3, 4 * 86400,   20.0, 111,   1, "yahoo.com",   "Windows"),  # person Y, start day 3
        (4, 5 * 86400,   50.0, 111,   5, "hotmail.com", "iOS"),      # person X, NEW email
        (5, 5 * 86400 + 60, 10.0, 111, 5, None,         "Android"),  # person X, missing email, new device
    ]
    df = pd.DataFrame(rows, columns=["TransactionID", "TransactionDT", "TransactionAmt",
                                     "card1", "D1", "P_emaildomain", "DeviceInfo"])
    df["day"] = df["TransactionDT"] // 86400
    for c in ["card2", "card3", "card5"]:
        df[c] = 1
    df["addr1"] = 5
    return df


def get(f, tid, col):
    return f.loc[f.TransactionID == tid, col].iloc[0]


def test_uid_separates_people():
    f = build_features(make_df())
    # same card_id for everyone (same card1..addr1) ...
    assert f["card_id"].nunique() == 1
    # ... but the start day splits person X (day 0) from person Y (day 3)
    assert get(f, 1, "uid") == get(f, 2, "uid") == get(f, 4, "uid") == get(f, 5, "uid")
    assert get(f, 3, "uid") != get(f, 1, "uid")


def test_uid_history_values():
    f = build_features(make_df())
    assert get(f, 4, "uid_n_before") == 2              # payments 1 and 2
    assert get(f, 4, "uid_mean_amt_before") == 200.0   # (100 + 300) / 2
    assert get(f, 4, "uid_std_amt_before") == 100.0
    assert get(f, 3, "uid_n_before") == 0              # person Y is new
    assert get(f, 5, "uid_secs_since_prev") == 60


def test_distinct_before_and_is_new():
    f = build_features(make_df())
    assert get(f, 1, "uid_email_distinct_before") == 0
    assert get(f, 1, "uid_email_is_new") == 0          # first payment ever: no history, not "new"
    assert get(f, 2, "uid_email_is_new") == 0          # same gmail again
    assert get(f, 4, "uid_email_distinct_before") == 1  # had only gmail before
    assert get(f, 4, "uid_email_is_new") == 1          # hotmail is new for this person
    assert get(f, 5, "uid_device_is_new") == 1         # Android is new
    assert get(f, 5, "uid_email_distinct_before") == 2  # gmail, hotmail


def test_day4_no_future_leakage():
    df = make_df()
    cols = ["uid_n_before", "uid_secs_since_prev", "uid_n_last_24h", "uid_mean_amt_before",
            "uid_std_amt_before", "uid_email_distinct_before", "uid_email_is_new",
            "uid_device_distinct_before", "uid_device_is_new"]
    full = build_features(df).set_index("TransactionID")[cols]
    cut = build_features(df[df.TransactionDT < 5 * 86400]).set_index("TransactionID")[cols]
    pd.testing.assert_frame_equal(full.loc[cut.index], cut)
