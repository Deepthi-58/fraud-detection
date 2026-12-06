import pandas as pd
from src.split import time_split


def make_df():
    # tiny fake dataset: 10 days, 5 payments per day
    dt = [d * 86400 + s for d in range(1, 11) for s in range(0, 50000, 10000)]
    df = pd.DataFrame({"TransactionDT": dt})
    df["day"] = df["TransactionDT"] // 86400
    return df


def test_no_rows_lost():
    df = make_df()
    tr, va, te = time_split(df)
    assert len(tr) + len(va) + len(te) == len(df)


def test_each_day_in_one_split_only():
    tr, va, te = time_split(make_df())
    assert set(tr.day).isdisjoint(va.day)
    assert set(va.day).isdisjoint(te.day)
    assert set(tr.day).isdisjoint(te.day)


def test_past_before_future():
    tr, va, te = time_split(make_df())
    assert tr.day.max() < va.day.min()
    assert va.day.max() < te.day.min()