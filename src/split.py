"""Time-based train/validation/test split on whole-day boundaries."""
import pandas as pd


def time_split(df, train_frac=0.6, valid_frac=0.2):
    """Split by time so that every day belongs to exactly one split.

    Rows are sorted by TransactionDT. The cut points are chosen near
    60% / 80% of the rows, then moved to the start of that day.
    """
    df = df.sort_values("TransactionDT")
    n = len(df)
    train_end = df["day"].iloc[int(train_frac * n)]                 # first day of valid
    valid_end = df["day"].iloc[int((train_frac + valid_frac) * n)]  # first day of test

    train = df[df["day"] < train_end]
    valid = df[(df["day"] >= train_end) & (df["day"] < valid_end)]
    test = df[df["day"] >= valid_end]
    return train, valid, test