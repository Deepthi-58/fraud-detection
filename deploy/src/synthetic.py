"""Day 12: a privacy-safe demo dataset for the public website.

Why: the Kaggle competition rules do not allow sharing the IEEE-CIS data itself.
The online demo therefore must not contain real rows. We build a *synthetic* set:

1. Score the real demo payments with the model and cut them into groups
   ("strata") of similar payments: risk decile x ProductCD x isFraud.
2. Inside each group, shuffle every column on its own. A synthetic row takes its
   amount from one real payment, its card type from another, its device from a
   third... so no synthetic row is a real payment, but each column keeps a
   realistic spread, and fraud payments still look risky to the model.
3. Customer and ring ids are replaced by made-up names (cust_00001, ring_0001), and
   payments of one made-up customer get the same card/address/email again, so the
   "related payments" and "rings" pages still make sense.
4. New TransactionIDs (starting at 9_000_000) so nothing points back to Kaggle.
The days and times stay as they were (they are just a calendar).
"""
import numpy as np
import pandas as pd

# columns that describe "who" pays: made identical inside one made-up customer
CUSTOMER_COLUMNS = ["card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "P_emaildomain"]
DEVICE_COLUMNS = ["DeviceInfo", "DeviceType"]
MIN_GROUP = 50
KEEP_IN_PLACE = ["TransactionDT", "day", "hour", "dow", "uid", "ring_id_final"]


def make_synthetic_demo(demo, scorer, seed=0, first_id=9_000_000):
    rng = np.random.default_rng(seed)
    real = demo.reset_index(drop=True)
    risk = scorer.probabilities(real)
    decile = pd.qcut(pd.Series(risk).rank(method="first"), 10, labels=False)
    fine = decile.astype(str) + "|" + real["ProductCD"].astype(str) + "|" + real["isFraud"].astype(str)
    coarse = decile.astype(str) + "|" + real["isFraud"].astype(str)
    # tiny groups can't be shuffled well -> use the coarser group for them
    strata = np.where(fine.map(fine.value_counts()) >= MIN_GROUP, fine, coarse)
    strata = np.where(pd.Series(strata).map(pd.Series(strata).value_counts()) >= MIN_GROUP,
                      strata, real["isFraud"].astype(str))

    syn = real.copy()
    shuffle_cols = [c for c in real.columns if c not in KEEP_IN_PLACE + ["TransactionID"]]
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        for c in shuffle_cols:
            syn.loc[idx, c] = real.loc[rng.permutation(idx), c].to_numpy()

    # made-up customers: the first payment of each customer sets its card/address/email
    cust_codes, cust_index = np.unique(real["uid"].astype(str), return_inverse=True)
    order = rng.permutation(len(cust_codes))                    # names don't follow the real order
    syn["uid"] = [f"cust_{order[i] + 1:05d}" for i in cust_index]
    cols = [c for c in CUSTOMER_COLUMNS if c in syn.columns]
    syn[cols] = syn.groupby("uid")[cols].transform("first")

    # made-up rings: one shared device per ring of 2+ customers
    ring = real["ring_id_final"]
    ring_codes, ring_index = np.unique(ring.astype(str), return_inverse=True)
    syn["ring_id_final"] = ring_index + 1
    dev = [c for c in DEVICE_COLUMNS if c in syn.columns]
    multi = syn.groupby("ring_id_final")["uid"].transform("nunique") > 1
    syn.loc[multi, dev] = syn.loc[multi].groupby("ring_id_final")[dev].transform("first")

    # safety net: drop any row that by chance equals a real payment
    check = [c for c in real.columns if c not in KEEP_IN_PLACE + ["TransactionID", "isFraud"]]
    real_rows = set(map(tuple, real[check].astype(str).to_numpy()))
    syn = syn[[tuple(r) not in real_rows for r in syn[check].astype(str).to_numpy()]].reset_index(drop=True)

    syn["TransactionID"] = np.arange(first_id, first_id + len(syn))
    for c in real.columns:                                     # keep the original dtypes
        try:
            syn[c] = syn[c].astype(real[c].dtype)
        except (TypeError, ValueError):
            pass
    return syn


def privacy_report(real, syn, columns):
    """How many synthetic rows are an exact copy of a real row (should be 0),
    and the average share of columns a synthetic row has in common with the real row
    in the same position."""
    a = real[columns].astype(str).reset_index(drop=True)
    b = syn[columns].astype(str).reset_index(drop=True)
    exact = len(b.merge(a.drop_duplicates(), how="inner", on=columns))
    same_share = float((a.to_numpy() == b.to_numpy()).mean())
    return {"rows": len(syn), "exact_copies_of_real_rows": exact, "avg_share_same_as_original_row": round(same_share, 3)}
