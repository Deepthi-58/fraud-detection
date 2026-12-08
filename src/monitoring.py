"""Drift monitoring: has the data changed since the model was trained?"""
import numpy as np
import pandas as pd

from src.simulator import psi


def categorical_psi(reference, current):
    """PSI for text columns: compare the share of each value (missing = its own value)."""
    ref = reference.astype(object).where(reference.notna(), "MISSING").value_counts(normalize=True)
    cur = current.astype(object).where(current.notna(), "MISSING").value_counts(normalize=True)
    cats = ref.index.union(cur.index)
    r = np.clip(ref.reindex(cats).fillna(0).to_numpy(), 1e-4, None)
    c = np.clip(cur.reindex(cats).fillna(0).to_numpy(), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def column_psi(reference, current):
    if pd.api.types.is_numeric_dtype(reference):
        return psi(reference.to_numpy(dtype="float64"), current.to_numpy(dtype="float64"))
    return categorical_psi(reference, current)


def feature_drift_table(feats, cols, ref_days=(1, 60), week_len=7):
    """Weekly PSI of each feature vs a reference period (default: the warm-up).
    Rows = features, columns = weeks after the reference period.
    PSI < 0.1 stable | 0.1-0.25 moderate shift | > 0.25 big shift"""
    days = feats["day"]
    ref = feats[(days >= ref_days[0]) & (days <= ref_days[1])]
    later = feats[days > ref_days[1]]
    week = (later["day"] - ref_days[1] - 1) // week_len
    table = {int(w): {c: column_psi(ref[c], part[c]) for c in cols} for w, part in later.groupby(week)}
    out = pd.DataFrame(table)
    out.columns.name = "week"
    return out.round(3)
