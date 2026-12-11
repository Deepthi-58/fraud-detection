"""Fraud metrics. Accuracy is never used: with 3.5% fraud, "always say normal"
is 96.5% accurate and catches nothing."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def top_k_mask(scores, rate):
    """True for the `rate` share of payments with the highest scores
    (= what analysts would review if they can check `rate` of all payments)."""
    k = max(1, int(np.ceil(rate * len(scores))))
    top = np.argsort(-np.asarray(scores), kind="mergesort")[:k]
    mask = np.zeros(len(scores), dtype=bool)
    mask[top] = True
    return mask


def recall_at_rate(y, scores, rate):
    """Share of ALL frauds that land in the top `rate` of payments."""
    y = np.asarray(y)
    return y[top_k_mask(scores, rate)].sum() / y.sum()


def precision_at_rate(y, scores, rate):
    """Share of reviewed payments (top `rate`) that are really fraud."""
    y = np.asarray(y)
    return y[top_k_mask(scores, rate)].mean()


def value_caught_at_rate(y, scores, amounts, rate):
    """Share of the total fraud MONEY caught by reviewing the top `rate`."""
    y, amounts = np.asarray(y), np.asarray(amounts, dtype="float64")
    fraud_money = amounts * y
    return fraud_money[top_k_mask(scores, rate)].sum() / fraud_money.sum()


def evaluate(name, y, scores, amounts, rates=(0.01, 0.05)):
    row = {
        "model": name,
        "PR-AUC": average_precision_score(y, scores),
        "ROC-AUC": roc_auc_score(y, scores),
    }
    for r in rates:
        pct = f"{r:.0%}"
        row[f"recall@{pct}"] = recall_at_rate(y, scores, r)
        row[f"precision@{pct}"] = precision_at_rate(y, scores, r)
        row[f"money@{pct}"] = value_caught_at_rate(y, scores, amounts, r)
    return row


def results_table(rows):
    return pd.DataFrame(rows).set_index("model").round(4)
