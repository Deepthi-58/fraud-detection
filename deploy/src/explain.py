"""SHAP explanations: WHY did the model flag this payment?

SHAP gives every feature a contribution for every payment:
  model output (log-odds) = base value + sum of all feature contributions
A positive contribution pushes towards "fraud", a negative one towards "normal".
LightGBM can compute exact SHAP values itself (pred_contrib=True).
"""
import numpy as np
import pandas as pd

# plain-language templates for the features an analyst can understand
READABLE = {
    "secs_since_prev": "{v:.0f} seconds since this card's previous payment",
    "uid_secs_since_prev": "{v:.0f} seconds since this customer's previous payment",
    "n_last_1h": "{v:.0f} payments by this card in the last hour",
    "n_last_24h": "{v:.0f} payments by this card in the last 24 hours",
    "uid_n_last_24h": "{v:.0f} payments by this customer in the last 24 hours",
    "amt_vs_card_mean": "amount is {v:.1f}x this card's usual amount",
    "uid_amt_vs_mean": "amount is {v:.1f}x this customer's usual amount",
    "card_n_before": "card has {v:.0f} earlier payments",
    "uid_n_before": "customer has {v:.0f} earlier payments",
    "uid_device_is_new": "new device for this customer (flag={v:.0f})",
    "uid_email_is_new": "new email domain for this customer (flag={v:.0f})",
    "TransactionAmt": "amount ${v:,.2f}",
    "has_identity": "device/identity data present (flag={v:.0f})",
    "hour": "hour of day {v:.0f}",
}


def shap_values(model, X):
    """Returns a DataFrame of SHAP contributions (same shape as X) and the base value."""
    contrib = model.predict(X, pred_contrib=True)
    values = pd.DataFrame(contrib[:, :-1], index=X.index, columns=X.columns)
    return values, float(contrib[0, -1])


def describe(feature, value):
    if pd.isna(value):
        return f"{feature} is missing"
    if feature in READABLE and not isinstance(value, str):
        return READABLE[feature].format(v=float(value))
    return f"{feature} = {value}"


def top_reasons(values, X, k=3):
    """For each payment: the k features that pushed hardest towards fraud."""
    reasons = []
    for idx in values.index:
        row = values.loc[idx].sort_values(ascending=False).head(k)
        reasons.append([f"{describe(f, X.at[idx, f])} (+{c:.2f})" for f, c in row.items() if c > 0])
    return pd.Series(reasons, index=values.index, name="top_reasons")


def global_importance(values):
    """Average absolute SHAP contribution per feature = overall importance."""
    return values.abs().mean().sort_values(ascending=False)
