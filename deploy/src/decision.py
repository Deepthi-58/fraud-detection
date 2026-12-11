"""From scores to decisions.

1. Calibration: make scores behave like real probabilities.
2. Costs: put a dollar value on every outcome (stated ASSUMPTIONS).
3. Policies: decide which payments analysts review, and compare them by money.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score

# These are ASSUMPTIONS, not facts. Always say so, and test other values.
COSTS = {
    "review": 5.0,      # analyst time to check one flagged payment ($)
    "friction": 10.0,   # extra cost when a GOOD customer is flagged (delay, annoyance)
    "chargeback": 15.0, # fee paid on top of the stolen amount when fraud is missed
}


# ---------------------------------------------------------------- calibration
def fit_calibrator(scores, y):
    """Isotonic calibration: learns a step-shaped, always-increasing curve that
    maps a raw score to the real fraud rate seen for payments with that score."""
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    cal.fit(np.asarray(scores, dtype="float64"), np.asarray(y))
    return cal


def reliability_table(y, probs, n_bins=10):
    """Put payments into 10 equal-size groups by predicted probability and compare
    the average prediction with the real fraud rate. Well calibrated = close."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(probs, dtype="float64")})
    df["group"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("group").agg(predicted=("p", "mean"), actual=("y", "mean"),
                                   count=("y", "size")).round(4)


def brier(y, probs):
    """Mean squared error between probability and outcome. Lower = better calibrated."""
    return float(np.mean((np.asarray(probs, dtype="float64") - np.asarray(y)) ** 2))


# ---------------------------------------------------------------- costs
def outcome_costs(y, flagged, amounts, costs=COSTS):
    """Dollars lost for one set of decisions.
    caught fraud: review cost | false alarm: review + friction |
    missed fraud: amount + chargeback | approved good payment: 0"""
    y = np.asarray(y).astype(bool)
    f = np.asarray(flagged).astype(bool)
    amt = np.asarray(amounts, dtype="float64")
    caught, false_alarm, missed = f & y, f & ~y, ~f & y
    review = f.sum() * costs["review"]
    friction = false_alarm.sum() * costs["friction"]
    loss = amt[missed].sum() + missed.sum() * costs["chargeback"]
    return {
        "flagged": int(f.sum()), "caught": int(caught.sum()),
        "false_alarms": int(false_alarm.sum()), "missed": int(missed.sum()),
        "fraud_$_caught": float(amt[caught].sum()), "fraud_$_missed": float(amt[missed].sum()),
        "total_cost_$": float(review + friction + loss),
    }


# ---------------------------------------------------------------- policies
def expected_cost_rule(probs, amounts, costs=COSTS):
    """Flag when the expected loss of approving is bigger than the expected cost of reviewing:

        p * (amount + chargeback)  >  review + (1 - p) * friction

    Big payments get reviewed at a lower probability than small ones.
    Only valid if p is a real probability, which is why we calibrate first."""
    p = np.asarray(probs, dtype="float64")
    amt = np.asarray(amounts, dtype="float64")
    return p * (amt + costs["chargeback"]) > costs["review"] + (1 - p) * costs["friction"]


def _grid(scores):
    return np.unique(np.quantile(scores, np.linspace(0.80, 0.9995, 300)))


def best_cost_threshold(y, scores, amounts, costs=COSTS):
    """One score threshold for everyone, chosen for the lowest total cost."""
    grid = _grid(scores)
    totals = [outcome_costs(y, scores >= t, amounts, costs)["total_cost_$"] for t in grid]
    return float(grid[int(np.argmin(totals))])


def best_f1_threshold(y, scores):
    """The threshold with the best F1 (balances precision and recall, ignores money)."""
    grid = _grid(scores)
    return float(grid[int(np.argmax([f1_score(y, scores >= t) for t in grid]))])


def policy_table(y, amounts, policies, n_days, costs=COSTS):
    """policies: dict name -> True/False array of flagged payments."""
    base = outcome_costs(y, np.zeros(len(y), bool), amounts, costs)["total_cost_$"]
    rows = []
    for name, flagged in policies.items():
        r = outcome_costs(y, flagged, amounts, costs)
        r["policy"] = name
        r["alerts_per_day"] = r["flagged"] / n_days
        r["saved_$"] = base - r["total_cost_$"]
        r["saved_%"] = 100 * r["saved_$"] / base
        rows.append(r)
    cols = ["policy", "flagged", "alerts_per_day", "caught", "false_alarms", "missed",
            "fraud_$_caught", "fraud_$_missed", "total_cost_$", "saved_$", "saved_%"]
    return pd.DataFrame(rows)[cols].set_index("policy").round(1)


def capacity_curve(y, ranking_score, amounts, rates=(0.005, 0.01, 0.02, 0.05)):
    """If analysts can review only the top `rate` of payments, how much fraud
    (count and dollars) do they catch?"""
    y = np.asarray(y)
    amt = np.asarray(amounts, dtype="float64")
    order = np.argsort(-np.asarray(ranking_score), kind="mergesort")
    rows = []
    for r in rates:
        top = order[:max(1, int(np.ceil(r * len(y))))]
        rows.append({"review_rate": f"{r:.1%}",
                     "fraud_caught_%": 100 * y[top].sum() / y.sum(),
                     "fraud_$_caught_%": 100 * (amt[top] * y[top]).sum() / (amt * y).sum()})
    return pd.DataFrame(rows).set_index("review_rate").round(1)
