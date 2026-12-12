"""Day 11: everything needed to USE the model, outside a notebook.

Three pieces:
1. train_final_model(): train the final model (Day 9's model C: Day 5 features +
   graph features), and save it as ONE file (the "bundle"), together with a small
   demo set of recent payments for the dashboard.
2. FraudScorer: load the bundle and score payments -> probability, risk band,
   decision (Day 6 expected-cost rule) and plain-English reasons (Day 6 SHAP).
3. FraudService: what the API and the dashboard call. Scorer + demo payments +
   review queues (Day 7/8 strategies) + analyst feedback log.

The API (api/main.py) and the dashboard (app/) contain NO model logic: they only
call FraudService. One place for the logic = no copies that drift apart.
"""
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.decision import COSTS, expected_cost_rule
from src.explain import READABLE, shap_values
from src.graph import GRAPH_FEATURES, GRAPH_READABLE
from src.metrics import evaluate
from src.model_data import (CATEGORICAL, ENGINEERED, FREQ_ENCODE, RAW_NUMERIC, fit_categories,
                            fit_frequency_maps, make_lgbm_matrix)
from src.simulator import choose_reviews, hybrid_queue

MODEL_VERSION = "1.0.0"
READABLE_ALL = {**READABLE, **GRAPH_READABLE}

# the columns a payment needs to be scored (anything missing is treated as unknown)
INPUT_COLUMNS = list(dict.fromkeys(RAW_NUMERIC + ENGINEERED + GRAPH_FEATURES + CATEGORICAL + FREQ_ENCODE))
# extra columns kept in the demo set, for display only (never used for scoring)
DISPLAY_COLUMNS = ["TransactionID", "TransactionDT", "day", "isFraud", "uid", "ring_id_final"]


# ---------------------------------------------------------------- 1. train + save
def train_final_model(feats, out_path="../models/fraud_model.joblib",
                      demo_path="../data/demo_payments.parquet", demo_days=14):
    """Train on days 1-100 (early stopping on 101-140), report the test score
    (141-182), save the bundle, and save the last `demo_days` test days as demo data.
    Returns the test metrics."""
    from src.models import score_lgbm, train_lgbm
    from src.split import time_split

    train, valid, test = time_split(feats)
    maps, cats = fit_frequency_maps(train), fit_categories(train)
    X_tr, X_va, X_te = (make_lgbm_matrix(d, maps, cats, GRAPH_FEATURES) for d in (train, valid, test))
    model = train_lgbm(X_tr, train["isFraud"].to_numpy(), X_va, valid["isFraud"].to_numpy())
    scores = score_lgbm(model, X_te)
    metrics = evaluate("final", test["isFraud"].to_numpy(), scores, test["TransactionAmt"].to_numpy())
    metrics.pop("model")

    bundle = {
        "model": model, "freq_maps": maps, "categories": cats, "extra": list(GRAPH_FEATURES),
        "version": MODEL_VERSION, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_days": [int(train.day.min()), int(train.day.max())],
        "test_days": [int(test.day.min()), int(test.day.max())],
        "test_metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "n_features": int(X_tr.shape[1]), "costs": dict(COSTS),
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    joblib.dump(bundle, out_path)

    demo = test[test["day"] > test["day"].max() - demo_days]
    keep = [c for c in DISPLAY_COLUMNS + INPUT_COLUMNS if c in demo.columns]
    os.makedirs(os.path.dirname(demo_path) or ".", exist_ok=True)
    demo[keep].reset_index(drop=True).to_parquet(demo_path)
    return bundle["test_metrics"]


# ---------------------------------------------------------------- 2. scoring
def risk_band(p):
    """Simple bands for humans. The decision itself uses the cost rule, not the band."""
    p = np.asarray(p, dtype="float64")
    return np.select([p >= 0.5, p >= 0.1], ["High", "Medium"], "Low")


class FraudScorer:
    def __init__(self, bundle):
        self.bundle = bundle
        self.model = bundle["model"]

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))

    def matrix(self, payments):
        """Payments (DataFrame) -> model matrix. Missing columns become 'unknown'."""
        df = payments.copy()
        for c in INPUT_COLUMNS:
            if c not in df.columns:
                df[c] = np.nan
        num = [c for c in RAW_NUMERIC + ENGINEERED + self.bundle["extra"]]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        return make_lgbm_matrix(df, self.bundle["freq_maps"], self.bundle["categories"], self.bundle["extra"])

    def probabilities(self, payments):
        return self.model.predict_proba(self.matrix(payments))[:, 1]

    def score(self, payments, reasons=True, k=3):
        """One row per payment: probability, risk band, expected loss, decision, reasons."""
        X = self.matrix(payments)
        p = self.model.predict_proba(X)[:, 1]
        amt = pd.to_numeric(payments.get("TransactionAmt", pd.Series(np.nan, index=payments.index)),
                            errors="coerce").fillna(0).to_numpy(dtype="float64")
        out = pd.DataFrame({
            "probability": p.round(4),
            "risk_band": risk_band(p),
            "expected_loss": (p * amt).round(2),
            "decision": np.where(expected_cost_rule(p, amt, self.bundle["costs"]), "Review", "Approve"),
        }, index=payments.index)
        if reasons:
            out["reasons"] = self.reasons(X, k=k)
        return out

    def reasons(self, X, k=3):
        """Top-k features pushing towards fraud, as {text, impact} for the UI."""
        values, _ = shap_values(self.model, X)
        result = []
        for idx in values.index:
            row = values.loc[idx].sort_values(ascending=False).head(k)
            result.append([{"feature": f, "text": _describe(f, X.at[idx, f]), "impact": round(float(c), 3)}
                           for f, c in row.items() if c > 0])
        return pd.Series(result, index=X.index)


# short human names for raw columns that have no sentence template
LABELS = {
    "ProductCD": "Product code", "card4": "Card network", "card6": "Card type",
    "DeviceType": "Device type", "TransactionAmt": "Amount", "dist1": "Distance (billing)",
    "P_emaildomain_freq": "Purchaser email domain popularity", "R_emaildomain_freq": "Recipient email domain popularity",
    "DeviceInfo_freq": "Device model popularity", "card1_freq": "Card number group popularity",
    "addr1_freq": "Billing region popularity", "cents": "Cents part of amount",
}


# Vesta masked most columns. Their official descriptions are only:
#   C1-C14 "counting, e.g. how many addresses are found associated with the payment card"
#   D1-D15 "timedelta, e.g. days between previous transactions"   (D1 ~ days since the card was first seen)
#   M1-M9  "match, e.g. names on card and address"
# So the reasons say what kind of signal it is, without pretending to know more.
LABELS.update({
    "card2": "Card issuer group", "card3": "Card country group", "card5": "Card category group",
    "addr2": "Billing country", "dist2": "Distance (purchaser)", "card1": "Card number group",
    "addr1": "Billing region", "P_emaildomain": "Purchaser email", "R_emaildomain": "Recipient email",
    "DeviceInfo": "Device model",
})
MATCH_WORDS = {"T": "matched", "F": "did not match"}


def _describe(feature, value):
    if feature in READABLE_ALL and not pd.isna(value) and not isinstance(value, str):
        return READABLE_ALL[feature].format(v=float(value))
    kind, num = feature[:1], feature[1:]
    if num.isdigit() and kind in "CDM":
        if pd.isna(value):
            return {"C": f"Linked-items count C{num} unknown", "D": f"Time gap D{num} unknown",
                    "M": f"Match check M{num} not done"}[kind]
        if kind == "C":
            return f"{float(value):,.0f} linked items (count C{num}, e.g. addresses tied to the card)"
        if kind == "D":
            if num == "1":
                return f"card first seen {float(value):,.0f} days ago (D1)"
            return f"{float(value):,.0f} days since an earlier event (time gap D{num})"
        if str(value) in MATCH_WORDS:
            return f"Match check M{num}: {MATCH_WORDS[str(value)]}"
        return f"Match check M{num}: type {value}"
    name = LABELS.get(feature, feature)
    if pd.isna(value):
        return f"{name} not available"
    if isinstance(value, (int, float, np.floating, np.integer)):
        return f"{name}: {float(value):,.3g}"
    return f"{name}: {value}"


# ---------------------------------------------------------------- 3. the service
QUEUE_MODES = {"prob": "Highest probability", "loss": "Highest expected loss",
               "hybrid": "Hybrid (half each)"}


class FraudService:
    """Scorer + demo payments + review queues + feedback log."""

    def __init__(self, model_path, demo_path, feedback_path):
        self.scorer = FraudScorer.load(model_path)
        self.demo = pd.read_parquet(demo_path)
        self.feedback_path = feedback_path
        # score every demo payment once (fast: no reasons yet)
        p = self.scorer.probabilities(self.demo)
        amt = self.demo["TransactionAmt"].astype("float64").to_numpy()
        self.demo["probability"] = p
        self.demo["expected_loss"] = p * amt
        self.demo["decision"] = np.where(expected_cost_rule(p, amt, self.scorer.bundle["costs"]),
                                         "Review", "Approve")
        self.demo["risk_band"] = risk_band(p)

    # -- information
    def model_info(self):
        b = self.scorer.bundle
        return {k: b[k] for k in ["version", "trained_at", "train_days", "test_days",
                                  "test_metrics", "n_features", "costs"]}

    def days(self):
        return sorted(int(d) for d in self.demo["day"].unique())

    def day_summary(self):
        """One row per demo day: volume, alerts, expected and actual fraud."""
        d = self.demo
        g = d.groupby("day")
        out = pd.DataFrame({
            "payments": g.size(),
            "alerts": g["decision"].apply(lambda s: int((s == "Review").sum())),
            "high_risk": g["risk_band"].apply(lambda s: int((s == "High").sum())),
            "expected_fraud_$": g["expected_loss"].sum().round(2),
            "volume_$": g["TransactionAmt"].sum().round(2),
            "actual_frauds": g["isFraud"].sum(),
        })
        out.index = out.index.astype(int)
        return out.reset_index()

    # -- queues
    def queue(self, day, budget=0.01, mode="prob"):
        """The payments analysts should review on `day`, best first, with reasons."""
        today = self.demo[self.demo["day"] == day]
        if today.empty:
            return today.assign(reasons=[])
        p = today["probability"].to_numpy()
        amt = today["TransactionAmt"].astype("float64").to_numpy()
        if mode == "hybrid":
            picked = hybrid_queue(p, amt, budget, 0.5)
        else:
            picked = choose_reviews(p * amt if mode == "loss" else p, budget)
        q = today[picked].copy()
        q = q.sort_values("expected_loss" if mode == "loss" else "probability", ascending=False)
        q["reasons"] = self.scorer.reasons(self.scorer.matrix(q)).values
        q["verdict"] = q["TransactionID"].map(self.verdicts())
        return q

    def payment(self, transaction_id):
        row = self.demo[self.demo["TransactionID"] == transaction_id]
        if row.empty:
            return None
        row = row.copy()
        row["reasons"] = self.scorer.reasons(self.scorer.matrix(row), k=5).values
        return row.iloc[0]

    def related(self, transaction_id, limit=20):
        """Other demo payments of the same customer or the same ring."""
        row = self.demo[self.demo["TransactionID"] == transaction_id]
        if row.empty:
            return self.demo.iloc[0:0]
        r = row.iloc[0]
        same = (self.demo["uid"] == r["uid"])
        if "ring_id_final" in self.demo:
            same |= (self.demo["ring_id_final"] == r["ring_id_final"]) & (r["ring_uids"] > 1)
        rel = self.demo[same & (self.demo["TransactionID"] != transaction_id)]
        return rel.sort_values("TransactionDT", ascending=False).head(limit)

    def score(self, payments, k=3):
        return self.scorer.score(pd.DataFrame(payments), reasons=True, k=k)

    # -- analyst feedback
    def add_feedback(self, transaction_id, verdict, analyst="analyst", note=""):
        if verdict not in ("fraud", "legit"):
            raise ValueError("verdict must be 'fraud' or 'legit'")
        row = pd.DataFrame([{"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "TransactionID": int(transaction_id), "verdict": verdict,
                             "analyst": analyst, "note": note}])
        os.makedirs(os.path.dirname(self.feedback_path) or ".", exist_ok=True)
        row.to_csv(self.feedback_path, mode="a", index=False,
                   header=not os.path.exists(self.feedback_path))
        return row.iloc[0].to_dict()

    def feedback(self):
        if not os.path.exists(self.feedback_path):
            return pd.DataFrame(columns=["timestamp", "TransactionID", "verdict", "analyst", "note"])
        return pd.read_csv(self.feedback_path)

    def verdicts(self):
        """Latest verdict per payment."""
        fb = self.feedback()
        if fb.empty:
            return {}
        return fb.groupby("TransactionID")["verdict"].last().to_dict()

    # -- rings (investigation view)
    def rings(self, limit=20):
        """Device-linked rings seen in the demo period, riskiest first.
        Uses ring_id_final, so it's an INVESTIGATION view of the past, not a model input."""
        d = self.demo[self.demo.get("ring_uids", pd.Series(1, index=self.demo.index)) > 1]
        if d.empty or "ring_id_final" not in d:
            return pd.DataFrame(columns=["ring_id", "customers", "payments", "mean_probability",
                                         "alerts", "known_frauds_max", "volume_$"])
        g = d.groupby("ring_id_final")
        out = pd.DataFrame({
            "customers": g["uid"].nunique(),
            "payments": g.size(),
            "mean_probability": g["probability"].mean().round(4),
            "alerts": g["decision"].apply(lambda s: int((s == "Review").sum())),
            "known_frauds_max": g["ring_fraud_known"].max() if "ring_fraud_known" in d else 0,
            "volume_$": g["TransactionAmt"].sum().round(2),
        })
        out = out[out["customers"] > 1].sort_values(["mean_probability", "payments"], ascending=False)
        out.index.name = "ring_id"
        return out.head(limit).reset_index()
