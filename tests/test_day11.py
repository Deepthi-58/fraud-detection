"""Day 11 tests: the scoring service and the API, on a tiny model trained in the test."""
import numpy as np
import pandas as pd
import pytest
import lightgbm as lgb

from src.decision import COSTS
from src.model_data import CATEGORICAL, fit_categories, fit_frequency_maps, make_lgbm_matrix
from src.graph import GRAPH_FEATURES
from src.serving import INPUT_COLUMNS, FraudScorer, FraudService, risk_band


def tiny_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.random(n) for c in INPUT_COLUMNS if c not in CATEGORICAL})
    for c in CATEGORICAL:
        df[c] = rng.choice(["A", "B"], n)
    for c in ["P_emaildomain", "R_emaildomain", "DeviceInfo"]:
        df[c] = rng.choice(["x.com", "y.com"], n)
    df["TransactionAmt"] = rng.gamma(2, 50, n)
    df["isFraud"] = (df["uid_fraud_rate"] > 0.8).astype(int)       # learnable signal
    df["TransactionID"] = np.arange(1000, 1000 + n)
    df["TransactionDT"] = np.arange(n) * 100
    df["day"] = 170 + (np.arange(n) // 200)
    df["uid"] = [f"u{i % 50}" for i in range(n)]
    df["ring_id_final"] = np.arange(n) % 30
    df["ring_uids"] = 2.0
    return df


@pytest.fixture
def service(tmp_path):
    df = tiny_data()
    maps, cats = fit_frequency_maps(df), fit_categories(df)
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(
        make_lgbm_matrix(df, maps, cats, GRAPH_FEATURES), df["isFraud"])
    bundle = {"model": model, "freq_maps": maps, "categories": cats, "extra": list(GRAPH_FEATURES),
              "version": "test", "trained_at": "2026-01-01T00:00:00", "train_days": [1, 100],
              "test_days": [141, 182], "test_metrics": {"PR-AUC": 0.5}, "n_features": 89, "costs": dict(COSTS)}
    import joblib
    joblib.dump(bundle, tmp_path / "m.joblib")
    df.to_parquet(tmp_path / "demo.parquet")
    return FraudService(tmp_path / "m.joblib", tmp_path / "demo.parquet", str(tmp_path / "fb.csv"))


def test_risk_bands():
    assert list(risk_band([0.02, 0.2, 0.7])) == ["Low", "Medium", "High"]


def test_score_with_only_an_amount(service):
    """A payment with just an amount must still score (everything else = unknown)."""
    out = service.score([{"TransactionAmt": 50.0}])
    assert 0 <= out["probability"].iloc[0] <= 1
    assert out["decision"].iloc[0] in ("Review", "Approve")
    assert isinstance(out["reasons"].iloc[0], list)


def test_queue_respects_budget_and_order(service):
    q = service.queue(170, budget=0.05, mode="prob")
    assert len(q) == 10                                   # 5% of 200 payments
    assert q["probability"].is_monotonic_decreasing
    q_loss = service.queue(170, budget=0.05, mode="loss")
    assert q_loss["expected_loss"].is_monotonic_decreasing


def test_feedback_is_saved_and_latest_wins(service):
    service.add_feedback(1000, "fraud")
    service.add_feedback(1000, "legit")
    assert service.verdicts()[1000] == "legit"
    with pytest.raises(ValueError):
        service.add_feedback(1000, "maybe")


def test_api_endpoints(service):
    from fastapi.testclient import TestClient
    import api.main as api
    api._service = service                                # use the tiny test service
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/days").json()["days"] == [170, 171, 172]
    assert len(c.get("/queue", params={"day": 170, "budget": 0.05}).json()) == 10
    assert c.get("/queue", params={"day": 1}).status_code == 404         # unknown day
    assert c.post("/score", json={"payments": [{"TransactionAmt": -5}]}).status_code == 422
    r = c.post("/score", json={"payments": [{"TransactionAmt": 80, "ProductCD": "A"}]})
    assert r.status_code == 200 and "probability" in r.json()[0]
    assert c.post("/feedback", json={"transaction_id": 1001, "verdict": "fraud"}).status_code == 200
    assert c.get("/payments/999999").status_code == 404
    api._service = None
