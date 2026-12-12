"""Day 12 tests: MLflow names, the synthetic demo data and the deploy folder."""
import os

import joblib
import lightgbm as lgb
import pytest

from src.decision import COSTS
from src.graph import GRAPH_FEATURES
from src.model_data import fit_categories, fit_frequency_maps, make_lgbm_matrix
from src.serving import INPUT_COLUMNS, FraudScorer
from src.synthetic import make_synthetic_demo, privacy_report
from src.tracking import clean_key
from tests.test_day11 import tiny_data


@pytest.fixture
def scorer_and_data(tmp_path):
    df = tiny_data(n=1000)
    df["uid"] = [f"u{i % 200}" for i in range(len(df))]
    maps, cats = fit_frequency_maps(df), fit_categories(df)
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(
        make_lgbm_matrix(df, maps, cats, GRAPH_FEATURES), df["isFraud"])
    bundle = {"model": model, "freq_maps": maps, "categories": cats, "extra": list(GRAPH_FEATURES),
              "version": "test", "trained_at": "2026-01-01T00:00:00", "train_days": [1, 100],
              "test_days": [141, 182], "test_metrics": {"PR-AUC": 0.5}, "n_features": 89, "costs": dict(COSTS)}
    joblib.dump(bundle, tmp_path / "m.joblib")
    df.to_parquet(tmp_path / "demo.parquet")
    return FraudScorer(bundle), df, tmp_path


def test_clean_key_makes_valid_mlflow_names():
    assert clean_key("recall@1%") == "recall_at_1pct"
    assert clean_key("fraud_$_caught_%") == "fraud_usd_caught_pct"
    assert clean_key("PR-AUC") == "PR-AUC"


def test_synthetic_has_no_real_rows_and_keeps_shape(scorer_and_data):
    scorer, real, _ = scorer_and_data
    syn = make_synthetic_demo(real, scorer)
    cols = [c for c in INPUT_COLUMNS if c in real.columns]
    assert privacy_report(real, syn, cols)["exact_copies_of_real_rows"] == 0
    assert set(syn["TransactionID"]).isdisjoint(set(real["TransactionID"]))      # new ids
    assert not set(syn["uid"]) & set(real["uid"])                                # made-up customers
    assert abs(syn["isFraud"].mean() - real["isFraud"].mean()) < 0.01            # same fraud rate
    assert sorted(syn["day"].unique()) == sorted(real["day"].unique())


def test_synthetic_customers_are_consistent(scorer_and_data):
    """Every payment of one made-up customer shows the same card and email."""
    scorer, real, _ = scorer_and_data
    syn = make_synthetic_demo(real, scorer)
    assert (syn.groupby("uid")[["card1", "P_emaildomain"]].nunique() == 1).all().all()


def test_build_deploy_folder(scorer_and_data, monkeypatch):
    import scripts.build_deploy as bd
    _, _, tmp = scorer_and_data
    dist = tmp / "frontend" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<html></html>")
    monkeypatch.setattr(bd, "ROOT", str(tmp))
    for d in ("src", "api"):
        (tmp / d).mkdir()
        (tmp / d / "x.py").write_text("")
    out = tmp / "deploy"
    report = bd.build(demo_source=str(tmp / "demo.parquet"), model=str(tmp / "m.joblib"), out=str(out))
    assert report["exact_copies_of_real_rows"] == 0
    for f in ("Dockerfile", "requirements.txt", "README.md", "models/fraud_model.joblib",
              "data/demo_synthetic.parquet", "frontend/dist/index.html"):
        assert (out / f).exists(), f
    assert not (out / "data" / "demo_payments.parquet").exists()                # real data never copied
    assert "${PORT:-7860}" in (out / "Dockerfile").read_text()                   # Render sets $PORT
    (out / ".git").mkdir()                                                        # rebuild keeps deploy/.git
    bd.build(demo_source=str(tmp / "demo.parquet"), model=str(tmp / "m.joblib"), out=str(out))
    assert (out / ".git").exists()
    assert "lightgbm==" in (out / "requirements.txt").read_text()


def test_health_reports_demo_label(monkeypatch):
    from fastapi.testclient import TestClient
    import api.main as api

    class Fake:
        demo = [1, 2]
        def model_info(self):
            return {"version": "t"}
    monkeypatch.setattr(api, "_service", Fake())
    monkeypatch.setattr(api, "DEMO_LABEL", "Synthetic demo data")
    assert TestClient(api.app).get("/api/health").json()["demo_label"] == "Synthetic demo data"
