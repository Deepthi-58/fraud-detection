"""Day 12: experiment tracking with MLflow.

MLflow keeps a record of every training run: its settings ("params"), its
results ("metrics") and its files ("artifacts"), so you can compare runs in a
web page instead of scrolling through old notebook outputs.

Everything is stored locally in the project folder:
  mlflow.db   - the list of runs, params and metrics (a small SQLite database)
  mlartifacts/ - the files saved with each run (e.g. the model bundle)
Open the web page with (from the project folder):
  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
import re

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no usage pings
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACKING_URI = f"sqlite:///{os.path.join(ROOT, 'mlflow.db')}"
ARTIFACT_ROOT = os.path.join(ROOT, "mlartifacts")


def setup(experiment):
    """Point MLflow at the project's local store and select (or create) an experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment) is None:
        os.makedirs(ARTIFACT_ROOT, exist_ok=True)
        mlflow.create_experiment(experiment, artifact_location=os.path.join(ARTIFACT_ROOT, experiment.replace(" ", "_")))
    mlflow.set_experiment(experiment)


def clean_key(name):
    """MLflow names may only use letters, digits and _ - . / space.
    'recall@1%' -> 'recall_at_1pct', 'fraud_$_caught_%' -> 'fraud_usd_caught_pct'."""
    name = name.replace("@", "_at_").replace("%", "pct").replace("$", "usd")
    return re.sub(r"[^\w\-. /]", "_", name).strip("_")


def train_and_track(feats=None, out_path="../models/fraud_model.joblib", demo_path="../data/demo_payments.parquet",
                    experiment="fraud-final-model", retrain=True):
    """Day 11's train_final_model, with everything recorded in MLflow.
    retrain=False: don't train again, just record the model already saved at out_path."""
    import joblib
    from src.serving import train_final_model

    setup(experiment)
    with mlflow.start_run(run_name="graph-model-C") as run:
        if retrain:
            metrics = train_final_model(feats, out_path=out_path, demo_path=demo_path)
        bundle = joblib.load(out_path)
        if not retrain:
            metrics = bundle["test_metrics"]
        model = bundle["model"]
        params = model.get_params()
        mlflow.log_params({
            "algorithm": "LightGBM", "learning_rate": params["learning_rate"], "num_leaves": params["num_leaves"],
            "max_trees": params["n_estimators"], "trees_used": model.best_iteration_ or params["n_estimators"],
            "n_features": bundle["n_features"], "graph_features": len(bundle["extra"]),
            "train_days": f"{bundle['train_days'][0]}-{bundle['train_days'][1]}",
            "test_days": f"{bundle['test_days'][0]}-{bundle['test_days'][1]}",
            "label_delay_days": 14, "model_version": bundle["version"],
        })
        mlflow.log_metrics({clean_key(f"test_{k}"): v for k, v in metrics.items()})
        mlflow.log_artifact(out_path, artifact_path="model")
        # top features, so the run page shows what the model relies on
        imp = pd.Series(model.feature_importances_, index=model.feature_name_).sort_values(ascending=False)
        imp_path = os.path.join(os.path.dirname(out_path), "feature_importance.csv")
        imp.rename("splits").to_csv(imp_path)
        mlflow.log_artifact(imp_path, artifact_path="model")
        mlflow.set_tags({"stage": "final", "day": "12"})
        return run.info.run_id, metrics


def log_table(csv_path, experiment, name_col, tags=None):
    """Record each row of an earlier results table (Days 5, 9, 10) as its own run,
    so all past experiments can be compared in one place.
    Columns that hold numbers become metrics; the name column becomes the run name."""
    setup(experiment)
    table = pd.read_csv(csv_path)
    if name_col not in table.columns:          # e.g. a table saved with the names as its index
        table = table.rename(columns={table.columns[0]: name_col})
    ids = []
    for _, row in table.iterrows():
        with mlflow.start_run(run_name=str(row[name_col])) as run:
            numbers = {clean_key(k): float(v) for k, v in row.items()
                       if k != name_col and pd.api.types.is_number(v) and pd.notna(v)}
            mlflow.log_metrics(numbers)
            mlflow.set_tags({"source": os.path.basename(csv_path), **(tags or {})})
            ids.append(run.info.run_id)
    return ids


def runs(experiment):
    """All runs of an experiment as a table (same as the MLflow web page)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.search_runs(experiment_names=[experiment])
