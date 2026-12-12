"""Day 12: build the folder that becomes the online app (a Docker image).

Run from the project folder (venv active):
    python scripts/build_deploy.py            (keeps the last 7 demo days: fits Render's free 512 MB)
    python scripts/build_deploy.py --days 14  (all 14 demo days, needs more memory)
It creates deploy/ with:
    Dockerfile, requirements.txt, README.md, .dockerignore
    src/, api/, frontend/dist/      - the code (same as on your laptop)
    models/fraud_model.joblib       - the trained model bundle
    data/demo_synthetic.parquet     - SYNTHETIC demo payments (no real Kaggle rows)
    results/*.csv                   - the summary tables for the Performance page
deploy/ is in your main repo's .gitignore. It has its OWN small git repo (deploy/.git), which
Render builds from; rebuilding keeps that .git folder.
"""
import importlib.metadata as md
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "deploy")

# what the app needs at run time (NOT jupyter, shap, mlflow... -> smaller image)
RUNTIME_PACKAGES = ["fastapi", "uvicorn", "pydantic", "numpy", "pandas", "pyarrow",
                    "scikit-learn", "lightgbm", "joblib", "scipy"]
RESULT_TABLES = ["day9_graph_comparison.csv", "day10_final_system.csv"]

DOCKERFILE = """\
# The online fraud app: FastAPI serves the API (/api/...) and the React site (/).
FROM python:{py}-slim

# LightGBM needs the OpenMP library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

# don't run as root (safer): create a normal user and work as it
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# 1) libraries first (this layer is cached while requirements.txt is unchanged)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) then the code, model and demo data
COPY --chown=user . .

ENV FRAUD_MODEL_PATH=/home/user/app/models/fraud_model.joblib \\
    FRAUD_DEMO_PATH=/home/user/app/data/demo_synthetic.parquet \\
    FRAUD_FEEDBACK_PATH=/tmp/feedback.csv \\
    FRAUD_DEMO_LABEL="Synthetic demo data"

# Render tells the app which port to use in $PORT; 7860 when run on your laptop
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${{PORT:-7860}}"]
"""

APP_README = """\
# Fraud detection review app

LightGBM model with customer-history and graph ("fraud ring") features, served by FastAPI
with a React dashboard: daily review queue, payment lookup with reasons, scoring form,
model performance and fraud rings.

**Live demo, data note:** the model was trained on the IEEE-CIS Fraud Detection data (Kaggle). That
data may not be redistributed, so this demo shows *synthetic* payments: every column was
shuffled inside groups of similar payments, ids are made up, and no row is a real payment.

Source code: https://github.com/{github}
"""

DOCKERIGNORE = "__pycache__/\n*.pyc\n.git/\n"


def pinned_requirements():
    lines = []
    for pkg in RUNTIME_PACKAGES:
        try:
            lines.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            sys.exit(f"'{pkg}' is not installed in this venv: pip install {pkg}")
    return "\n".join(lines) + "\n"


def build(github="Deepthi-58/fraud-detection", demo_source=os.path.join(ROOT, "data", "demo_payments.parquet"),
          model=os.path.join(ROOT, "models", "fraud_model.joblib"), out=OUT, days=7):
    import pandas as pd
    from src.serving import INPUT_COLUMNS, FraudScorer
    from src.synthetic import make_synthetic_demo, privacy_report

    for need in (model, demo_source, os.path.join(ROOT, "frontend", "dist", "index.html")):
        if not os.path.exists(need):
            hint = "run 'npm run build' in frontend/" if "dist" in need else "run the Day 11 training cell"
            sys.exit(f"Missing {need} -> {hint}")

    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):                  # empty deploy/, but keep its own .git
        if name != ".git":
            path = os.path.join(out, name)
            shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(os.path.join(ROOT, "src"), os.path.join(out, "src"), ignore=ignore)
    shutil.copytree(os.path.join(ROOT, "api"), os.path.join(out, "api"), ignore=ignore)
    shutil.copytree(os.path.join(ROOT, "frontend", "dist"), os.path.join(out, "frontend", "dist"))
    os.makedirs(os.path.join(out, "models"))
    shutil.copy(model, os.path.join(out, "models", "fraud_model.joblib"))
    os.makedirs(os.path.join(out, "results"))
    for t in RESULT_TABLES:
        if os.path.exists(os.path.join(ROOT, "results", t)):
            shutil.copy(os.path.join(ROOT, "results", t), os.path.join(out, "results", t))

    # synthetic demo data (the real demo file is NOT copied)
    real = pd.read_parquet(demo_source)
    real = real[real["day"] > real["day"].max() - days]    # fewer days = less memory online
    syn = make_synthetic_demo(real, FraudScorer.load(model))
    os.makedirs(os.path.join(out, "data"))
    syn.to_parquet(os.path.join(out, "data", "demo_synthetic.parquet"))
    report = privacy_report(real, syn, [c for c in INPUT_COLUMNS if c in real.columns])

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    files = {"Dockerfile": DOCKERFILE.format(py=py), "requirements.txt": pinned_requirements(),
             "README.md": APP_README.format(github=github), ".dockerignore": DOCKERIGNORE}
    for name, text in files.items():
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7, help="how many demo days to put online")
    report = build(days=parser.parse_args().days)
    print("deploy/ is ready")
    print("privacy check:", report)
    if report["exact_copies_of_real_rows"]:
        sys.exit("Some synthetic rows equal real rows - do not publish!")
