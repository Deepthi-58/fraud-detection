# The online fraud app: FastAPI serves the API (/api/...) and the React site (/).
FROM python:3.10-slim

# LightGBM needs the OpenMP library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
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

ENV FRAUD_MODEL_PATH=/home/user/app/models/fraud_model.joblib \
    FRAUD_DEMO_PATH=/home/user/app/data/demo_synthetic.parquet \
    FRAUD_FEEDBACK_PATH=/tmp/feedback.csv \
    FRAUD_DEMO_LABEL="Synthetic demo data"

# Render tells the app which port to use in $PORT; 7860 when run on your laptop
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
