# Fraud detection review app

LightGBM model with customer-history and graph ("fraud ring") features, served by FastAPI
with a React dashboard: daily review queue, payment lookup with reasons, scoring form,
model performance and fraud rings.

**Live demo, data note:** the model was trained on the IEEE-CIS Fraud Detection data (Kaggle). That
data may not be redistributed, so this demo shows *synthetic* payments: every column was
shuffled inside groups of similar payments, ids are made up, and no row is a real payment.

Source code: https://github.com/Deepthi-58/fraud-detection
