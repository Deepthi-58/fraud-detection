"""Day 11: the fraud scoring API (FastAPI).

Run from the project folder:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page to try every endpoint.

The API holds NO model logic: it only calls src.serving.FraudService.
"""
import os
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.serving import FraudService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("FRAUD_MODEL_PATH", os.path.join(ROOT, "models", "fraud_model.joblib"))
DEMO_PATH = os.environ.get("FRAUD_DEMO_PATH", os.path.join(ROOT, "data", "demo_payments.parquet"))
# Shown in the app, so visitors know what data they see ("Synthetic demo data" online).
DEMO_LABEL = os.environ.get("FRAUD_DEMO_LABEL", "")
FEEDBACK_PATH = os.environ.get("FRAUD_FEEDBACK_PATH", os.path.join(ROOT, "data", "feedback.csv"))

app = FastAPI(title="Fraud Detection API", version="1.0.0",
              description="Scores card payments, builds analyst review queues and records analyst feedback.")
# All endpoints live on a router, mounted twice: at "/" (used by the Streamlit app and
# the /docs page) and at "/api" (used by the React frontend).
router = APIRouter()
RESULTS_DIR = os.path.join(ROOT, "results")
FRONTEND_DIST = os.path.join(ROOT, "frontend", "dist")
_service = None


def service():
    """Load the model once, on first use (keeps startup and tests fast)."""
    global _service
    if _service is None:
        _service = FraudService(MODEL_PATH, DEMO_PATH, FEEDBACK_PATH)
    return _service


# ---------------------------------------------------------------- request / response shapes
class Payment(BaseModel):
    """One payment. Only TransactionAmt is required; any other model input
    (e.g. ProductCD, card6, C1, uid_fraud_rate) may be added as an extra field.
    Fields you leave out are treated as unknown."""
    model_config = ConfigDict(extra="allow")
    TransactionAmt: float = Field(..., gt=0, description="Payment amount in USD")


class ScoreRequest(BaseModel):
    payments: list[Payment] = Field(..., min_length=1, max_length=1000)


class Feedback(BaseModel):
    transaction_id: int
    verdict: Literal["fraud", "legit"]
    analyst: str = "analyst"
    note: str = ""


def _clean(df):
    """DataFrame -> JSON-safe list of dicts (NaN -> None, numpy -> Python)."""
    df = df.replace({np.nan: None})
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in df.to_dict("records")]


# ---------------------------------------------------------------- endpoints
@router.get("/health")
def health():
    s = service()
    return {"status": "ok", "model_version": s.model_info()["version"], "demo_payments": len(s.demo),
            "demo_label": DEMO_LABEL}


@router.get("/model")
def model_info():
    return service().model_info()


@router.get("/days")
def days():
    return {"days": service().days()}


@router.get("/summary")
def summary():
    return _clean(service().day_summary())


QUEUE_COLUMNS = ["TransactionID", "day", "TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain",
                 "DeviceType", "probability", "risk_band", "expected_loss", "decision", "ring_uids",
                 "uid_fraud_known", "reasons", "verdict", "isFraud"]


@router.get("/queue")
def queue(day: int, budget: float = Query(0.01, gt=0, le=0.2),
          mode: Literal["prob", "loss", "hybrid"] = "prob"):
    s = service()
    if day not in s.days():
        raise HTTPException(404, f"day {day} not in demo data (available: {s.days()[0]}-{s.days()[-1]})")
    q = s.queue(day, budget, mode)
    return _clean(q[[c for c in QUEUE_COLUMNS if c in q.columns]])


@router.get("/payments/{transaction_id}")
def payment(transaction_id: int):
    s = service()
    row = s.payment(transaction_id)
    if row is None:
        raise HTTPException(404, "payment not found in demo data")
    related = s.related(transaction_id)
    return {"payment": _clean(pd.DataFrame([row]))[0],
            "related": _clean(related[[c for c in QUEUE_COLUMNS if c in related.columns and c != "reasons"]])}


@router.get("/rings")
def rings(limit: int = Query(20, ge=1, le=200)):
    return _clean(service().rings(limit))


@router.post("/score")
def score(req: ScoreRequest):
    payments = [p.model_dump() for p in req.payments]
    return _clean(service().score(payments))


@router.post("/feedback")
def add_feedback(fb: Feedback):
    s = service()
    if s.payment(fb.transaction_id) is None:
        raise HTTPException(404, "payment not found in demo data")
    return s.add_feedback(fb.transaction_id, fb.verdict, fb.analyst, fb.note)


@router.get("/feedback")
def list_feedback():
    return _clean(service().feedback())


@router.get("/results")
def results():
    """Day 9 / Day 10 result tables for the performance page (if they were saved)."""
    out = {}
    for key, name in [("graph_comparison", "day9_graph_comparison.csv"), ("final_system", "day10_final_system.csv")]:
        path = os.path.join(RESULTS_DIR, name)
        out[key] = _clean(pd.read_csv(path)) if os.path.exists(path) else None
    return out


app.include_router(router)
app.include_router(router, prefix="/api")

# Day 11b: if the React frontend has been built (frontend/dist), serve it at "/".
# API routes are registered first, so they always win over the static files.
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
