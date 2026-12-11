"""How the dashboard talks to the model.

Normal setup: the FastAPI service runs separately (uvicorn api.main:app) and the
dashboard calls it over HTTP, like a real front end calls a real back end.

If the API isn't running, the dashboard starts the SAME FastAPI app inside its
own process ("embedded mode", via FastAPI's TestClient). Same endpoints, same
answers, just no separate server. Handy for a quick demo and for hosting the
dashboard alone online (Day 12).
"""
import os
import sys

import pandas as pd
import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

API_URL = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000")


class Backend:
    def __init__(self, base_url=API_URL):
        self.base_url = base_url
        self.mode = "api"
        try:
            self.session = requests.Session()
            self.session.get(f"{base_url}/health", timeout=1.5).raise_for_status()
        except Exception:
            from fastapi.testclient import TestClient
            from api.main import app
            self.session = TestClient(app)
            self.base_url = ""
            self.mode = "embedded"

    # -- plumbing
    def _get(self, path, **params):
        r = self.session.get(f"{self.base_url}{path}", params=params or None, timeout=60)
        r.raise_for_status()
        return r.json()

    def _post(self, path, payload):
        r = self.session.post(f"{self.base_url}{path}", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()

    # -- endpoints
    def health(self):
        return self._get("/health")

    def model_info(self):
        return self._get("/model")

    def days(self):
        return self._get("/days")["days"]

    def summary(self):
        return pd.DataFrame(self._get("/summary"))

    def queue(self, day, budget, mode):
        return pd.DataFrame(self._get("/queue", day=day, budget=budget, mode=mode))

    def payment(self, transaction_id):
        try:
            return self._get(f"/payments/{int(transaction_id)}")
        except requests.HTTPError:
            return None
        except Exception as e:  # TestClient raises its own error type for 404
            if "404" in str(e):
                return None
            raise

    def rings(self, limit=20):
        return pd.DataFrame(self._get("/rings", limit=limit))

    def score(self, payments):
        return self._post("/score", {"payments": payments})

    def add_feedback(self, transaction_id, verdict, analyst="analyst", note=""):
        return self._post("/feedback", {"transaction_id": int(transaction_id), "verdict": verdict,
                                        "analyst": analyst, "note": note})

    def feedback(self):
        return pd.DataFrame(self._get("/feedback"))


@st.cache_resource(show_spinner="Connecting to the scoring service…")
def get_backend():
    return Backend()
