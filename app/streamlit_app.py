"""Day 11: Fraud Ops, the analyst dashboard.

Run from the project folder (with the API running in another terminal, or not):
    streamlit run app/streamlit_app.py
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))           # app/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import ui                                    # noqa: E402
from backend import get_backend             # noqa: E402
from views import overview, queue, score, lookup, performance, rings, system  # noqa: E402

st.set_page_config(page_title="Fraud Ops", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="auto")
ui.inject_css()

backend = get_backend()
connected = backend.mode == "api"
status = ui.brand("API connected" if connected else "Embedded mode", connected)

pages = {
    "Monitor": [
        st.Page(overview.render, title="Overview", icon=":material/space_dashboard:", url_path="overview", default=True),
    ],
    "Investigate": [
        st.Page(queue.render, title="Review queue", icon=":material/fact_check:", url_path="queue"),
        st.Page(lookup.render, title="Payment lookup", icon=":material/search:", url_path="lookup"),
        st.Page(score.render, title="Score a payment", icon=":material/calculate:", url_path="score"),
    ],
    "Insights": [
        st.Page(performance.render, title="Model performance", icon=":material/monitoring:", url_path="performance"),
        st.Page(rings.render, title="Fraud rings", icon=":material/hub:", url_path="rings"),
    ],
    "System": [
        st.Page(system.render, title="Settings & logs", icon=":material/settings:", url_path="system"),
    ],
}
nav = st.navigation(pages, position="sidebar")
st.session_state["pages"] = {p.url_path: p for section in pages.values() for p in section}
st.session_state["status_badge"] = status
st.sidebar.markdown(f'<div style="padding:.75rem .25rem 0">{status}</div>', unsafe_allow_html=True)
st.sidebar.caption("Demo data: the last 14 days of the IEEE-CIS test period. "
                   "Scores come from the Day 9 graph model.")
nav.run()
