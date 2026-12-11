import os

import pandas as pd
import streamlit as st

import ui
from views.common import meta, model_info

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")


def _csv(name):
    path = os.path.join(RESULTS, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def render():
    ui.page_header("Model performance", "How well the model did on payments it never saw.", meta())
    info = model_info()
    m = info["test_metrics"]
    ui.kpis([
        ("PR-AUC", f"{m['PR-AUC']:.3f}", "ranking quality; random ≈ 0.035"),
        ("Precision in top 1%", ui.pct(m["precision@1%"]), "share of top-1% alerts that are fraud"),
        ("Fraud caught at 1% reviews", ui.pct(m["recall@1%"]), f"fraud dollars: {ui.pct(m['money@1%'])}"),
        ("Fraud caught at 5% reviews", ui.pct(m["recall@5%"]), f"fraud dollars: {ui.pct(m['money@5%'])}"),
    ])

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("About this model")
            ui.key_values([
                ("Version", info["version"]), ("Trained", info["trained_at"][:10]),
                ("Training days", f"{info['train_days'][0]}–{info['train_days'][1]}"),
                ("Test days", f"{info['test_days'][0]}–{info['test_days'][1]}"),
                ("Features", info["n_features"]), ("Algorithm", "LightGBM"),
            ])
            st.caption("Time-based split: the model is trained on the past and tested on later weeks, "
                       "like it would be used in production.")
    with right:
        with st.container(border=True):
            ui.card_title("Decision costs (assumptions)", "Used by the review / approve rule")
            c = info["costs"]
            ui.key_values([("Analyst review", ui.money(c["review"])), ("Good customer flagged", ui.money(c["friction"])),
                           ("Chargeback fee", ui.money(c["chargeback"]))])
            st.caption("Review when probability × (amount + chargeback fee) > review cost + (1 − probability) × friction.")

    comp = _csv("day9_graph_comparison.csv")
    final = _csv("day10_final_system.csv")
    if comp is not None:
        with st.container(border=True):
            ui.card_title("Graph features: static test", "Day 9 – same split, same algorithm")
            st.dataframe(comp, hide_index=True, use_container_width=True)
    if final is not None:
        with st.container(border=True):
            ui.card_title("In operation: 4-month simulation", "Day 10 – 1% review budget, 14-day chargeback delay")
            st.dataframe(final, hide_index=True, use_container_width=True)
    if comp is None and final is None:
        st.caption("Tip: the Day 9 and Day 10 result tables appear here when `results/day9_graph_comparison.csv` "
                   "and `results/day10_final_system.csv` exist.")
