import pandas as pd
import streamlit as st

import ui
from backend import get_backend
from views.common import day_label, days, meta

STRATEGIES = {"prob": "Probability", "loss": "Expected loss", "hybrid": "Hybrid"}
BUDGETS = [0.005, 0.01, 0.02, 0.05]


def render():
    ui.page_header("Review queue", "Payments analysts should check today, best first.", meta())
    backend = get_backend()
    all_days = days()

    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 2], gap="medium")
        day = c1.selectbox("Day", all_days, index=len(all_days) - 1, format_func=day_label)
        budget = c2.select_slider("Review budget", BUDGETS, value=0.01, format_func=lambda b: f"{b:.1%}".replace(".0%", "%"),
                                  help="Share of the day's payments the team can review.")
        mode = c3.segmented_control(
            "Queue strategy", list(STRATEGIES), default="prob", format_func=STRATEGIES.get,
            help="Probability catches the most frauds; expected loss catches the most fraud dollars; "
                 "hybrid spends half the budget on each (Day 8: best balance).") or "prob"

    q = backend.queue(day, budget, mode)
    if q.empty:
        ui.empty("No payments for this day.")
        return
    reviewed = q["verdict"].notna().sum()
    confirmed = (q["verdict"] == "fraud").sum()
    ui.kpis([
        ("In queue", f"{len(q):,}", f"{budget:.1%} of the day's payments"),
        ("Expected fraud loss in queue", f"${q['expected_loss'].sum():,.0f}", "probability × amount"),
        ("Reviewed", f"{reviewed} / {len(q)}", "verdicts recorded"),
        ("Confirmed fraud", f"{confirmed}", f"{confirmed / reviewed:.0%} of reviewed" if reviewed else "no verdicts yet"),
    ])

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("Queue", "Select a row to see why it was flagged")
            table = pd.DataFrame({
                "ID": q["TransactionID"],
                "Risk": q["probability"],
                "Amount": q["TransactionAmt"],
                "Exp. loss": q["expected_loss"],
                "Band": q["risk_band"],
                "Verdict": q["verdict"].fillna("Pending").str.capitalize(),
            })
            event = st.dataframe(
                table, hide_index=True, use_container_width=True, height=420,
                on_select="rerun", selection_mode="single-row", key=f"q_{day}_{budget}_{mode}",
                column_config={
                    "ID": st.column_config.NumberColumn(format="%d", width="small"),
                    "Risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1, width="medium"),
                    "Amount": st.column_config.NumberColumn(format="$%,.2f", width="small"),
                    "Exp. loss": st.column_config.NumberColumn(format="$%,.2f", width="small"),
                    "Band": st.column_config.TextColumn(width="small"),
                    "Verdict": st.column_config.TextColumn(width="small"),
                })
            rows = event.selection.rows if event and event.selection else []
    sel = q.iloc[rows[0] if rows else 0]

    with right:
        with st.container(border=True):
            ui.card_title(f"Payment {int(sel.TransactionID)}", "Selected payment" if rows else "Top of the queue")
            st.markdown(f'<div class="score">{sel.probability:.1%}</div>'
                        f'<div class="score-sub">fraud probability &nbsp; {ui.badge(sel.risk_band + " risk", sel.risk_band)}'
                        f' {ui.badge(sel.decision, sel.decision)}</div>', unsafe_allow_html=True)
            st.write("")
            ui.key_values([("Amount", ui.money(sel.TransactionAmt)), ("Expected loss", ui.money(sel.expected_loss)),
                           ("Product", ui.val(sel.get("ProductCD"))), ("Card", ui.card(sel)),
                           ("Email domain", ui.val(sel.get("P_emaildomain"))), ("Device", ui.val(sel.get("DeviceType")))])
            st.markdown('<p class="card-title" style="margin-top:1.1rem">Why it was flagged</p>', unsafe_allow_html=True)
            ui.reasons(sel.reasons or [])
            st.write("")
            b1, b2 = st.columns(2)
            tid = int(sel.TransactionID)
            if b1.button("Confirm fraud", type="primary", icon=":material/gpp_bad:", use_container_width=True, key=f"f{tid}"):
                backend.add_feedback(tid, "fraud")
                st.toast(f"Payment {tid} marked as fraud", icon=":material/check_circle:")
                st.rerun()
            if b2.button("Mark legitimate", icon=":material/verified:", use_container_width=True, key=f"l{tid}"):
                backend.add_feedback(tid, "legit")
                st.toast(f"Payment {tid} marked as legitimate", icon=":material/check_circle:")
                st.rerun()
            if isinstance(sel.verdict, str):
                st.caption(f"Current verdict: {sel.verdict}. A new click replaces it.")
            with st.expander("Reveal the real outcome (demo only)"):
                st.write("Fraud" if sel.isFraud == 1 else "Legitimate",
                         "– in real life this is only known after a chargeback, weeks later.")
