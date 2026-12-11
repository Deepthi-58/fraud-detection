import pandas as pd
import streamlit as st

import ui
from backend import get_backend
from views.common import meta


def render():
    ui.page_header("Payment lookup", "Everything about one payment, its customer and its ring.", meta())
    backend = get_backend()
    with st.container(border=True):
        with st.form("lookup", border=False):
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            tid = c1.text_input("Transaction ID", value=st.session_state.get("lookup_id", ""),
                                placeholder="e.g. a payment ID from the review queue")
            go = c2.form_submit_button("Look up", type="primary", use_container_width=True, icon=":material/search:")
    if go:
        st.session_state["lookup_id"] = tid.strip()
    tid = st.session_state.get("lookup_id", "")
    if not tid:
        ui.empty("Enter a transaction ID to see its risk, reasons and related payments.")
        return
    found = backend.payment(tid) if tid.isdigit() else None
    if found is None:
        st.warning(f"No payment with ID {tid} in the demo data.")
        return
    p, related = found["payment"], pd.DataFrame(found["related"])

    left, right = st.columns([2, 3], gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title(f"Payment {int(p['TransactionID'])}", f"Day {p['day']}")
            st.markdown(f'<div class="score">{p["probability"]:.1%}</div>'
                        f'<div class="score-sub">fraud probability &nbsp; {ui.badge(p["risk_band"] + " risk", p["risk_band"])}'
                        f' {ui.badge(p["decision"], p["decision"])}</div>', unsafe_allow_html=True)
            st.write("")
            ui.key_values([
                ("Amount", ui.money(p["TransactionAmt"])), ("Expected loss", ui.money(p["expected_loss"])),
                ("Product", ui.val(p.get("ProductCD"))), ("Card", ui.card(p)),
                ("Email domain", ui.val(p.get("P_emaildomain"))), ("Device", ui.val(p.get("DeviceType"))),
                ("Customer's earlier payments", f"{ui.val(p.get('uid_n_before'), 0):,.0f}"),
                ("Known frauds on customer", f"{ui.val(p.get('uid_fraud_known'), 0):,.0f}"),
                ("Ring size", "alone" if ui.val(p.get('ring_uids'), 1) <= 1 else f"{p['ring_uids']:,.0f} customers"),
            ])
    with right:
        with st.container(border=True):
            ui.card_title("Why the model scored it this way", "Top factors pushing towards fraud")
            ui.reasons(p.get("reasons") or [])
    with st.container(border=True):
        ui.card_title("Related payments", "Same customer or same device ring, most recent first")
        if related.empty:
            ui.empty("No related payments in the demo period.")
        else:
            st.dataframe(pd.DataFrame({
                "ID": related["TransactionID"], "Day": related["day"], "Risk": related["probability"],
                "Amount": related["TransactionAmt"], "Product": related.get("ProductCD"),
                "Band": related["risk_band"], "Decision": related["decision"]}),
                hide_index=True, use_container_width=True,
                column_config={"ID": st.column_config.NumberColumn(format="%d"),
                               "Risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                               "Amount": st.column_config.NumberColumn(format="$%,.2f")})
