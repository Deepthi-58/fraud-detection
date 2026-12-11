import streamlit as st

import ui
from backend import get_backend
from views.common import meta, model_info

PRODUCTS = ["W", "C", "R", "H", "S"]
NETWORKS = ["visa", "mastercard", "american express", "discover"]
CARD_TYPES = ["debit", "credit"]
DEVICES = ["Unknown", "desktop", "mobile"]
EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com", "icloud.com", "Other / unknown"]


def render():
    ui.page_header("Score a payment", "Check a single payment before it is approved.", meta())
    backend = get_backend()
    left, right = st.columns([1, 1], gap="medium")

    with left:
        with st.container(border=True):
            ui.card_title("Payment details", "Fields you leave empty are treated as unknown")
            base_id = st.text_input("Start from an existing payment (optional)", placeholder="Transaction ID, e.g. from the review queue",
                                    help="Copies all of that payment's history and network features, then applies your changes below.")
            with st.form("score_form", border=False):
                amount = st.number_input("Amount (USD)", min_value=0.01, value=120.00, step=10.0, format="%.2f")
                c1, c2 = st.columns(2)
                product = c1.selectbox("Product code", PRODUCTS)
                network = c2.selectbox("Card network", NETWORKS)
                c3, c4 = st.columns(2)
                card_type = c3.selectbox("Card type", CARD_TYPES)
                device = c4.selectbox("Device type", DEVICES)
                email = st.selectbox("Purchaser email domain", EMAILS)
                with st.expander("Network signals (optional)"):
                    uid_rate = st.slider("Customer's known fraud rate", 0, 100, 0, format="%d%%",
                                         help="Share of this customer's labelled payments that were fraud. 0 = unknown/none.")
                    card_rate = st.slider("Card details' known fraud rate", 0, 100, 0, format="%d%%")
                    shared = st.number_input("Other customers on the same device", min_value=0, value=0, step=1)
                submitted = st.form_submit_button("Score payment", type="primary", use_container_width=True,
                                                  icon=":material/bolt:")

    with right:
        with st.container(border=True):
            if not submitted:
                ui.card_title("Result")
                ui.empty("Fill in the payment and press “Score payment”.")
                return
            payment = {}
            if base_id.strip():
                found = backend.payment(base_id.strip()) if base_id.strip().isdigit() else None
                if found is None:
                    st.error("No payment with that ID in the demo data. Scoring with your fields only.")
                else:
                    payment = {k: v for k, v in found["payment"].items() if k not in ("reasons",)}
            payment.update({"TransactionAmt": amount, "ProductCD": product, "card4": network, "card6": card_type,
                            "DeviceType": None if device == "Unknown" else device,
                            "has_identity": 0 if device == "Unknown" else 1,
                            "P_emaildomain": None if email.startswith("Other") else email})
            if uid_rate:
                payment["uid_fraud_rate"] = uid_rate / 100
            if card_rate:
                payment["card_fraud_rate"] = card_rate / 100
            if shared:
                payment["device_uids_before"] = shared
            with st.spinner("Scoring…"):
                res = backend.score([payment])[0]
            ui.card_title("Result", f"Scored by model v{model_info()['version']}")
            st.markdown(f'<div class="score">{res["probability"]:.1%}</div>'
                        f'<div class="score-sub">fraud probability &nbsp; {ui.badge(res["risk_band"] + " risk", res["risk_band"])}'
                        f' {ui.badge(res["decision"], res["decision"])}</div>', unsafe_allow_html=True)
            st.write("")
            ui.key_values([("Amount", ui.money(amount)), ("Expected loss", ui.money(res["expected_loss"])),
                           ("Decision rule", "Review if expected loss > review cost")])
            st.markdown('<p class="card-title" style="margin-top:1.1rem">Main risk factors</p>', unsafe_allow_html=True)
            ui.reasons(res["reasons"])
