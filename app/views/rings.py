import streamlit as st

import ui
from backend import get_backend
from views.common import meta


def render():
    ui.page_header("Fraud rings", "Groups of customers linked by the same device fingerprint.", meta())
    r = get_backend().rings(limit=50)
    if r.empty:
        ui.empty("No device-linked rings with more than one customer in the demo period.")
        return
    ui.kpis([
        ("Rings in demo period", f"{len(r):,}", "top 50, riskiest first"),
        ("Customers in these rings", f"{int(r['customers'].sum()):,}", "linked through shared devices"),
        ("Alerts in these rings", f"{int(r['alerts'].sum()):,}", "payments sent to review"),
    ])
    with st.container(border=True):
        ui.card_title("Riskiest rings", "Select a ring ID and open a payment in Payment lookup to investigate")
        st.dataframe(r.rename(columns={"ring_id": "Ring", "customers": "Customers", "payments": "Payments",
                                       "mean_probability": "Avg risk", "alerts": "Alerts",
                                       "known_frauds_max": "Known frauds", "volume_$": "Volume"}),
                     hide_index=True, use_container_width=True,
                     column_config={"Ring": st.column_config.NumberColumn(format="%d"),
                                    "Avg risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    "Volume": st.column_config.NumberColumn(format="$%,.0f")})
        st.caption("Rings are built only from links that existed before each payment (Day 9). "
                   "Ring IDs here use the whole period, so they're for investigation, not scoring.")
