import streamlit as st

import ui
from views.common import day_label, days, meta, summary


def render():
    ui.page_header("Overview", "Daily risk across the most recent payments.", meta())
    s = summary()
    all_days = days()

    c1, _ = st.columns([1, 3])
    day = c1.selectbox("Day", all_days, index=len(all_days) - 1, format_func=day_label)
    row = s[s["day"] == day].iloc[0]

    ui.kpis([
        ("Payments", f"{int(row.payments):,}", f"${row['volume_$']:,.0f} total volume"),
        ("Alerts to review", f"{int(row.alerts):,}", f"{row.alerts / row.payments:.1%} of payments (cost rule)"),
        ("Expected fraud loss", f"${row['expected_fraud_$']:,.0f}", "sum of probability × amount"),
        ("High-risk payments", f"{int(row.high_risk):,}", "probability ≥ 50%"),
    ])

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("Alerts per day", "Payments the expected-cost rule sends to review")
            st.altair_chart(ui.bar_chart(s, "day", "alerts", "Day", "Alerts", highlight=day),
                            use_container_width=True)
    with right:
        with st.container(border=True):
            ui.card_title("Expected fraud loss per day", "Sum of probability × amount, in USD")
            st.altair_chart(ui.bar_chart(s, "day", "expected_fraud_$", "Day", "Expected loss ($)",
                                         highlight=day, fmt="$,.0f"), use_container_width=True)

    with st.container(border=True):
        ui.card_title("Daily summary", "Actual frauds are only known weeks later; shown here because this is historical data")
        table = s.rename(columns={"day": "Day", "payments": "Payments", "alerts": "Alerts",
                                  "high_risk": "High risk", "expected_fraud_$": "Expected loss",
                                  "volume_$": "Volume", "actual_frauds": "Actual frauds"})
        st.dataframe(table.sort_values("Day", ascending=False), hide_index=True, use_container_width=True,
                     column_config={"Expected loss": st.column_config.NumberColumn(format="$%,.0f"),
                                    "Volume": st.column_config.NumberColumn(format="$%,.0f")})
    st.page_link(st.session_state["pages"]["queue"], label="Open the review queue",
                 icon=":material/arrow_forward:")
