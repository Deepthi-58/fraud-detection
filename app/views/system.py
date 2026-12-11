import streamlit as st

import ui
from backend import API_URL, get_backend
from views.common import meta, model_info


def render():
    ui.page_header("Settings & logs", "Connection, model details and the analyst feedback log.", meta())
    backend = get_backend()
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("Scoring service")
            connected = backend.mode == "api"
            st.markdown(ui.badge("API connected" if connected else "Embedded mode",
                                 colour=ui.STATUS["Low"] if connected else ui.STATUS["Medium"]), unsafe_allow_html=True)
            st.write("")
            ui.key_values([("API address", API_URL if connected else "not reachable"),
                           ("Mode", "HTTP calls to FastAPI" if connected else "FastAPI app inside the dashboard")])
            st.caption("Start the API with `uvicorn api.main:app --reload`, then reconnect.")
            if st.button("Reconnect", icon=":material/refresh:"):
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
    with right:
        with st.container(border=True):
            ui.card_title("Model")
            info = model_info()
            ui.key_values([("Version", info["version"]), ("Trained", info["trained_at"].replace("T", " ")[:16]),
                           ("Features", info["n_features"]), ("Test PR-AUC", f"{info['test_metrics']['PR-AUC']:.3f}")])

    with st.container(border=True):
        ui.card_title("Analyst feedback log", "Every verdict recorded in the review queue")
        fb = backend.feedback()
        if fb.empty:
            ui.empty("No verdicts yet. Confirm or clear payments in the review queue.")
        else:
            shown = fb.sort_values("timestamp", ascending=False).rename(columns={
                "timestamp": "Time (UTC)", "TransactionID": "Transaction", "verdict": "Verdict",
                "analyst": "Analyst", "note": "Note"})
            shown["Verdict"] = shown["Verdict"].str.capitalize()
            st.dataframe(shown, hide_index=True, use_container_width=True,
                         column_config={"Transaction": st.column_config.NumberColumn(format="%d")})
            st.download_button("Download CSV", fb.to_csv(index=False), "feedback.csv", "text/csv",
                               icon=":material/download:")
