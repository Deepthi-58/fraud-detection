import streamlit as st

import ui
from backend import get_backend


@st.cache_data(ttl=300, show_spinner=False)
def model_info():
    return get_backend().model_info()


@st.cache_data(ttl=300, show_spinner=False)
def days():
    return get_backend().days()


@st.cache_data(ttl=300, show_spinner=False)
def summary():
    return get_backend().summary()


def meta():
    info = model_info()
    return ui.badge(f"Model v{info['version']}", colour=ui.PRIMARY) + st.session_state.get("status_badge", "")


def day_label(d):
    return f"Day {d}"
