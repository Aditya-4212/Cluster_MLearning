# ============================================================
# app.py
# Entry point: page setup, styles, session setup, sidebar, step router.
# Run with: streamlit run app.py
# ============================================================

from copy import deepcopy

import streamlit as st

from config.settings import SESSION_DEFAULTS, ALL_WIDGET_KEYS
from config.theme import inject_css
from components.ui import hero, pipeline_stepper, STEP_NAMES, WIDGET_RESET_FLAG
from pipeline.steps import (
    step_load,
    step_eda,
    step_clean,
    step_features,
    step_cluster,
    step_results,
    step_learn,
)

st.set_page_config(
    page_title="ML Clustering Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

# ── Session state ───────────────────────────────────────────
for k, v in SESSION_DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = deepcopy(v)

# A "Start over" or "Start fresh" was confirmed on the previous run. Clear the widget
# choices now, before any widget is drawn, so the old options cannot carry over.
if st.session_state.pop(WIDGET_RESET_FLAG, False):
    for key in ALL_WIDGET_KEYS:
        st.session_state.pop(key, None)

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Steps")

    for i, name in enumerate(STEP_NAMES):
        is_active = i == st.session_state.step
        if st.button(
            name,
            key=f"nav_{i}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.step = i
            st.rerun()

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Max 50 MB. Numeric and text columns are supported.",
        key=f"uploaded_csv_{st.session_state.uploader_nonce}",
    )

    st.markdown("---")
    st.markdown("**Status**")
    status_items = [
        ("df_raw",             "Data loaded"),
        ("eda_done",           "EDA done"),
        ("preprocessing_done", "Cleaned"),
        ("engineering_done",   "Features locked"),
        ("clustering_done",    "Model trained"),
    ]
    for key, label in status_items:
        val = st.session_state.get(key)
        done = val is not None if key == "df_raw" else bool(val)
        st.caption(("✓ " if done else "· ") + label)

# ── Header ───────────────────────────────────────────────────
hero()
pipeline_stepper()

# ── Router ───────────────────────────────────────────────────
_STEP_FUNCTIONS = {
    0: lambda: step_load(uploaded_file),
    1: step_eda,
    2: step_clean,
    3: step_features,
    4: step_cluster,
    5: step_results,
    6: step_learn,
}

step = st.session_state.step
handler = _STEP_FUNCTIONS.get(step)

try:
    if handler:
        handler()
    else:
        st.error(f"Unknown step: {step}")
        st.session_state.step = 0
        st.rerun()
except Exception as e:
    st.error("Something went wrong in this step.")
    st.exception(e)
    st.caption("Use Recovery options at the bottom of a step, or pick another step in the sidebar.")
    if st.button("Back to Load Data", key="error_recovery"):
        st.session_state.step = 0
        st.rerun()
