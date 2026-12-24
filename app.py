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
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css(st.session_state.get("dark_mode", True))  # dark is the default look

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
    st.markdown("## 🕸️ Navigation")
    st.toggle("Dark mode", key="dark_mode", value=True)

    # One list of steps: ▸ is the current step, ✓ a finished one.
    done_flags = {
        0: st.session_state.get("df_raw") is not None,
        1: bool(st.session_state.get("eda_done")),
        2: bool(st.session_state.get("preprocessing_done")),
        3: bool(st.session_state.get("engineering_done")),
        4: bool(st.session_state.get("clustering_done")),
        5: bool(st.session_state.get("clustering_done")),
        6: False,
    }
    for i, name in enumerate(STEP_NAMES):
        is_active = i == st.session_state.step
        is_done = done_flags.get(i, False) and not is_active
        prefix = "▸" if is_active else ("✓" if is_done else "•")
        if st.button(
            f"{prefix}  {name}",
            key=f"nav_{i}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.step = i
            st.rerun()


# ── Header ───────────────────────────────────────────────────
hero()
pipeline_stepper()

# ── Router ───────────────────────────────────────────────────
_STEP_FUNCTIONS = {
    0: step_load,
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
