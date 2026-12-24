# ============================================================
# components/ui.py
# Small shared UI helpers used by the steps.
# ============================================================

import html as _html
from copy import deepcopy

import streamlit as st
from config.settings import SESSION_DEFAULTS, STEP_RESET_KEYS

STEP_NAMES = [
    "Load Data", "EDA", "Cleaning", "Feature Engineering",
    "Clustering", "Results", "Learn",
]

# Set by reset_session(). app.py reads it at the start of the next run, before any widget
# is drawn, and clears the widget choices then. (Widget keys cannot be changed after they
# have been drawn in the same run.)
WIDGET_RESET_FLAG = "reset_widgets_pending"


# ── Titles ───────────────────────────────────────────────────

def hero(title: str = "ML Clustering Studio",
         subtitle: str = "Unsupervised clustering, step by step") -> None:
    """Gradient title and subtitle, as in the ML Cluster APP frontend."""
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-title">{_html.escape(title)}</div>'
        f'<div class="hero-sub">{_html.escape(subtitle)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def pipeline_stepper() -> None:
    """One line showing where the user is in the workflow."""
    # Uses the same names as the sidebar, so the two never disagree.
    current = min(max(st.session_state.get("step", 0), 0), len(STEP_NAMES) - 1)
    st.caption(f"Step {current + 1} of {len(STEP_NAMES)}: {STEP_NAMES[current]}")


# ── Section heading ──────────────────────────────────────────

def section(title: str) -> None:
    safe = _html.escape(str(title))
    st.markdown(f'<div class="sec">{safe}</div>', unsafe_allow_html=True)


# ── Explanations (collapsed by default to keep pages short) ──

def explain(title: str, body: str, kind: str = "learn") -> None:
    with st.expander(title):
        st.markdown(body, unsafe_allow_html=True)


# ── Metrics ──────────────────────────────────────────────────

def metric_strip(metrics: dict, model_name: str) -> None:
    n_clusters = metrics.get("Clusters", "?")
    st.markdown(
        f'<div class="sec">Model: {_html.escape(str(model_name))} · {n_clusters} cluster(s)</div>',
        unsafe_allow_html=True,
    )
    display = {k: v for k, v in metrics.items() if k != "Clusters"}
    if not display:
        return
    cols = st.columns(len(display))
    for col, (key, value) in zip(cols, display.items()):
        col.metric(label=key, value=value)


# ── Progress ─────────────────────────────────────────────────

def progress_tracker() -> None:
    flags = [
        ("preprocessing_done", "Data cleaned"),
        ("eda_done",           "EDA complete"),
        ("engineering_done",   "Features locked"),
        ("clustering_done",    "Model trained"),
    ]
    done = [label for key, label in flags if st.session_state.get(key)]
    total = len(flags)
    count = len(done)
    bar_pct = int(count / total * 100)
    labels_str = " · ".join(done) if done else "Not started"
    st.markdown(
        f'<div class="insight">'
        f'<strong>Pipeline Progress: {count}/{total}</strong><br>'
        f'<div style="background:var(--border);border-radius:4px;height:4px;margin:0.5rem 0;">'
        f'<div style="background:var(--cyan);height:4px;border-radius:4px;width:{bar_pct}%;"></div>'
        f'</div>'
        f'<span style="font-size:0.8rem;">{_html.escape(labels_str)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Recovery ─────────────────────────────────────────────────

def reset_session() -> None:
    """Clear the data, results and choices, and empty the file uploader.

    The uploader gets a new key, so the file that was uploaded is no longer attached.
    Widget choices are cleared at the start of the next run (see WIDGET_RESET_FLAG).
    The caller should call st.rerun() afterwards."""
    nonce = st.session_state.get("uploader_nonce", 0) + 1
    for key, value in SESSION_DEFAULTS.items():
        st.session_state[key] = deepcopy(value)
    st.session_state.uploader_nonce = nonce
    st.session_state[WIDGET_RESET_FLAG] = True
    st.session_state.step = 0


def recovery_panel(current_step: int) -> None:
    """Collapsible panel at the bottom of each step: restart this step, or start over."""
    current_name = STEP_NAMES[current_step] if current_step < len(STEP_NAMES) else "this step"

    with st.expander("Recovery options"):
        st.caption(
            "Use these to redo a step with different settings. "
            "Earlier work is kept unless you start over."
        )
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Restart from {current_name}**")
            st.caption("Clears this step's output and everything after it.")
            if st.button(f"Restart from {current_name}", key=f"restart_step_{current_step}",
                         use_container_width=True):
                _reset_from_step(current_step)
                st.rerun()

        with col2:
            st.markdown("**Start over**")
            st.caption("Clears the data, results and choices.")
            if st.session_state.get("confirm_reset"):
                st.warning("All data and results will be cleared. Continue?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Yes, clear all", key="confirm_reset_yes", use_container_width=True):
                        reset_session()
                        st.rerun()
                with c2:
                    if st.button("Cancel", key="confirm_reset_no", use_container_width=True):
                        st.session_state.confirm_reset = False
                        st.rerun()
            elif st.button("Start over", key="restart_all", use_container_width=True):
                st.session_state.confirm_reset = True
                st.rerun()


def _reset_from_step(step: int) -> None:
    """Clear the keys owned by `step` and every later step. Earlier steps are kept."""
    for key in STEP_RESET_KEYS.get(step, []):
        st.session_state[key] = deepcopy(SESSION_DEFAULTS.get(key))


# ── Navigation row (Back + Proceed) ──────────────────────────

def _back_button(back_step: int, back_label: str = None) -> None:
    name = back_label or (STEP_NAMES[back_step] if back_step < len(STEP_NAMES) else "Back")
    if st.button(f"← {name}", key=f"nav_back_{back_step}", use_container_width=True):
        st.session_state.step = back_step
        st.rerun()


def nav_buttons(
    proceed_label: str = "Proceed →",
    proceed_step: int = None,
    back_step: int = None,
    back_label: str = None,
    proceed_key: str = "nav_proceed",
    show_proceed: bool = True,
) -> bool:
    """Back / Proceed row at the bottom of a step. Returns True if Proceed was clicked
    and no step change was requested (for inline actions before advancing).
    With show_proceed=False only the Back button is drawn."""
    if not show_proceed:
        if back_step is not None:
            _back_button(back_step, back_label)
        return False

    cols = st.columns([1, 3, 1]) if back_step is not None else [None, st.container(), None]

    if back_step is not None:
        with cols[0]:
            _back_button(back_step, back_label)

    clicked = False
    with cols[2] if back_step is not None else cols[1]:
        if st.button(proceed_label, type="primary", key=proceed_key, use_container_width=True):
            if proceed_step is not None:
                st.session_state.step = proceed_step
                st.rerun()
            clicked = True
    return clicked


# ── Sidebar pipeline diagram ─────────────────────────────────

# (label, session key that shows the stage is finished, step it belongs to)
ML_PIPELINE = [
    ("Data collection",     "df_raw",             0),
    ("Data exploration",    "eda_done",           1),
    ("Data cleaning",       "preprocessing_done", 2),
    ("Feature engineering", "engineering_done",   3),
    ("Model training",      "clustering_done",    4),
    ("Model evaluation",    "clustering_done",    5),
]


def ml_pipeline() -> None:
    """Connected list of stages: green = done, blue = current, grey = to do."""
    current = st.session_state.get("step", 0)
    rows = []
    for i, (label, key, step) in enumerate(ML_PIPELINE):
        value = st.session_state.get(key)
        done = value is not None if key == "df_raw" else bool(value)
        here = step == current
        colour = "#2563eb" if here else "#059669" if done else "#94a3b8"
        mark = "✓" if done and not here else str(i + 1)
        weight = 700 if here else 400
        rows.append(
            f'<div class="ml-row" style="display:flex;align-items:center;gap:10px">'
            f'<div class="ml-dot{" ml-here" if here else ""}" style="width:26px;height:26px;border-radius:50%;background:{colour};'
            f'color:#ffffff;font-size:13px;display:flex;align-items:center;'
            f'justify-content:center">{mark}</div>'
            f'<div style="font-size:0.9rem;font-weight:{weight}">{label}</div></div>'
        )
    line = '<div class="ml-line" style="width:2px;height:12px;background:#94a3b8;margin:2px 0 2px 12px"></div>'
    st.markdown("**ML Pipeline**")
    st.markdown(f'<div style="margin-bottom:0.5rem">{line.join(rows)}</div>', unsafe_allow_html=True)
