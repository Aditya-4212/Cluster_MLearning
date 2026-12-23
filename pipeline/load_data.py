"""Step 0 - Load Data: upload or sample a CSV, then preview it.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import io
import urllib.request

import pandas as pd
import streamlit as st

from components.ui import (
    explain,
    nav_buttons,
    recovery_panel,
    section,
)
from pipeline.common import _safe_html, _set_new_data
from utils.data import (
    get_numeric_cols,
    load_csv,
)

# ============================================================
# STEP 0 — LOAD DATA
# ============================================================

def step_load() -> None:
    section("Step 1 · Load Your Dataset")
    explain(
        "What is this step?",
        "We start by <strong>loading your CSV file</strong>. "
        "Every row is a record (customer, product, event) and every column is a feature. "
        "The goal of clustering is to <strong>find hidden groups</strong> automatically — "
        "no labels or prior knowledge required. The better your data, the better your clusters.",
        kind="learn",
    )

    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Max 50 MB. Numeric and text columns are supported.",
        key=f"uploaded_csv_{st.session_state.uploader_nonce}",
    )

    # ── No file uploaded ──
    if not uploaded and st.session_state.df_raw is None:
        st.info("Upload a CSV file above to get started, or try a sample dataset below.")

        section("Or load a sample dataset")
        samples = {
            "Iris Flowers":   "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
        }
        c1, c2 = st.columns(2)
        for idx, (name, url) in enumerate(samples.items()):
            col = c1 if idx == 0 else c2
            with col:
                if st.button(f"Load {name}", use_container_width=True):
                    with st.spinner(f"Fetching {name} — detecting column types…"):
                        try:
                            with urllib.request.urlopen(url, timeout=10) as r:
                                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")))
                            _set_new_data(df)
                            st.session_state.step = 1
                            st.rerun()
                        except Exception as e:
                            st.error(f"Could not load sample: {_safe_html(e)}")
        st.stop()

    # ── File uploaded ──
    if uploaded:
        try:
            with st.spinner("Loading and detecting column types…"):
                df = load_csv(uploaded)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        first_load = st.session_state.df_raw is None
        _set_new_data(df)
        if first_load:
            st.rerun()  # so the sidebar, drawn earlier, shows the data as loaded

    df = st.session_state.df_raw

    # ── Preview ──
    section("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, height=300)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",    df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Numeric", len(get_numeric_cols(df)))
    c4.metric("Missing", int(df.isnull().sum().sum()))

    # ── Column info table ──
    section("Column Overview")
    info_rows = []
    for col in df.columns:
        info_rows.append({
            "Column":        col,
            "Type":          str(df[col].dtype),
            "Missing":       int(df[col].isnull().sum()),
            "Unique Values": int(df[col].nunique()),
            "Sample":        str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else "—",
        })
    st.dataframe(pd.DataFrame(info_rows), use_container_width=True, hide_index=True)

    explain(
        "Column Types Matter",
        "<strong>Numeric columns</strong> (int, float) are used directly for distance calculations. "
        "<strong>Object/string columns</strong> are categorical and will be one-hot encoded automatically. "
        "Columns like 'CustomerID' or 'Name' are identifiers — they should be removed in the Clean step, "
        "as they add noise without signal.",
        kind="learn",
    )

    nav_buttons("Proceed to EDA →", proceed_step=1, proceed_key="load_proceed")
    recovery_panel(0)


