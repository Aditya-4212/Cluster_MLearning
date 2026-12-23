"""Step 2 - Cleaning: missing values, outliers, column choice and scaling.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import streamlit as st

from components.ui import (
    explain,
    nav_buttons,
    recovery_panel,
    section,
)
from config.settings import (
    MAX_CATEGORIES,
)
from pipeline.common import _clear_downstream, _need, _safe_html
from utils.data import (
    apply_imputation,
    apply_outlier_removal,
    get_auto_remove_cols,
    get_cat_cols,
)

# ============================================================
# STEP 2 — CLEAN
# ============================================================

def step_clean() -> None:
    section("Step 3 · Data Cleaning")
    _need("df_raw", "Please load a dataset first.")
    df = st.session_state.df_raw

    explain(
        "Why clean data?",
        "Real-world data is almost always messy. Missing values cause most algorithms to crash or "
        "produce meaningless results. Useless columns like IDs add noise without contributing signal. "
        "Extreme outliers drag cluster centres away from where the true groups lie. "
        "Cleaning is not optional — it's the difference between a model that works and one that misleads you.",
        kind="learn",
    )

    # ── Missing values ──
    section("Missing Value Strategy")
    miss_pct = (df.isnull().sum() / len(df) * 100).round(1)
    miss_df  = miss_pct[miss_pct > 0].reset_index()
    if miss_df.empty:
        st.markdown(
            '<div class="success-box"><strong>No missing values!</strong> Your dataset is complete.</div>',
            unsafe_allow_html=True,
        )
    else:
        miss_df.columns = ["Column", "Missing %"]
        st.dataframe(miss_df, hide_index=True, use_container_width=True)

    imputer_choice = st.selectbox(
        "Imputation Strategy", ["Mean", "Median", "KNN", "Drop Rows"],
        help="Mean/Median fill with average. KNN uses similar rows. Drop Rows removes them.", key="clean_imputer",
    )
    st.session_state["imputer"] = imputer_choice

    # ── Drop Rows safety check (uses the columns chosen below, from the previous run) ──
    kept = st.session_state.get("clean_keep")
    if kept is None:
        kept = df.columns.tolist()
    if imputer_choice == "Drop Rows" and not miss_df.empty and kept:
        rows_after = df[kept].dropna().shape[0]
        rows_before = df.shape[0]
        pct_remaining = round(rows_after / rows_before * 100, 1)
        if rows_after < 50 or pct_remaining < 30:
            st.markdown(
                f'<div class="warn-box"><strong>Data Loss Warning:</strong> '
                f'Dropping rows with missing values would reduce your dataset from '
                f'<strong>{rows_before}</strong> to <strong>{rows_after}</strong> rows '
                f'(<strong>{pct_remaining}%</strong> remaining). '
                f'This may not leave enough data for reliable clustering. '
                f'Consider using KNN imputation instead.</div>',
                unsafe_allow_html=True,
            )

    explain(
        "Which imputer to choose?",
        "<strong>Mean</strong>: Fast and works well when data is roughly normally distributed. "
        "Can be pulled off by outliers since the mean is sensitive to extremes. "
        "<strong>Median</strong>: Better than mean when outliers are present, because the median is "
        "not affected by extreme values. "
        "<strong>KNN</strong>: The most intelligent option — it finds the K most similar rows "
        "and borrows their values. Best quality, but slowest. "
        "<strong>Drop Rows</strong>: Safest when missing values are truly random and your dataset "
        "is large enough to afford the loss.",
        kind="learn",
    )

    # ── Column selection ──
    section("Column Management")
    auto_remove = get_auto_remove_cols(df)
    if auto_remove:
        safe_names = ", ".join(_safe_html(c) for c in auto_remove)
        st.markdown(
            f'<div class="warn-box"><strong>Suggested for removal:</strong> '
            f'{safe_names} — likely IDs (unique per row) or constant values (no variation).</div>',
            unsafe_allow_html=True,
        )

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        st.markdown(
            f'<div class="warn-box"><strong>Empty columns:</strong> '
            f'{", ".join(_safe_html(c) for c in empty_cols)} have no values at all. '
            f'They are left out when you apply cleaning.</div>',
            unsafe_allow_html=True,
        )

    keep_cols = st.multiselect(
        "Columns to KEEP for clustering",
        df.columns.tolist(),
        default=[c for c in df.columns if c not in auto_remove], key="clean_keep",
    )

    # ── Outlier removal ──
    section("Outlier Handling")
    outlier_method = st.selectbox(
        "Outlier Removal Method",
        ["None", "Z-Score (|z| > 3)", "IQR (1.5×IQR)", "Clip to 99th Percentile"], key="clean_outlier",
    )
    st.session_state["outlier_method"] = outlier_method

    explain(
        "When to remove outliers?",
        "Use <strong>Z-Score or IQR removal</strong> when outliers are clearly data errors "
        "(e.g. an age of 999 or a salary of -1). These methods remove the entire row. "
        "Use <strong>Clip</strong> to keep rows but cap extreme values at the 1st/99th percentile — "
        "useful when the data is real but extreme. "
        "Use <strong>None</strong> when using DBSCAN, which naturally identifies outliers as 'noise points' "
        "rather than forcing them into a cluster.",
        kind="learn",
    )

    # ── Scaler ──
    section("Scaling Method")
    scaler_choice = st.selectbox(
        "Feature Scaler", ["StandardScaler", "MinMaxScaler", "RobustScaler"], key="clean_scaler"
    )
    st.session_state["scaler"] = scaler_choice

    explain(
        "Why scale features?",
        "Distance-based algorithms (like KMeans) measure similarity using numeric distance. "
        "Without scaling, a feature like Salary (0–100,000) will completely overpower Age (0–100) "
        "simply because of its larger numeric range — not because it's more important. "
        "<strong>StandardScaler</strong> (recommended): transforms each feature to mean=0 and std=1. "
        "<strong>MinMaxScaler</strong>: squeezes values to the range [0, 1]. "
        "<strong>RobustScaler</strong>: uses median and IQR instead of mean and std — "
        "the best choice when your data has many outliers you can't or don't want to remove.",
        kind="learn",
    )

    # ── Apply ──
    if st.button("Apply Cleaning & Continue →", type="primary", key="clean_apply"):
        if not keep_cols:
            st.error("Please select at least one column to keep.")
            st.stop()

        keep_cols = [c for c in keep_cols if c not in empty_cols]
        if not keep_cols:
            st.error("Every selected column is empty. Select at least one column that has values.")
            st.stop()

        wide = [c for c in get_cat_cols(df[keep_cols]) if df[c].nunique(dropna=True) > MAX_CATEGORIES]
        if wide:
            st.error(
                f"Text column(s) with more than {MAX_CATEGORIES} different values cannot be used: "
                f"{', '.join(map(str, wide))}. Remove them from the columns to keep."
            )
            st.stop()

        df_c = df[keep_cols].copy()
        df_c = apply_imputation(df_c, imputer_choice)
        df_c = apply_outlier_removal(df_c, outlier_method)

        # Validate enough data remains
        if len(df_c) < 10:
            st.error(f"Only {len(df_c)} rows remain after cleaning. Need at least 10 for clustering.")
            st.stop()

        _clear_downstream()
        # Features were built from the old cleaned data, so they go too.
        st.session_state.df_features = None
        st.session_state.created_features = []
        st.session_state.feature_flash = None
        st.session_state.df_clean = df_c
        st.session_state.preprocessing_done = True
        st.markdown(
            f'<div class="success-box"><strong>Cleaning applied!</strong> '
            f'{df_c.shape[0]} rows × {df_c.shape[1]} columns ready for feature engineering.</div>',
            unsafe_allow_html=True,
        )
        st.session_state.step = 3
        st.rerun()

   # nav_buttons(back_step=1, back_label="EDA", proceed_label="Apply & Continue →",
   #             proceed_key="clean_nav_proceed")
    nav_buttons(back_step=1, back_label="EDA", show_proceed=False)
    recovery_panel(2)


