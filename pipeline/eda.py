"""Step 1 - EDA: summary statistics, distributions, correlations and outliers.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui import (
    explain,
    nav_buttons,
    recovery_panel,
    section,
)
from pipeline.common import _need
from utils.charts import (
    cat_bar,
    correlation_heatmap,
    eda_scatter,
    feature_boxplot,
    feature_histogram,
    outlier_scatter,
)
from utils.data import (
    abs_zscores,
    get_cat_cols,
    get_high_corr_pairs,
    get_numeric_cols,
)

# ============================================================
# STEP 1 — EDA
# ============================================================

def step_eda() -> None:
    section("Step 2 · Exploratory Data Analysis")
    _need("df_raw", "Please load a dataset first.")
    df = st.session_state.df_raw

    explain(
        "What is EDA?",
        "<strong>Exploratory Data Analysis (EDA)</strong> is the practice of systematically "
        "examining your data before modelling. Professional data scientists spend 60–80% of "
        "their project time here — not training models. EDA answers: What shape is my data? "
        "Are there outliers? Which features are correlated? What scale are the values? "
        "Understanding these things guides every decision in the steps that follow.",
        kind="learn",
    )

    num_cols = get_numeric_cols(df)
    cat_cols = get_cat_cols(df)

    # Tab order reordered: Statistics first, then Distributions (natural exploration path)
    tab_stats, tab_dist, tab_corr, tab_out, tab_cat = st.tabs([
        "Statistics", "Distributions", "Correlations", "Outliers", "Categorical"
    ])

    # ── Statistics (first — understand scale before visualising) ──
    with tab_stats:
        section("Descriptive Statistics")
        if num_cols:
            st.dataframe(df[num_cols].describe().round(3), use_container_width=True)
        explain(
            "What do these numbers mean?",
            "<strong>count</strong> = non-missing rows · "
            "<strong>mean</strong> = average · "
            "<strong>std</strong> = standard deviation (how spread out values are) · "
            "<strong>min/max</strong> = extremes · "
            "<strong>25%/50%/75%</strong> = quartiles. "
            "A large std relative to mean indicates the feature may need scaling before clustering. "
            "Features with very different scales (Age 0–100 vs Salary 0–100,000) will skew "
            "distance-based algorithms like KMeans unless you standardise them.",
            kind="learn",
        )

    # ── Distributions ──
    with tab_dist:
        section("Feature Distributions")
        if num_cols:
            feat = st.selectbox("Select feature", num_cols, key="eda_feat")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(feature_histogram(df, feat), use_container_width=True)
            with c2:
                st.plotly_chart(feature_boxplot(df, feat), use_container_width=True)

            if len(num_cols) >= 2:
                section("Feature vs Feature Scatter")
                c1, c2, c3 = st.columns(3)
                fx = c1.selectbox("X axis", num_cols, key="sc_x")
                fy = c2.selectbox("Y axis", num_cols, index=min(1, len(num_cols) - 1), key="sc_y")
                color_by = c3.selectbox("Color by", ["None"] + cat_cols, key="sc_c")
                color_col = None if color_by == "None" else color_by
                st.plotly_chart(eda_scatter(df, fx, fy, color_col), use_container_width=True)
        else:
            st.info("No numeric features found.")

    # ── Correlations ──
    with tab_corr:
        section("Correlation Matrix")
        if len(num_cols) >= 2:
            st.plotly_chart(correlation_heatmap(df[num_cols]), use_container_width=True)
            high = get_high_corr_pairs(df)
            if high:
                st.markdown(
                    f'<div class="warn-box"><strong>High Correlation:</strong> '
                    f'{len(high)} pair(s) with |r| > 0.8. Consider removing one from each pair in the Clean step.</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    pd.DataFrame(high, columns=["Feature A", "Feature B", "r"]),
                    hide_index=True, use_container_width=True,
                )
            explain(
                "What does correlation mean?",
                "<strong>Correlation (r)</strong> measures how closely two features move together. "
                "<strong>+1</strong> = perfectly in sync · <strong>-1</strong> = perfectly opposite · "
                "<strong>0</strong> = no relationship. Features with |r| > 0.8 carry redundant "
                "information — including both in clustering is like voting twice for the same thing. "
                "It's generally better to drop one of each highly-correlated pair.",
                kind="learn",
            )
        else:
            st.info("Need at least 2 numeric features.")

    # ── Outliers ──
    with tab_out:
        section("Outlier Detection")
        if num_cols:
            sel = st.selectbox("Feature", num_cols, key="out_feat")
            col_data = df[sel].dropna()
            z = abs_zscores(col_data).to_numpy()
            q25, q75 = col_data.quantile(0.25), col_data.quantile(0.75)
            iqr = q75 - q25
            iqr_low  = q25 - 1.5 * iqr
            iqr_high = q75 + 1.5 * iqr

            c1, c2, c3 = st.columns(3)
            c1.metric("Z-Score Outliers (|z|>3)", int((z > 3).sum()))
            c2.metric("IQR Outliers", int(((col_data < iqr_low) | (col_data > iqr_high)).sum()))
            c3.metric("Total Rows", len(col_data))

            st.plotly_chart(outlier_scatter(col_data, z, sel), use_container_width=True)

            explain(
                "What are outliers?",
                "Outliers are data points that differ dramatically from others. "
                "<strong>Z-score</strong>: flags points more than 3 standard deviations from the mean. "
                "<strong>IQR method</strong>: flags points beyond 1.5× the interquartile range (the distance between the 25th and 75th percentile). "
                "KMeans is very sensitive to outliers — a single extreme value can drag an entire cluster off-centre. "
                "DBSCAN, by contrast, naturally classifies outliers as 'noise' rather than forcing them into a cluster.",
                kind="learn",
            )

    # ── Categorical ──
    with tab_cat:
        section("Categorical Features")
        if cat_cols:
            sel_c = st.selectbox("Column", cat_cols, key="cat_sel")
            st.plotly_chart(cat_bar(df[sel_c], sel_c), use_container_width=True)
            explain(
                "How are categorical features handled?",
                "Categorical features (text/object columns) cannot be used directly in distance-based "
                "algorithms because there's no numeric meaning to 'Male' vs 'Female' or 'Red' vs 'Blue'. "
                "The app automatically applies <strong>one-hot encoding</strong>: each unique category "
                "becomes its own binary (0/1) column. For example, 'Gender' with values Male/Female becomes "
                "two columns: Gender_Male and Gender_Female.",
                kind="learn",
            )
        else:
            st.info("No categorical features found.")

    st.session_state.eda_done = True
    nav_buttons("Proceed to Data Cleaning →", proceed_step=2, back_step=0, back_label="Load Data", proceed_key="eda_proceed")
    recovery_panel(1)


