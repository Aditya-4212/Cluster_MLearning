"""Step 5 - Results: cluster map, profiles, sweeps and downloads.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from components.ui import (
    explain,
    metric_strip,
    recovery_panel,
    section,
)
from config.settings import (
    SWEEP_MAX_ROWS,
    TSNE_MAX_ROWS,
)
from pipeline.common import _safe_html
from pipeline.report import generate_report
from utils.charts import (
    cluster_bar,
    cluster_heatmap,
    cluster_pie,
    elbow_chart,
    feature_importance_chart,
    radar_profile,
    scatter_clusters,
    scatter_matrix,
    silhouette_sweep,
)
from utils.data import (
    reduce_2d,
)

# ============================================================
# STEP 5 — RESULTS
# ============================================================

def step_results() -> None:
    section("Step 6 · Results & Visualisation")

    df_src = st.session_state.get("df_engineered")
    if df_src is None:
        df_src = st.session_state.get("df_clean")
    if df_src is None:
        df_src = st.session_state.get("df_raw")

    if df_src is None:
        st.warning("Run clustering first.")
        st.stop()

    X      = st.session_state.X_processed
    labels = st.session_state.labels
    metrics = st.session_state.metrics

    if labels is None or X is None:
        st.warning("Run clustering first.")
        st.stop()

    df_r = df_src.reset_index(drop=True).copy()

    if len(df_r) != len(labels):
        df_fallback = st.session_state.get("df_clean")
        if df_fallback is None:
            df_fallback = st.session_state.get("df_raw")
        if df_fallback is not None and len(df_fallback) == len(labels):
            df_r = df_fallback.reset_index(drop=True).copy()
        else:
            st.error("Row count mismatch between data and cluster labels. Please re-run clustering.")
            st.stop()

    df_r["Cluster"] = labels
    model_name = st.session_state.model_name

    st.markdown(
        f'<div class="success-box"><strong>Algorithm Used: {_safe_html(model_name)}</strong> '
        f'— clustering completed successfully.</div>',
        unsafe_allow_html=True,
    )

    # ── Score strip ──
    metric_strip(metrics, model_name)

    if metrics.get("Noise pts", 0) > 0:
        st.markdown(
            f'<div class="warn-box"><strong>{metrics["Noise pts"]} noise points</strong> '
            f'(DBSCAN label -1) — these are outliers not assigned to any cluster. '
            f'They are excluded from metric calculations.</div>',
            unsafe_allow_html=True,
        )

    explain(
        "How to read the scores?",
        "<strong>Silhouette Score</strong> (−1 to +1): measures how well each point fits its cluster "
        "vs neighbouring clusters. Above 0.5 indicates strong, well-separated clusters. "
        "Above 0.7 is excellent. Negative values suggest points may be mis-assigned. "
        "<strong>Davies-Bouldin</strong>: lower is better. It measures the average ratio of "
        "within-cluster scatter to between-cluster distance. "
        "<strong>Calinski-Harabasz</strong>: higher is better. Measures how dense and well-separated "
        "clusters are relative to each other. Use all three together — no single metric tells the full story.",
        kind="learn",
    )

    reduction = st.session_state.get("reduction", "PCA")
    if reduction == "t-SNE" and len(X) > TSNE_MAX_ROWS:
        st.info(f"t-SNE is slow on more than {TSNE_MAX_ROWS:,} rows, so the map uses PCA instead.")
        reduction = "PCA"

    tab_sc, tab_dist, tab_prof, tab_heat, tab_elbow, tab_exp = st.tabs([
        "Scatter", "Distribution", "Profiles",
        "Heatmap", "Elbow / Sweep", "Export"
    ])

    with tab_sc:
        with st.spinner(f"Computing {reduction} projection…"):
            X2d = reduce_2d(X, reduction)
        num_cols = [c for c in df_r.select_dtypes(include=np.number).columns if c != "Cluster"]
        hover_col = st.selectbox("Hover column", ["None"] + num_cols, key="hover")
        hover_s = (
            df_r[hover_col].reset_index(drop=True)
            if hover_col != "None" and len(df_r) == len(X2d)
            else None
        )
        st.plotly_chart(
            scatter_clusters(X2d, labels, f"Cluster Map · {reduction}", hover_s),
            use_container_width=True,
        )

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(cluster_bar(labels), use_container_width=True)
        with c2:
            st.plotly_chart(cluster_pie(labels), use_container_width=True)

    with tab_prof:
        fig_radar = radar_profile(df_r)
        if fig_radar:
            st.plotly_chart(fig_radar, use_container_width=True)
        fig_imp = feature_importance_chart(df_r)
        if fig_imp:
            st.plotly_chart(fig_imp, use_container_width=True)
        num_cols = [c for c in df_r.select_dtypes(include=np.number).columns if c != "Cluster"]
        if num_cols:
            section("Mean Values by Cluster")
            st.dataframe(df_r.groupby("Cluster")[num_cols].mean().round(3), use_container_width=True)

    with tab_heat:
        fig_heat = cluster_heatmap(df_r)
        if fig_heat:
            st.plotly_chart(fig_heat, use_container_width=True)
        fig_pair = scatter_matrix(df_r)
        if fig_pair:
            st.plotly_chart(fig_pair, use_container_width=True)

    with tab_elbow:
        max_k = st.slider("Max K", 3, 15, 10, key="elbow_max_k")
        X_sweep = X
        if len(X) > SWEEP_MAX_ROWS:
            sample_idx = np.random.default_rng(42).choice(len(X), SWEEP_MAX_ROWS, replace=False)
            X_sweep = X[np.sort(sample_idx)]
            st.caption(f"The K sweeps use a random sample of {SWEEP_MAX_ROWS:,} of the {len(X):,} rows, to keep them fast.")
        k_max = max(3, min(max_k, len(X_sweep) - 1))  # K cannot exceed the number of rows
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(elbow_chart(X_sweep, k_max), use_container_width=True)
        with c2:
            st.plotly_chart(silhouette_sweep(X_sweep, k_max), use_container_width=True)
        explain(
            "How to use these charts?",
            "<strong>Elbow chart</strong>: plots inertia (within-cluster sum of squares) vs K. "
            "The 'elbow' — the point where the curve bends and improvement slows — is a good K. "
            "If no clear elbow exists, the data may not have strong natural clusters. "
            "<strong>Silhouette sweep</strong>: plots the Silhouette Score for each K. "
            "Pick the K with the highest peak. Always use both charts together for a more reliable decision.",
            kind="learn",
        )

    with tab_exp:
        section("Export Your Results")

        # ── Report preview + download ──
        report_md = generate_report(df_r, metrics, model_name)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.download_button(
                "Clustered CSV",
                df_r.to_csv(index=False).encode(),
                "clustered_data.csv", "text/csv",
                use_container_width=True,
            )
        with c2:
            if st.session_state.model is not None:
                buf = io.BytesIO()
                joblib.dump(st.session_state.model, buf)
                st.download_button(
                    "Model (.joblib)",
                    buf.getvalue(),
                    "model.joblib",
                    use_container_width=True,
                )
        with c3:
            num_cols2 = [c for c in df_r.select_dtypes(include=np.number).columns if c != "Cluster"]
            if num_cols2:
                st.download_button(
                    "Stats Summary",
                    df_r.groupby("Cluster")[num_cols2].describe().to_csv().encode(),
                    "cluster_summary.csv", "text/csv",
                    use_container_width=True,
                )
        with c4:
            st.download_button(
                "Metrics CSV",
                pd.DataFrame([metrics]).to_csv(index=False).encode(),
                "metrics.csv", "text/csv",
                use_container_width=True,
            )
        with c5:
            st.download_button(
                "Full Report (.md)",
                report_md.encode(),
                "analysis_report.md",
                "text/markdown",
                use_container_width=True,
                help="Download a structured Markdown report of your entire analysis. Open in any text editor or convert to PDF via browser Print.",
            )

        # ── Report preview ──
        with st.expander("Preview Full Report"):
            st.markdown(report_md)

   # nav_buttons("View Learning Module →", proceed_step=6, back_step=4,
      #          back_label="Clustering", proceed_key="results_proceed")
   # nav_buttons(back_step=4,
            #    back_label="Clustering",)
    col1, col2 = st.columns([1, 5])

    with col1:
        if st.button("← Clustering", key="results_back"):
            st.session_state.step = 4
            st.rerun()
            
    recovery_panel(5)


