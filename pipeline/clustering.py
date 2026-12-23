"""Step 4 - Clustering: pick an algorithm, train it, or run AutoML.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import (
    DBSCAN,
    AgglomerativeClustering,
    KMeans,
)

from components.ui import (
    explain,
    nav_buttons,
    recovery_panel,
    section,
)
from config.settings import (
    AGGLOMERATIVE_MAX_ROWS,
    ALGO_INFO,
    SCALER_OPTIONS,
)
from pipeline.common import _safe_html, _search_scores
from utils.charts import (
    automl_comparison_chart,
)
from utils.data import (
    preprocess_X,
)
from utils.metrics import compute_all_metrics

# ============================================================
# STEP 4 — CLUSTERING
# ============================================================

def step_cluster() -> None:
    section("Step 5 · Clustering")
    df = st.session_state.df_engineered if st.session_state.df_engineered is not None else st.session_state.df_clean
    if df is None:
        st.warning("Complete previous steps first.")
        st.stop()

    # ── Warn if skipped cleaning ──
    if not st.session_state.get("preprocessing_done"):
        st.markdown(
            '<div class="warn-box"><strong>Cleaning step skipped.</strong> '
            'Results may be unreliable for datasets with text columns, missing values, '
            'or very different numeric scales. Consider going back to run Step 3 first.</div>',
            unsafe_allow_html=True,
        )

    # ── Warn if only 1 column ──
    if len(df.columns) < 2:
        st.error("Need at least 2 columns to cluster. Go back to Feature Engineering and select more features.")
        st.stop()

    explain(
        "What happens in this step?",
        "Clustering is <strong>unsupervised machine learning</strong> — unlike classification, "
        "we don't predict a known label. Instead, the algorithm discovers natural groups in the data "
        "based on similarity. Points that are close together in feature space end up in the same cluster. "
        "You choose the algorithm and its settings; the algorithm finds the groups automatically. "
        "Use <strong>Manual Mode</strong> to understand each algorithm, or <strong>AutoML Mode</strong> "
        "to let the app try dozens of configurations and pick the best one automatically.",
        kind="learn",
    )

    mode_tab, auto_tab = st.tabs(["Manual Mode", "AutoML Mode"])

    # ── Manual ──
    with mode_tab:
        section("Choose Your Algorithm")
        algo = st.selectbox("Algorithm", list(ALGO_INFO.keys()), key="algo_select")
        info = ALGO_INFO[algo]

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(
                f'<div class="card">'
                f'<div style="font-family:sans-serif;font-size:0.65rem;letter-spacing:0.12em;'
                f'text-transform:uppercase;color:#b45309;margin-bottom:0.4rem">{_safe_html(info["level"])}</div>'
                f'<div style="font-size:0.85rem;color:#5b6170;line-height:1.6">{info["desc"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="card">'
                f'<div style="margin-bottom:0.6rem">'
                f'<div style="font-family:sans-serif;font-size:0.65rem;color:#047857;'
                f'letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.3rem">Best when</div>'
                f'<div style="font-size:0.85rem;color:#5b6170">{info["best"]}</div>'
                f'</div>'
                f'<div>'
                f'<div style="font-family:sans-serif;font-size:0.65rem;color:#be123c;'
                f'letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.3rem">Avoid when</div>'
                f'<div style="font-size:0.85rem;color:#5b6170">{info["worst"]}</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        section("Hyperparameters")
        params = _algo_params_ui(algo)
        scaler_c = st.selectbox(
            "Scaler",
            SCALER_OPTIONS,
            index=_scaler_index(),
            key="c_scaler",
            help="Starts from the scaler chosen in the Clean step.",
        )

        reduction_c = st.selectbox(
            "Visualisation",
            ["PCA", "t-SNE"],
            key="c_red",
        )

        st.session_state["reduction"] = reduction_c

        if st.button("Train Model", type="primary", key="train_manual"):
            _train_model(df, algo, params, scaler_c)

        # Show Results button after successful training
        if st.session_state.get("clustering_done", False):
            st.success("Model trained successfully!")

            if st.button("View Results →", type="primary", key="goto_results_1"):
                st.session_state.step = 5
                st.rerun()

    # ── AutoML ──
    with auto_tab:
        section("AutoML — Automated Model Selection")
        explain(
            "What does AutoML do?",
            "AutoML tries <strong>dozens of algorithm and hyperparameter combinations</strong> "
            "automatically and selects the configuration that achieves the best Silhouette Score. "
            "It tests KMeans with different K values, Agglomerative with different linkage methods, "
            "and DBSCAN with different epsilon values. "
            "This is the best starting point when you're not sure which algorithm suits your data.",
            kind="learn",
        )

        scaler_a    = st.selectbox("Scaler", SCALER_OPTIONS, index=_scaler_index(), key="a_scaler",
                                   help="Starts from the scaler chosen in the Clean step.")
        reduction_a = st.selectbox("Visualisation", ["PCA", "t-SNE"], key="a_red")
        n_km        = st.slider("KMeans: max K to try", 2, 12, 8, key="automl_k")

        if len(df) > AGGLOMERATIVE_MAX_ROWS:
            st.caption(f"Agglomerative configurations are skipped for more than {AGGLOMERATIVE_MAX_ROWS:,} rows.")
        if st.button("Run AutoML", type="primary", key="run_automl"):
            _run_automl(df, scaler_a, reduction_a, n_km)

        nav_buttons(
            back_step=3,
            back_label="Features",
            proceed_step=5,   # IMPORTANT
            proceed_label="View Results →",
            proceed_key="cluster_nav"
        )

    recovery_panel(4)


def _scaler_index() -> int:
    """Index of the scaler chosen in the Clean step, so the Cluster step starts from it."""
    chosen = st.session_state.get("scaler", "StandardScaler")
    return SCALER_OPTIONS.index(chosen) if chosen in SCALER_OPTIONS else 0


def _algo_params_ui(algo: str) -> dict:
    params: dict = {}
    if algo == "KMeans":
        c1, c2, c3 = st.columns(3)
        params["n_clusters"] = c1.slider("Clusters (k)", 2, 15, 3, key="km_k")
        params["init"]       = c2.selectbox("Init", ["k-means++", "random"], key="km_init")
        params["max_iter"]   = c3.slider("Max iterations", 100, 1000, 300, step=50, key="km_iter")
        explain("KMeans Parameters",
                "<strong>k</strong>: the number of clusters you expect. Use the Elbow and Silhouette "
                "charts in Step 6 Results to tune this. "
                "<strong>k-means++</strong>: a smarter initialisation method that spreads starting "
                "centres apart — almost always better than random. "
                "<strong>max_iter</strong>: how many reassignment cycles the algorithm runs. "
                "300 is almost always sufficient.", kind="learn")
    elif algo == "DBSCAN":
        c1, c2 = st.columns(2)
        params["eps"]         = c1.slider("ε (epsilon)", 0.05, 3.0, 0.5, step=0.05, key="db_eps")
        params["min_samples"] = c2.slider("Min Samples", 2, 30, 5, key="db_min")
        explain("DBSCAN Parameters",
                "<strong>ε (epsilon)</strong>: the maximum distance between two points for them to "
                "be considered neighbours. Too small = everything becomes noise. Too large = clusters merge. "
                "A good starting point: look at the k-distance graph (sort each point's distance to "
                "its 5th nearest neighbour; the 'knee' is a good ε). "
                "<strong>min_samples</strong>: how many neighbours a point needs to be a 'core point'. "
                "Rule of thumb: set to 2 × number of features.", kind="learn")
    elif algo == "Agglomerative":
        c1, c2 = st.columns(2)
        params["n_clusters"] = c1.slider("Clusters", 2, 15, 3, key="agg_k")
        params["linkage"]    = c2.selectbox("Linkage", ["ward", "complete", "average", "single"], key="agg_link")
        explain("Agglomerative Parameters",
                "<strong>ward</strong>: merges clusters that minimise the increase in total within-cluster "
                "variance. Usually the best choice. "
                "<strong>complete</strong>: merges clusters based on their maximum pairwise distance — "
                "tends to produce compact, similarly-sized clusters. "
                "<strong>average</strong>: uses the mean of all pairwise distances. "
                "<strong>single</strong>: uses the minimum distance — can create long chain-like clusters.", kind="learn")
    return params


def _build_model(algo: str, params: dict):
    """Instantiate sklearn model from algo name + params dict (no eval() used)."""
    if algo == "KMeans":
        return KMeans(
            n_clusters=params.get("n_clusters", 3),
            init=params.get("init", "k-means++"),
            max_iter=params.get("max_iter", 300),
            random_state=42, n_init="auto",
        )
    elif algo == "DBSCAN":
        return DBSCAN(
            eps=params.get("eps", 0.5),
            min_samples=params.get("min_samples", 5),
        )
    elif algo == "Agglomerative":
        return AgglomerativeClustering(
            n_clusters=params.get("n_clusters", 3),
            linkage=params.get("linkage", "ward"),
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")


def _train_model(df: pd.DataFrame, algo: str, params: dict, scaler: str) -> None:
    if algo == "Agglomerative" and len(df) > AGGLOMERATIVE_MAX_ROWS:
        st.error(
            f"Agglomerative clustering is limited to {AGGLOMERATIVE_MAX_ROWS:,} rows, because its memory "
            f"use grows with the square of the row count. Your data has {len(df):,} rows. "
            "Try KMeans or DBSCAN, or work with a sample of your data."
        )
        return
    try:
        with st.spinner(f"Training {algo}… this may take a moment for large datasets."):
            X = preprocess_X(df, scaler, st.session_state.get("imputer", "Mean"))
            n_distinct = len(np.unique(X, axis=0))
            if algo in ("KMeans", "Agglomerative") and params.get("n_clusters", 0) > n_distinct:
                st.warning(
                    f"You asked for {params['n_clusters']} clusters, but the data has only "
                    f"{n_distinct} distinct rows, so some clusters will be empty or identical."
                )
            model  = _build_model(algo, params)
            labels = model.fit_predict(X)
            st.session_state.X_processed    = X
            st.session_state.model          = model
            st.session_state.model_name     = algo
            st.session_state.model_scaler   = scaler
            st.session_state.labels         = labels
            st.session_state.metrics        = compute_all_metrics(X, labels)
            st.session_state.clustering_done = True

        metrics = st.session_state.metrics
        n = metrics.get("Clusters", "?")
        sil = metrics.get("Silhouette ↑", "—")

        st.markdown(
            f'<div class="success-box"><strong>Training complete!</strong> '
            f'Found <strong>{n} clusters</strong>. '
            f'Silhouette Score: <strong>{sil}</strong> '
            f'{"(good — >0.5 is strong)" if isinstance(sil, float) and sil > 0.5 else ""}'
            f'</div>',
            unsafe_allow_html=True,
        )

       # if st.button("View Results →", type="primary", key="goto_results_2"):
           # st.session_state.step = 5
           # st.rerun()

    except Exception as e:
        st.error(f"Training failed: {_safe_html(e)}")
        st.caption("Tip: try a different algorithm, fewer clusters, or go back to adjust your features.")


# AutoML will not choose a configuration that leaves more than this share of rows as noise.
AUTOML_MAX_NOISE_SHARE = 0.20


def _run_automl(df: pd.DataFrame, scaler: str, reduction: str, n_km: int) -> None:
    try:
        X = preprocess_X(df, scaler, st.session_state.get("imputer", "Mean"))
    except ValueError as e:
        st.error(str(e))
        return
    st.session_state.X_processed  = X
    st.session_state["reduction"] = reduction
    st.session_state.model_scaler = scaler

    _MAX_AUTOML_ROWS = 5000
    X_search = X
    if len(X) > _MAX_AUTOML_ROWS:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), _MAX_AUTOML_ROWS, replace=False)
        X_search = X[idx]

    # Build configs — all stored as proper dicts (no eval() needed)
    configs: list[tuple] = []
    for k in range(2, n_km + 1):
        configs.append(("KMeans", {"n_clusters": k, "init": "k-means++", "max_iter": 300}))
    include_agglo = len(X) <= AGGLOMERATIVE_MAX_ROWS
    for k in range(2, 6):
        for link in ["ward", "complete", "average"]:
            if include_agglo:
                configs.append(("Agglomerative", {"n_clusters": k, "linkage": link}))
    for eps in [0.2, 0.4, 0.6, 0.8, 1.0]:
        configs.append(("DBSCAN", {"eps": eps, "min_samples": 5}))

    total    = len(configs)
    prog     = st.progress(0)
    status   = st.empty()
    results: list[dict] = []
    t_start  = time.time()
    failed   = 0

    for i, (name, cfg) in enumerate(configs):
        prog.progress((i + 1) / total)

        # Estimate time remaining
        elapsed = time.time() - t_start
        if i > 0:
            eta = int((elapsed / i) * (total - i))
            eta_str = f" — ~{eta}s remaining" if eta > 1 else " — almost done"
        else:
            eta_str = ""

        status.markdown(
            f'<div style="font-family:sans-serif;font-size:0.75rem;color:#5b6170;">'
            f'Testing {_safe_html(name)} {_safe_html(str(cfg))} '
            f'({i+1}/{total}){_safe_html(eta_str)}</div>',
            unsafe_allow_html=True,
        )
        try:
            model  = _build_model(name, cfg)
            labels = model.fit_predict(X_search)
            arr    = np.array(labels)
            valid  = arr != -1
            n_c    = len(set(arr[valid]))
            if n_c < 2:
                failed += 1  # a single cluster cannot be scored, so this configuration is skipped
                continue
            sil, db = _search_scores(X_search, labels)
            results.append({
                "Algorithm":        name,
                "Config":           str(cfg),
                "Silhouette ↑":     sil,
                "Davies-Bouldin ↓": db,
                "Clusters":         n_c,
                # Store raw dict (not string) for safe reconstruction
                "_params":          cfg,
                "_algo":            name,
                "_noise":           float((arr == -1).mean()),
            })
        except Exception:
            failed += 1  # e.g. more clusters than rows; the other configurations still run
            continue

    prog.empty()
    status.empty()

    if not results:
        st.error("No valid configurations found. Try different cleaning settings or a smaller dataset.")
        return

    results.sort(key=lambda x: x["Silhouette ↑"], reverse=True)
    # Prefer the best-scoring configuration whose noise share is within AUTOML_MAX_NOISE_SHARE.
    # If none qualifies, fall back to the top result, as before.
    best = next((r for r in results if r["_noise"] <= AUTOML_MAX_NOISE_SHARE), results[0])

    # Reconstruct best model using stored dict — NO eval() needed
    best_model = _build_model(best["_algo"], best["_params"])
    best_labels = best_model.fit_predict(X)

    st.session_state.automl_results  = results
    st.session_state.model           = best_model
    st.session_state.model_name      = f"AutoML · {best['Algorithm']}"
    st.session_state.labels          = best_labels
    st.session_state.metrics         = compute_all_metrics(X, best_labels)
    st.session_state.clustering_done = True

    sil_full = st.session_state.metrics.get("Silhouette ↑")
    sil_txt = f"{sil_full:.4f}" if sil_full is not None else "n/a"
    st.markdown(
        f'<div class="success-box"><strong>AutoML complete.</strong> Best: '
        f'<strong>{_safe_html(best["Algorithm"])}</strong> '
        f'with config <code>{_safe_html(str(best["_params"]))}</code>. '
        f'Silhouette on all rows = <strong>{sil_txt}</strong> '
        f'({best["Clusters"]} clusters)</div>',
        unsafe_allow_html=True,
    )

    # Show top 15 results (hide internal keys)
    display = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results[:15]]
    st.dataframe(pd.DataFrame(display), use_container_width=True, hide_index=True)
    if len(X) > _MAX_AUTOML_ROWS:
        st.caption(f"Search scores use a random sample of {_MAX_AUTOML_ROWS} rows. "
                   f"The final model is fitted on all {len(X)} rows.")
    if not include_agglo:
        st.caption(f"Agglomerative was skipped because the data has more than {AGGLOMERATIVE_MAX_ROWS:,} rows.")
    if failed:
        st.caption(f"{failed} of {total} configurations could not be fitted on this data and were skipped.")

    if len(results) >= 3:
        st.plotly_chart(automl_comparison_chart(results), use_container_width=True)

  #  if st.button("View Results →", type="primary", key="automl_goto_results"):
      #  st.session_state.step = 5
      #  st.rerun()


