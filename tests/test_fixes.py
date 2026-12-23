"""Regression tests for the fixes made in the full review (one or more per fix)."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from streamlit.testing.v1 import AppTest

import pipeline.steps as steps
from config.settings import ALL_WIDGET_KEYS, SESSION_DEFAULTS
from pipeline.steps import _set_new_data, generate_report
from utils.data import (
    abs_zscores, apply_imputation, apply_outlier_removal,
    get_low_variance_features, preprocess_X,
)
from utils.metrics import compute_all_metrics

APP = Path(__file__).resolve().parents[1] / "app.py"


# ── helpers ─────────────────────────────────────────────────

def go(step, **state):
    at = AppTest.from_file(str(APP), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.session_state["step"] = step
    at.run()
    return at


def btn(at, key):
    for b in at.button:
        if b.key == key:
            return b
    raise AssertionError(f"button missing: {key}")


def ds(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n) * 3 + 5,
                         "f3": rng.normal(size=n) * 0.5})


def trained_state(df, k=3):
    X = preprocess_X(df, "StandardScaler", "Mean")
    labels = KMeans(k, n_init="auto", random_state=42).fit_predict(X)
    return X, labels


# ── 1. KNN with an empty column no longer crashes ───────────

def test_knn_with_an_empty_numeric_column_does_not_crash():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20), "c": [np.nan] * 20})
    out = apply_imputation(df, "KNN")
    assert out["a"].notna().all() and out["b"].notna().all()
    assert out["c"].isna().all()


def test_preprocess_leaves_out_empty_columns_and_still_works():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=20), "c": [np.nan] * 20})
    assert preprocess_X(df, "StandardScaler", "KNN").shape == (20, 1)
    assert preprocess_X(df, "StandardScaler", "Mean").shape == (20, 1)


# ── 2. IQR no longer wipes out rows when quartiles are equal ─

def test_iqr_skips_a_column_with_no_spread():
    df = pd.DataFrame({"x": [0.0] * 80 + list(np.linspace(5, 6, 20))})
    out = apply_outlier_removal(df, "IQR (1.5×IQR)")
    assert len(out) == 100


def test_iqr_still_removes_a_real_outlier_next_to_a_spread_column():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": list(rng.normal(0, 1, 50)) + [100.0]})
    out = apply_outlier_removal(df, "IQR (1.5×IQR)")
    assert 100.0 not in out["x"].values


# ── 3. Low-variance check does not depend on units ──────────

def test_small_scale_feature_is_not_flagged():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"big": rng.normal(1000, 300, 200), "small": rng.normal(0, 0.05, 200)})
    assert get_low_variance_features(df) == []


def test_constant_feature_is_still_flagged():
    df = pd.DataFrame({"flat": [3.0] * 30, "wide": np.arange(30.0)})
    assert get_low_variance_features(df) == ["flat"]


# ── 4. Z-score: no warnings, constant columns give zero ─────

def test_zscore_of_constant_column_is_zero_and_silent():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=50), "const": 3.0})
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        z = abs_zscores(df)
    assert not [w for w in seen if issubclass(w.category, RuntimeWarning)]
    assert (z["const"] == 0).all()


def test_zscore_matches_scipy_for_a_normal_column():
    from scipy.stats import zscore
    x = pd.Series(np.random.default_rng(1).normal(size=200))
    assert np.allclose(abs_zscores(x).to_numpy(), np.abs(zscore(x.to_numpy())))


# ── 5. One-hot encoding refuses very wide text columns ──────

def test_text_column_with_too_many_values_is_refused():
    df = pd.DataFrame({"n": np.arange(60.0), "name": [f"p{i}" for i in range(60)]})
    with pytest.raises(ValueError, match="cannot be one-hot encoded"):
        preprocess_X(df, "StandardScaler", "Mean")


# ── 6. Large inputs: silhouette is estimated on a sample ────

def test_metrics_on_more_than_10000_rows_are_quick_and_in_range():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12000, 2))
    labels = rng.integers(0, 3, 12000)
    m = compute_all_metrics(X, labels)
    assert -1.0 <= m["Silhouette ↑"] <= 1.0


# ── 7. Ratio with a zero denominator is blank, not infinite ─

def test_ratio_with_zero_denominator_is_blank_in_the_ui():
    df = ds()
    df["f2"] = df["f2"] * 0.0 + np.where(np.arange(len(df)) % 2 == 0, 0.0, 2.0)  # half zeros
    at = go(3, df_clean=df, preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    assert not at.exception
    feat = at.session_state["df_features"]["f1_per_f2"]
    assert not np.isinf(feat.to_numpy(dtype=float)).any()
    assert feat.isna().sum() == (df["f2"] == 0).sum()


# ── 8. Feature engineering never changes the cleaned data ───

def test_creating_a_feature_leaves_cleaned_data_unchanged():
    df = ds()
    at = go(3, df_clean=df, preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    assert not at.exception
    assert list(at.session_state["df_clean"].columns) == list(df.columns)
    assert "f1_per_f2" in at.session_state["df_features"].columns
    assert at.session_state["created_features"] == ["f1_per_f2"]


def test_restart_from_features_removes_the_created_features():
    df = ds()
    at = go(3, df_clean=df, preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    btn(at, "restart_step_3").click().run()
    assert not at.exception
    assert at.session_state["df_features"] is None
    assert at.session_state["created_features"] == []
    assert list(at.session_state["df_clean"].columns) == list(df.columns)


def test_new_feature_is_selected_for_clustering_by_default():
    at = go(3, df_clean=ds(), preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    selected = [m for m in at.multiselect if m.label == "Features to include in clustering"][0]
    assert "f1_per_f2" in selected.value


def test_success_message_is_shown_after_creating_a_feature():
    at = go(3, df_clean=ds(), preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    assert any("Created:" in s.value for s in at.success)


def test_recleaning_clears_features_and_their_list():
    df = ds()
    at = go(3, df_clean=df, preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    at.session_state["df_raw"] = df          # the Clean step needs the raw data loaded
    at.session_state["step"] = 2
    at.run()
    btn(at, "clean_apply").click().run()
    assert not at.exception
    assert at.session_state["df_features"] is None
    assert at.session_state["created_features"] == []


# ── 9. Empty columns are left out with a notice ─────────────

def test_clean_step_leaves_out_empty_columns():
    df = ds()
    df["empty"] = np.nan
    at = go(2, df_raw=df)
    assert any("Empty columns" in m.value for m in at.markdown)
    btn(at, "clean_apply").click().run()
    assert not at.exception
    assert "empty" not in at.session_state["df_clean"].columns


def test_clean_step_refuses_a_text_column_with_too_many_values():
    df = ds()
    df["name"] = [f"person_{i}" for i in range(len(df))]
    at = go(2, df_raw=df)
    keep = [s for s in at.multiselect if s.label == "Columns to KEEP for clustering"][0]
    keep.set_value(df.columns.tolist()).run()
    btn(at, "clean_apply").click().run()
    assert any("more than 50 different values" in e.value for e in at.error)
    assert at.session_state["df_clean"] is None


def test_drop_rows_with_no_columns_selected_does_not_crash():
    df = ds()
    df.loc[3, "f1"] = np.nan
    at = go(2, df_raw=df)
    [s for s in at.selectbox if s.label == "Imputation Strategy"][0].set_value("Drop Rows").run()
    [s for s in at.multiselect if s.label == "Columns to KEEP for clustering"][0].set_value([]).run()
    assert not at.exception


# ── 10. Scaler: the Cluster step starts from the Clean choice ─

def test_cluster_scaler_starts_from_clean_choice_and_is_recorded():
    df = ds()
    at = go(4, df_clean=df, preprocessing_done=True, scaler="MinMaxScaler")
    scaler_box = [s for s in at.selectbox if s.label == "Scaler"][0]
    assert scaler_box.value == "MinMaxScaler"
    btn(at, "train_manual").click().run()
    assert not at.exception
    assert at.session_state["model_scaler"] == "MinMaxScaler"


def test_report_shows_the_scaler_used_for_clustering():
    import streamlit as st
    st.session_state["scaler"] = "MinMaxScaler"
    st.session_state["model_scaler"] = "RobustScaler"
    st.session_state["imputer"] = "Mean"
    st.session_state["outlier_method"] = "None"
    st.session_state["reduction"] = "PCA"
    df = ds().assign(Cluster=[0, 1, 2] * 20)
    md = generate_report(df, {"Clusters": 3}, "KMeans")
    assert "| Scaler used for clustering | RobustScaler |" in md


# ── 11. Agglomerative limit and AutoML skipping ─────────────

def test_agglomerative_refused_above_the_row_limit(monkeypatch):
    monkeypatch.setattr("pipeline.clustering.AGGLOMERATIVE_MAX_ROWS", 20)
    at = go(4, df_clean=ds(60), preprocessing_done=True)
    [s for s in at.selectbox if s.label == "Algorithm"][0].set_value("Agglomerative").run()
    btn(at, "train_manual").click().run()
    assert any("limited to 20 rows" in e.value for e in at.error)
    assert at.session_state["clustering_done"] is False


def test_automl_skips_agglomerative_above_the_row_limit(monkeypatch):
    monkeypatch.setattr("pipeline.clustering.AGGLOMERATIVE_MAX_ROWS", 20)
    at = go(4, df_clean=ds(60), preprocessing_done=True)
    btn(at, "run_automl").click().run()
    assert not at.exception
    algos = {r["Algorithm"] for r in at.session_state["automl_results"]}
    assert "Agglomerative" not in algos and "KMeans" in algos
    assert any("Agglomerative was skipped" in c.value for c in at.caption)


# ── 12. Results: t-SNE fallback and sampled sweeps ──────────

def _results_state(df, reduction="PCA"):
    X, labels = trained_state(df)
    return dict(df_clean=df, X_processed=X, labels=labels,
                model=KMeans(3, n_init="auto", random_state=42).fit(X), model_name="KMeans",
                metrics=compute_all_metrics(X, labels), clustering_done=True,
                preprocessing_done=True, reduction=reduction)


def test_tsne_falls_back_to_pca_above_the_limit(monkeypatch):
    monkeypatch.setattr("pipeline.results.TSNE_MAX_ROWS", 10)
    at = go(5, **_results_state(ds(60), reduction="t-SNE"))
    assert not at.exception
    assert any("uses PCA instead" in i.value for i in at.info)


def test_sweeps_use_a_sample_above_the_limit(monkeypatch):
    monkeypatch.setattr("pipeline.results.SWEEP_MAX_ROWS", 20)
    at = go(5, **_results_state(ds(60)))
    assert not at.exception
    assert any("random sample of 20" in c.value for c in at.caption)


# ── 13. Navigation and recovery controls ────────────────────

def test_back_buttons_on_clean_and_features():
    at = go(2, df_raw=ds())
    btn(at, "nav_back_1").click().run()
    assert at.session_state.step == 1
    at = go(3, df_clean=ds(), preprocessing_done=True)
    btn(at, "nav_back_2").click().run()
    assert at.session_state.step == 2


def test_cluster_page_has_recovery_options():
    at = go(4, df_clean=ds(), preprocessing_done=True)
    assert btn(at, "restart_step_4") is not None


# ── 14. Start over and new data clear the choices ───────────

def test_start_over_clears_data_uploader_and_choices():
    at = go(2, df_raw=ds())
    nonce = at.session_state["uploader_nonce"]
    btn(at, "restart_all").click().run()
    btn(at, "confirm_reset_yes").click().run()
    assert not at.exception
    assert at.session_state["df_raw"] is None
    assert at.session_state["step"] == 0
    assert at.session_state["uploader_nonce"] == nonce + 1
    for key in ALL_WIDGET_KEYS:
        assert key not in at.session_state, key


def test_learn_start_fresh_also_clears_everything():
    at = go(6, df_raw=ds(), df_clean=ds())
    btn(at, "learn_new_analysis").click().run()
    btn(at, "learn_confirm_reset").click().run()
    assert not at.exception
    assert at.session_state["df_raw"] is None
    assert at.session_state["df_clean"] is None


def test_loading_a_different_dataset_clears_column_choices():
    import streamlit as st
    st.session_state["df_raw"] = ds()
    st.session_state["clean_keep"] = ["f1"]
    st.session_state["feat_selected"] = ["f1"]
    _set_new_data(pd.DataFrame({"x": range(30), "y": range(30)}))
    assert "clean_keep" not in st.session_state
    assert "feat_selected" not in st.session_state


def test_session_defaults_are_unchanged_by_a_run():
    at = go(3, df_clean=ds(), preprocessing_done=True)
    btn(at, "create_ratio").click().run()
    assert SESSION_DEFAULTS["created_features"] == []
    assert SESSION_DEFAULTS["df_features"] is None


def test_more_clusters_than_distinct_rows_shows_a_warning():
    df = pd.DataFrame({"a": [1.0] * 15 + [2.0] * 15, "b": [5.0] * 15 + [6.0] * 15})
    at = go(4, df_clean=df, preprocessing_done=True)
    btn(at, "train_manual").click().run()
    assert not at.exception
    assert any("distinct rows" in w.value for w in at.warning)
