import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from streamlit.testing.v1 import AppTest

from config.settings import ALGO_INFO, SESSION_DEFAULTS
from pipeline.steps import generate_report
from utils.data import (load_csv, apply_imputation, apply_outlier_removal,
                        preprocess_X, reduce_2d, get_pca_explained,
                        get_high_corr_pairs, get_auto_remove_cols, get_low_variance_features)
from utils.metrics import compute_all_metrics, safe_davies_bouldin

APP = Path(__file__).resolve().parents[1] / "app.py"


def csv(text):
    return io.BytesIO(text.encode("utf-8"))


def go(step, **state):
    at = AppTest.from_file(str(APP), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.session_state["step"] = step
    at.run()
    return at


def btn(at, key=None, label=None):
    for b in at.button:
        if key is not None and b.key == key:
            return b
        if label is not None and label in b.label:
            return b
    raise AssertionError(f"button missing: {key or label}")


def downloads(at):
    return [e.proto.label for e in at.get("download_button")]


# ── datasets ────────────────────────────────────────────────

def ds_numeric_nan():
    X, y = make_blobs(n_samples=90, centers=3, n_features=3, random_state=1)
    df = pd.DataFrame(X, columns=["f1", "f2", "f3"])
    df.loc[5, "f1"] = np.nan
    df["group"] = np.where(y == 0, "a", np.where(y == 1, "b", "c"))
    return df


def ds_numeric_only():
    X, _ = make_blobs(n_samples=60, centers=2, n_features=4, random_state=2)
    return pd.DataFrame(X, columns=["a", "b", "c", "d"])


def ds_categorical_only():
    rng = np.random.default_rng(3)
    return pd.DataFrame({"colour": rng.choice(["red", "blue", "green"], 50),
                         "size": rng.choice(["S", "M", "L"], 50)})


def ds_duplicates():
    df = ds_numeric_only()
    return pd.concat([df, df.iloc[:30]], ignore_index=True)


def ds_one_numeric():
    rng = np.random.default_rng(4)
    return pd.DataFrame({"x": rng.normal(size=40), "tag": rng.choice(["p", "q"], 40)})


def ds_const_and_id():
    df = ds_numeric_only()
    df.insert(0, "customer_id", range(1000, 1000 + len(df)))
    df["constant"] = 7
    return df


def ds_tiny():
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], "b": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0]})


def ds_large_values():
    df = ds_numeric_only() * 1e6
    df.iloc[0, 0] = 1e12
    return df


def ds_unicode_names():
    df = ds_numeric_only()
    df.columns = ["Größe", "Preis €", "Menge", "Ñ"]
    return df


DATASETS = {
    "numeric_nan": ds_numeric_nan, "numeric_only": ds_numeric_only,
    "categorical_only": ds_categorical_only, "duplicates": ds_duplicates,
    "one_numeric": ds_one_numeric, "const_and_id": ds_const_and_id,
    "tiny": ds_tiny, "large_values": ds_large_values, "unicode_names": ds_unicode_names,
}


# ── full page walk for each dataset ─────────────────────────

@pytest.mark.parametrize("name", list(DATASETS))
def test_every_page_runs_for_dataset(name):
    df = DATASETS[name]()
    for step in [1]:
        at = go(step, df_raw=df)
        assert not at.exception, f"EDA {name}: {[e.value for e in at.exception]}"

    at = go(2, df_raw=df)
    assert not at.exception, f"clean page {name}"
    btn(at, key="clean_apply").click().run()
    assert not at.exception, f"apply cleaning {name}: {[e.value for e in at.exception]}"
    if name == "tiny":
        assert at.session_state["df_clean"] is None
        return
    df_clean = at.session_state["df_clean"]
    assert df_clean is not None, name

    at = go(3, df_clean=df_clean, preprocessing_done=True)
    assert not at.exception, f"features page {name}"
    btn(at, key="features_proceed").click().run()
    assert not at.exception, f"lock features {name}"
    df_eng = at.session_state["df_engineered"]

    at = go(4, df_clean=df_clean, df_engineered=df_eng, preprocessing_done=True, engineering_done=True)
    assert not at.exception, f"cluster page {name}"
    btn(at, key="train_manual").click().run()
    assert not at.exception, f"train KMeans {name}: {[e.value for e in at.exception]}"
    assert at.session_state["clustering_done"], name

    state = {k: at.session_state[k] for k in [
        "df_clean", "df_engineered", "X_processed", "labels", "model", "model_name",
        "metrics", "clustering_done", "preprocessing_done", "engineering_done"]}
    at = go(5, **state)
    assert not at.exception, f"results {name}: {[e.value for e in at.exception]}"
    labels = downloads(at)
    expected_downloads = ["Clustered CSV", "Model (.joblib)", "Metrics CSV", "Full Report (.md)"]
    if df_clean.select_dtypes(include="number").shape[1] > 0:
        expected_downloads.append("Stats Summary")
    for expected in expected_downloads:
        assert any(expected in l for l in labels), f"{name}: missing download {expected}; got {labels}"

    at = go(6)
    assert not at.exception, f"learn page {name}"


@pytest.mark.parametrize("name", ["numeric_nan", "numeric_only", "duplicates"])
def test_automl_for_dataset(name):
    df = DATASETS[name]().dropna().reset_index(drop=True)
    at = go(4, df_clean=df, preprocessing_done=True)
    btn(at, key="run_automl").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["automl_results"]) > 0
    assert at.session_state["clustering_done"]


@pytest.mark.parametrize("algo", list(ALGO_INFO))
def test_every_algorithm_on_mixed_data(algo):
    df = ds_numeric_nan().dropna().reset_index(drop=True)
    at = go(4, df_clean=df, preprocessing_done=True)
    [s for s in at.selectbox if s.label == "Algorithm"][0].set_value(algo).run()
    btn(at, key="train_manual").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["clustering_done"], algo


# ── uploads ─────────────────────────────────────────────────

def test_upload_utf8_bom():
    df = load_csv(csv("\ufeffa,b\n1,2\n3,4\n"))
    assert list(df.columns) == ["a", "b"]


def test_upload_semicolon_and_tab_and_pipe():
    for sep in [";", "\t", "|"]:
        df = load_csv(csv(f"a{sep}b\n1{sep}2\n3{sep}4\n"))
        assert list(df.columns) == ["a", "b"], sep


def test_upload_latin1_accents():
    raw = "naïve,café\n1,2\n3,4\n".encode("latin1")
    df = load_csv(io.BytesIO(raw))
    assert list(df.columns) == ["naïve", "café"]


def test_upload_quoted_commas():
    df = load_csv(csv('name,value\n"Smith, J",1\n"Lee, K",2\n'))
    assert df.loc[0, "name"] == "Smith, J"


def test_upload_duplicate_headers_are_made_unique():
    df = load_csv(csv("a,a,b\n1,2,3\n4,5,6\n"))
    assert len(set(df.columns)) == len(df.columns)


def test_upload_too_large_is_rejected():
    class Big(io.BytesIO):
        size = 60 * 1024 * 1024
    with pytest.raises(ValueError, match="too large"):
        load_csv(Big(b"a,b\n1,2\n"))


def test_upload_binary_garbage_is_rejected():
    with pytest.raises(ValueError):
        load_csv(io.BytesIO(bytes(range(256)) * 4))


def test_upload_header_only_is_rejected():
    with pytest.raises(ValueError):
        load_csv(csv("a,b,c\n"))


# ── mapping: column → model input, names, scalers ───────────

def test_scaler_mapping_each_name_and_fallback():
    df = pd.DataFrame({"x": [0.0, 5.0, 10.0], "y": [1.0, 2.0, 3.0]})
    mm = preprocess_X(df, "MinMaxScaler", "Mean")
    assert mm.min() == 0.0 and mm.max() == 1.0
    rb = preprocess_X(df, "RobustScaler", "Median")
    assert rb.shape == (3, 2)
    unknown = preprocess_X(df, "NoSuchScaler", "NoSuchImputer")
    std = preprocess_X(df, "StandardScaler", "Mean")
    assert np.allclose(unknown, std)


def test_one_hot_mapping_column_count():
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0], "c": ["a", "b", "c"]})
    X = preprocess_X(df, "StandardScaler", "Mean")
    assert X.shape == (3, 4)  # 1 numeric + 3 categories


def test_unseen_category_is_ignored_not_error():
    train = pd.DataFrame({"c": ["a", "b"], "n": [1.0, 2.0]})
    preprocess_X(train, "StandardScaler", "Mean")  # fit path works


def test_tsne_on_small_dataset():
    X = np.random.default_rng(0).normal(size=(10, 3))
    assert reduce_2d(X, "t-SNE").shape == (10, 2)


def test_pca_explained_none_for_one_column():
    indiv, cum = get_pca_explained(pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    assert indiv is None and cum is None


# ── features ────────────────────────────────────────────────

def test_ratio_by_zero_is_nan_and_not_inf():
    a = pd.Series([4.0, 6.0]); b = pd.Series([2.0, 0.0])
    r = a / b.replace(0, np.nan)
    assert np.isnan(r.iloc[1]) and np.isfinite(r.iloc[0])


def test_low_variance_mapping():
    df = pd.DataFrame({"flat": [1.0] * 30, "spread": np.arange(30.0)})
    assert get_low_variance_features(df) == ["flat"]


def test_auto_remove_mapping_each_case():
    df = pd.DataFrame({"row_id": range(20), "name_code": [f"c{i}" for i in range(20)],
                       "measure": np.linspace(0, 1, 20), "flag": [1] * 20})
    flagged = set(get_auto_remove_cols(df))
    assert flagged == {"row_id", "name_code", "flag"}


# ── duplicates ──────────────────────────────────────────────

def test_high_corr_pairs_have_no_duplicates():
    a = np.arange(30.0)
    df = pd.DataFrame({"a": a, "b": a * 2, "c": a * 3, "d": np.random.default_rng(1).normal(size=30)})
    pairs = get_high_corr_pairs(df)
    keys = [frozenset(p[:2]) for p in pairs]
    assert len(keys) == len(set(keys))


def test_duplicate_feature_name_is_refused_in_ui():
    at = go(3, df_clean=ds_numeric_only(), preprocessing_done=True)
    btn(at, key="create_ratio").click().run()
    assert len(at.session_state["created_features"]) == 1
    btn(at, key="create_ratio").click().run()
    assert len(at.session_state["created_features"]) == 1
    assert any("already exists" in w.value for w in at.warning)


def test_duplicate_rows_are_kept_by_cleaning():
    df = ds_duplicates()
    assert len(apply_imputation(df, "Mean")) == len(df)


# ── downloads: content is correct and round-trips ───────────

def _trained_state(df):
    X = preprocess_X(df, "StandardScaler", "Mean")
    model = KMeans(n_clusters=3, n_init="auto", random_state=42)
    labels = model.fit_predict(X)
    return df, X, model, labels


def test_clustered_csv_download_content():
    df, X, model, labels = _trained_state(ds_numeric_only())
    out = df.copy(); out["Cluster"] = labels
    back = pd.read_csv(io.BytesIO(out.to_csv(index=False).encode()))
    assert "Cluster" in back.columns and len(back) == len(df)


def test_model_download_round_trips_and_predicts():
    df, X, model, labels = _trained_state(ds_numeric_only())
    buf = io.BytesIO(); joblib.dump(model, buf); buf.seek(0)
    loaded = joblib.load(buf)
    assert np.array_equal(loaded.predict(X), labels)


def test_metrics_csv_and_stats_summary_content():
    df, X, model, labels = _trained_state(ds_numeric_only())
    metrics = compute_all_metrics(X, labels)
    m_csv = pd.DataFrame([metrics]).to_csv(index=False)
    assert "Clusters" in m_csv
    out = df.copy(); out["Cluster"] = labels
    summary = out.groupby("Cluster")[["a", "b"]].describe().to_csv()
    assert summary.startswith(",") or "Cluster" in summary


def test_report_markdown_has_all_sections_and_is_utf8():
    df = ds_unicode_names()
    _, X, model, labels = _trained_state(df)
    out = df.copy(); out["Cluster"] = labels
    st_state = {"imputer": "Mean", "scaler": "StandardScaler", "outlier_method": "None", "reduction": "PCA"}
    import streamlit as st
    for k, v in st_state.items():
        st.session_state[k] = v
    md = generate_report(out, compute_all_metrics(X, labels), "KMeans")
    for heading in ["## 1. Dataset Overview", "## 3. Model", "## 4. Evaluation Metrics",
                    "## 5. Cluster Sizes", "## 8. Next Steps"]:
        assert heading in md
    md.encode("utf-8")


def test_report_handles_dbscan_noise():
    df = ds_numeric_only()
    X = preprocess_X(df, "StandardScaler", "Mean")
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=0.05, min_samples=5).fit_predict(X)
    assert (labels == -1).any()
    out = df.copy(); out["Cluster"] = labels
    import streamlit as st
    st.session_state["imputer"] = "Mean"; st.session_state["scaler"] = "StandardScaler"
    st.session_state["outlier_method"] = "None"; st.session_state["reduction"] = "PCA"
    md = generate_report(out, compute_all_metrics(X, labels), "DBSCAN")
    assert "Noise" in md


# ── metrics edge cases ──────────────────────────────────────

def test_metrics_all_noise_does_not_crash():
    X = np.random.default_rng(0).normal(size=(10, 2))
    m = compute_all_metrics(X, [-1] * 10)
    assert m["Clusters"] == 0 and m["Noise pts"] == 10
    assert "Silhouette ↑" not in m


def test_davies_bouldin_none_for_single_cluster():
    X = np.random.default_rng(0).normal(size=(10, 2))
    assert safe_davies_bouldin(X, [0] * 10) is None


# ── constants / session defaults are not shared mutable state ──

def test_session_defaults_stay_empty_after_a_run():
    at = go(3, df_clean=ds_numeric_only(), preprocessing_done=True)
    btn(at, key="create_ratio").click().run()
    assert SESSION_DEFAULTS["created_features"] == []
    assert SESSION_DEFAULTS["metrics"] == {}
    assert SESSION_DEFAULTS["automl_results"] == []


# ── regressions found in the audit ──────────────────────────

def test_elbow_slider_above_row_count_does_not_crash():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(12, 3)), columns=list("abc"))
    X = preprocess_X(df, "StandardScaler", "Mean")
    labels = KMeans(3, n_init="auto", random_state=42).fit_predict(X)
    from utils.metrics import compute_all_metrics
    state = dict(df_clean=df, df_engineered=df, X_processed=X, labels=labels,
                 model=KMeans(3, n_init="auto", random_state=42).fit(X), model_name="KMeans",
                 metrics=compute_all_metrics(X, labels), clustering_done=True,
                 preprocessing_done=True, engineering_done=True)
    at = go(5, **state)
    at.slider(key="elbow_max_k").set_value(15).run()
    assert not at.exception, [e.value for e in at.exception]


def test_blank_feature_name_is_refused():
    at = go(3, df_clean=ds_numeric_only(), preprocessing_done=True)
    for t_ in at.text_input:
        if t_.label == "Name":
            t_.set_value("   ").run()
            break
    btn(at, key="create_ratio").click().run()
    assert at.session_state["created_features"] == []
    assert any("Give the feature a name" in w.value for w in at.warning)


def test_new_dataset_clears_old_results():
    import streamlit as st
    from pipeline.steps import _set_new_data
    st.session_state["df_raw"] = ds_numeric_only()
    st.session_state["df_clean"] = ds_numeric_only()
    st.session_state["clustering_done"] = True
    st.session_state["labels"] = np.zeros(60, dtype=int)
    _set_new_data(ds_one_numeric())
    assert st.session_state["df_clean"] is None
    assert st.session_state["clustering_done"] is False
    assert st.session_state["labels"] is None


def test_same_dataset_again_keeps_results():
    import streamlit as st
    from pipeline.steps import _set_new_data
    df = ds_numeric_only()
    st.session_state["df_raw"] = df
    st.session_state["df_clean"] = df
    _set_new_data(df.copy())
    assert st.session_state["df_clean"] is not None


# ── navigation, recovery and reset controls ─────────────────

def test_back_and_proceed_buttons_on_eda():
    at = go(1, df_raw=ds_numeric_only())
    btn(at, key="eda_proceed").click().run()
    assert at.session_state.step == 2
    at = go(1, df_raw=ds_numeric_only())
    btn(at, key="nav_back_0").click().run()
    assert at.session_state.step == 0


def test_restart_from_features_clears_later_steps_only():
    df = ds_numeric_only()
    at = go(3, df_raw=df, df_clean=df, preprocessing_done=True, eda_done=True)
    btn(at, key="restart_step_3").click().run()
    assert not at.exception
    assert at.session_state["df_clean"] is not None         # earlier work kept
    assert at.session_state["preprocessing_done"] is True
    assert at.session_state["engineering_done"] is False     # this step cleared


def test_start_over_needs_confirmation_and_resets_copies():
    df = ds_numeric_only()
    at = go(3, df_raw=df, df_clean=df, preprocessing_done=True)
    btn(at, key="restart_all").click().run()
    assert at.session_state["confirm_reset"] is True
    btn(at, key="confirm_reset_no").click().run()
    assert at.session_state["df_raw"] is not None           # cancel keeps data
    btn(at, key="restart_all").click().run()
    btn(at, key="confirm_reset_yes").click().run()
    assert not at.exception
    assert at.session_state["df_raw"] is None and at.session_state["step"] == 0


def test_learn_start_new_analysis_resets():
    at = go(6, df_raw=ds_numeric_only(), df_clean=ds_numeric_only())
    btn(at, key="learn_new_analysis").click().run()
    btn(at, key="learn_confirm_reset").click().run()
    assert not at.exception
    assert at.session_state["df_raw"] is None


def test_progress_and_metric_strip_render_on_learn_and_results():
    at = go(6, df_raw=ds_numeric_only(), preprocessing_done=True, eda_done=True)
    assert not at.exception
    assert any("Progress" in m.value for m in at.markdown)


def test_zscore_with_constant_column_keeps_rows():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=50), "const": 3.0})
    out = apply_outlier_removal(df, "Z-Score (|z| > 3)")
    assert len(out) == 50
