import io

import numpy as np
import pandas as pd
import pytest

from utils.data import (
    load_csv, apply_imputation, apply_outlier_removal, preprocess_X,
    get_high_corr_pairs, get_auto_remove_cols, get_low_variance_features,
    get_pca_explained, reduce_2d,
)
from utils.metrics import compute_all_metrics, safe_silhouette


def _csv(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


# ── Loading ─────────────────────────────────────────────────

def test_load_csv_reads_valid_file():
    df = load_csv(_csv("a,b\n1,2\n3,4\n"))
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_load_csv_single_column_gives_clear_message():
    with pytest.raises(ValueError, match="at least 2 columns"):
        load_csv(_csv("a\n1\n2\n"))


def test_load_csv_empty_file_is_rejected():
    with pytest.raises(ValueError):
        load_csv(_csv("a,b\n"))


# ── Imputation ──────────────────────────────────────────────

def test_mean_imputation_fills_numeric_and_categorical():
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0], "c": ["a", None, "b"]})
    out = apply_imputation(df, "Mean")
    assert out["x"].isna().sum() == 0
    assert out.loc[1, "x"] == 2.0
    assert out.loc[1, "c"] == "Missing"


def test_median_imputation():
    df = pd.DataFrame({"x": [1.0, np.nan, 100.0]})
    out = apply_imputation(df, "Median")
    assert out.loc[1, "x"] == 50.5


def test_drop_rows_removes_incomplete_rows():
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    assert len(apply_imputation(df, "Drop Rows")) == 2


def test_knn_imputation_uses_other_columns():
    # Row 3 has y=10, so its nearest neighbours are the x=10 rows.
    # A per-column fill would only give the column mean (5.5).
    df = pd.DataFrame({
        "x": [1, 1, 1, np.nan, 10, 10, 10],
        "y": [0, 0, 0, 10, 10, 10, 10],
    }, dtype=float)
    out = apply_imputation(df, "KNN")
    assert out["x"].isna().sum() == 0
    assert out.loc[3, "x"] > 6.0


# ── Outliers ────────────────────────────────────────────────

def _normal_with_outlier():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": list(rng.normal(0, 1, 50)) + [100.0]})


def test_zscore_removes_extreme_row():
    out = apply_outlier_removal(_normal_with_outlier(), "Z-Score (|z| > 3)")
    assert 100.0 not in out["x"].values
    assert len(out) == 50


def test_iqr_removes_extreme_row():
    out = apply_outlier_removal(_normal_with_outlier(), "IQR (1.5×IQR)")
    assert 100.0 not in out["x"].values


def test_clip_keeps_all_rows_and_caps_values():
    df = _normal_with_outlier()
    out = apply_outlier_removal(df, "Clip to 99th Percentile")
    assert len(out) == len(df)
    assert out["x"].max() < 100.0


def test_no_outlier_method_keeps_data():
    df = _normal_with_outlier()
    assert len(apply_outlier_removal(df, "None")) == len(df)


# ── Preprocessing ───────────────────────────────────────────

def test_preprocess_scales_imputes_and_encodes():
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0, np.nan], "c": ["a", "b", "a", "b"]})
    X = preprocess_X(df, "StandardScaler", "Mean")
    assert X.shape == (4, 3)  # one numeric column + two one-hot columns
    assert not np.isnan(X).any()


def test_preprocess_with_no_columns_returns_placeholder():
    X = preprocess_X(pd.DataFrame(index=range(3)), "StandardScaler", "Mean")
    assert X.shape == (3, 1)


def test_reduce_2d_returns_two_columns():
    X = np.random.default_rng(0).normal(size=(40, 5))
    assert reduce_2d(X, "PCA").shape == (40, 2)


# ── Feature helpers ─────────────────────────────────────────

def test_high_correlation_pairs_are_found():
    a = np.arange(20, dtype=float)
    df = pd.DataFrame({"a": a, "b": 2 * a, "c": np.random.default_rng(1).normal(size=20)})
    pairs = [(p[0], p[1]) for p in get_high_corr_pairs(df)]
    assert ("a", "b") in pairs


def test_auto_remove_flags_ids_and_constants():
    df = pd.DataFrame({
        "id": range(10),
        "const": [5] * 10,
        "x": np.arange(10) * 1.5,
    })
    flagged = get_auto_remove_cols(df)
    assert "id" in flagged and "const" in flagged and "x" not in flagged


def test_low_variance_features_detected():
    df = pd.DataFrame({"flat": [1.0] * 20, "wide": np.arange(20, dtype=float)})
    assert get_low_variance_features(df) == ["flat"]


def test_pca_explained_variance_sums_to_100():
    df = pd.DataFrame(np.random.default_rng(2).normal(size=(30, 4)), columns=list("abcd"))
    indiv, cum = get_pca_explained(df)
    assert len(indiv) == 4
    assert cum[-1] == pytest.approx(100.0)


# ── Metrics ─────────────────────────────────────────────────

def test_metrics_ignore_noise_points():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11], [50, 50]], dtype=float)
    m = compute_all_metrics(X, [0, 0, 1, 1, -1])
    assert m["Clusters"] == 2
    assert m["Noise pts"] == 1
    assert "Silhouette ↑" in m


def test_silhouette_is_none_for_single_cluster():
    X = np.random.default_rng(3).normal(size=(10, 2))
    assert safe_silhouette(X, [0] * 10) is None
