# ============================================================
# utils/data.py
# All data loading, cleaning, preprocessing, feature engineering
# ============================================================

from __future__ import annotations

import re

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from config.settings import MAX_CATEGORIES

_MAX_UPLOAD_MB = 50  # reject files larger than this


# ── Column helpers ──────────────────────────────────────────

def get_numeric_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=np.number).columns.tolist()


def get_cat_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude=np.number).columns.tolist()


# ── Load ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_csv(f) -> pd.DataFrame:
    """
    Parse an uploaded CSV file.
    Validates size and raises ValueError on bad content.
    """
    # Size check (Streamlit exposes .size in bytes)
    size_mb = getattr(f, "size", 0) / (1024 * 1024)
    if size_mb > _MAX_UPLOAD_MB:
        raise ValueError(f"File too large ({size_mb:.1f} MB). Limit is {_MAX_UPLOAD_MB} MB.")

    last_error = None
    df = None

    for params in [
        {"encoding": "utf-8"},
        {"encoding": "utf-8-sig"},
        {"encoding": "latin1"},
        {"sep": ";"},
        {"sep": "\t"},
        {"sep": "|"},
    ]:
        try:
            f.seek(0)
            candidate = pd.read_csv(f, **params)
        except Exception as exc:
            last_error = exc
            continue
        df = candidate  # keep the latest successful parse for the messages below
        if not candidate.empty and candidate.shape[1] >= 2:
            break

    if df is None:
        raise ValueError(f"Could not parse CSV: {last_error}")
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    if df.shape[1] < 2:
        raise ValueError("The CSV must have at least 2 columns.")

    return df


# ── Clean ───────────────────────────────────────────────────

def apply_imputation(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """
    Fill missing values.
    strategy: 'Mean' | 'Median' | 'KNN' | 'Drop Rows'

    A numeric column with no values at all cannot be filled from anything, so it is
    left as it is (the Clean step leaves such columns out before this is called).
    """
    df = df.copy()

    if strategy == "Drop Rows":
        return df.dropna().reset_index(drop=True)

    num_cols = get_numeric_cols(df)
    cat_cols = get_cat_cols(df)

    # KNN looks at all numeric columns together, so each gap is filled from similar rows.
    # Only columns with at least one value take part; KNNImputer cannot use an empty column.
    if strategy == "KNN" and num_cols:
        knn_cols = [c for c in num_cols if df[c].notna().any()]
        if knn_cols and df[knn_cols].isnull().any().any():
            df[knn_cols] = KNNImputer(n_neighbors=5).fit_transform(df[knn_cols])

    if strategy in ("Mean", "Median"):
        for col in num_cols:
            if df[col].isnull().any():
                fill = df[col].mean() if strategy == "Mean" else df[col].median()
                df[col] = df[col].fillna(fill)

    for col in cat_cols:
        df[col] = df[col].fillna("Missing")

    return df


def abs_zscores(data):
    """
    |z| for a Series or a DataFrame, using the population standard deviation (ddof=0),
    as scipy does. A constant column and a missing value both give 0, so they never
    count as outliers. Working this out directly avoids scipy's precision warning
    for nearly-constant columns.
    """
    mean = data.mean()
    std = np.asarray(data.std(ddof=0), dtype=float)
    scale = np.where(std > 0, std, np.nan)
    return ((data - mean) / scale).abs().fillna(0.0)


def apply_outlier_removal(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """
    method: 'None' | 'Z-Score (|z| > 3)' | 'IQR (1.5×IQR)' | 'Clip to 99th Percentile'

    IQR removal builds a single combined mask (not per-column sequential),
    preventing excessive row loss on wide datasets. A column whose middle half has no
    spread (the quartiles are equal, so the fence has zero width) is skipped, because
    otherwise every row with a different value would count as an outlier.
    """
    df = df.copy()
    num_cols = get_numeric_cols(df)
    if not num_cols:
        return df

    if method == "Z-Score (|z| > 3)":
        z = abs_zscores(df[num_cols])
        mask = (z <= 3).all(axis=1)
        df = df[mask].reset_index(drop=True)

    elif method == "IQR (1.5×IQR)":
        mask = pd.Series(True, index=df.index)
        for col in num_cols:
            q25 = df[col].quantile(0.25)
            q75 = df[col].quantile(0.75)
            iqr = q75 - q25
            if not iqr > 0:
                continue
            low = q25 - 1.5 * iqr
            high = q75 + 1.5 * iqr
            mask &= df[col].between(low, high) | df[col].isna()
        df = df[mask].reset_index(drop=True)

    elif method == "Clip to 99th Percentile":
        for col in num_cols:
            lo = df[col].quantile(0.01)
            hi = df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    return df


# ── Preprocess (scale + encode) ─────────────────────────────

def preprocess_X(df: pd.DataFrame, scaler_name: str, imputer_name: str) -> np.ndarray:
    """
    Returns a 2-D numpy array ready for clustering.
    Applies imputation → scaling on numeric cols, one-hot on categoricals.

    Columns with no values at all are left out. Text columns with more than
    MAX_CATEGORIES distinct values are refused, because one-hot encoding them would
    create a very wide matrix.
    """
    num = [c for c in get_numeric_cols(df) if df[c].notna().any()]
    cat = [c for c in get_cat_cols(df) if df[c].notna().any()]

    too_wide = [c for c in cat if df[c].nunique(dropna=True) > MAX_CATEGORIES]
    if too_wide:
        raise ValueError(
            f"These text columns have more than {MAX_CATEGORIES} different values and "
            f"cannot be one-hot encoded: {', '.join(map(str, too_wide))}. "
            "Remove them in the Clean step."
        )

    scaler_map: dict = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler":   MinMaxScaler(),
        "RobustScaler":   RobustScaler(),
    }
    imp_map: dict = {
        "Mean":   SimpleImputer(strategy="mean"),
        "Median": SimpleImputer(strategy="median"),
        "KNN":    KNNImputer(n_neighbors=5),
    }

    num_pipe = Pipeline([
        ("imp",    imp_map.get(imputer_name, SimpleImputer(strategy="mean"))),
        ("scaler", scaler_map.get(scaler_name, StandardScaler())),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("enc", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ])

    transformers = []
    if num:
        transformers.append(("num", num_pipe, num))
    if cat:
        transformers.append(("cat", cat_pipe, cat))

    if not transformers:
        return np.zeros((len(df), 1))

    ct = ColumnTransformer(transformers)
    return ct.fit_transform(df)


# ── Dimensionality reduction (for visualisation only) ───────

@st.cache_data(show_spinner=False)
def reduce_2d(X: np.ndarray, method: str = "PCA") -> np.ndarray:
    """
    Reduce to 2 components for scatter plot visualisation.
    Result is cached so t-SNE is not recomputed on every rerun.
    """
    if X.shape[1] == 1:
        X = np.hstack([X, np.zeros((X.shape[0], 1))])

    if method == "t-SNE":
        from sklearn.manifold import TSNE
        # Perplexity must be below the number of samples.
        perp = min(30, max(5, X.shape[0] // 3), X.shape[0] - 1)
        return TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(X)

    return PCA(n_components=2, random_state=42).fit_transform(X)


# ── Feature engineering helpers ─────────────────────────────

def get_low_variance_features(df: pd.DataFrame, threshold: float = 0.01) -> list[str]:
    """
    Features whose values are almost all the same.

    Each feature is rescaled to the range 0 to 1 before its variance is measured, so the
    threshold means the same thing whatever the units of the column. A constant column is
    always flagged.
    """
    flagged = []
    for col in get_numeric_cols(df):
        values = df[col].dropna()
        if values.empty:
            continue
        spread = values.max() - values.min()
        if spread == 0:
            flagged.append(col)
            continue
        scaled = (values - values.min()) / spread
        if scaled.var(ddof=0) < threshold:
            flagged.append(col)
    return flagged


def get_pca_explained(df: pd.DataFrame):
    """Returns (individual%, cumulative%) arrays for PCA variance chart."""
    num_cols = get_numeric_cols(df)
    if len(num_cols) < 2:
        return None, None
    arr = StandardScaler().fit_transform(df[num_cols].fillna(0))
    pca = PCA().fit(arr)
    individual = pca.explained_variance_ratio_ * 100
    cumulative  = np.cumsum(individual)
    return individual, cumulative


def get_high_corr_pairs(df: pd.DataFrame, threshold: float = 0.8) -> list[tuple]:
    """Returns list of (colA, colB, r) tuples where |r| > threshold."""
    num_cols = get_numeric_cols(df)
    if len(num_cols) < 2:
        return []
    corr = df[num_cols].corr()
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if abs(v) > threshold:
                pairs.append((cols[i], cols[j], round(v, 3)))
    return pairs


_ID_NAME = re.compile(r"(^|[^a-z])id([^a-z]|$)|(customer|user|item|order|product|row)id$")


def _looks_like_id(name) -> bool:
    return bool(_ID_NAME.search(str(name).lower()))


def get_auto_remove_cols(df: pd.DataFrame) -> list[str]:
    """Suggest columns that are constant, or that look like row IDs.

    A column is an ID candidate when every value is different and either it is text
    (names, codes) or its name says so (id, customer_id). Continuous measurements are
    also unique per row, so they are not flagged by uniqueness alone.
    """
    out = []
    for c in df.columns:
        n = df[c].nunique()
        if n <= 1:
            out.append(c)
        elif n == len(df) and (not pd.api.types.is_numeric_dtype(df[c]) or _looks_like_id(c)):
            out.append(c)
    return out
