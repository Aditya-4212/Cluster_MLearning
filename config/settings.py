# ============================================================
# config/settings.py
# Colours, chart theme, step names, algorithm notes, session defaults, limits.
# ============================================================

# Muted palette that reads well on a white background.
BLUE   = "#2563eb"
GREEN  = "#059669"
AMBER  = "#d97706"
RED    = "#dc2626"
TEAL   = "#0891b2"
VIOLET = "#7c3aed"
PINK   = "#db2777"
SLATE  = "#4b5563"

COLORS = [BLUE, GREEN, AMBER, RED, TEAL, VIOLET, PINK, SLATE]

# ── Plotly chart defaults ──
PLOTLY_THEME = dict(
    template="simple_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="sans-serif", color="#374151", size=12),
    colorway=COLORS,
)

# ── Step names, in order (the sidebar and the step router use the same order) ──
PIPELINE_STEPS = [
    "Load Data",
    "EDA",
    "Clean",
    "Features",
    "Cluster",
    "Results",
    "Learn",
]

# ── Algorithm notes shown on the Clustering step ──
ALGO_INFO = {
    "KMeans": {
        "level": "Beginner",
        "desc":  "Splits the data into K round groups by minimising the spread inside each group. Fast.",
        "best":  "Clean data, groups of similar size, and a rough idea of how many groups to expect.",
        "worst": "Outliers, long or uneven shapes, and groups with very different densities.",
    },
    "DBSCAN": {
        "level": "Intermediate",
        "desc":  "Groups points that sit in dense areas and marks isolated points as noise.",
        "best":  "Irregular shapes, data with outliers, and an unknown number of groups.",
        "worst": "Groups with very different densities, and high-dimensional data.",
    },
    "Agglomerative": {
        "level": "Intermediate",
        "desc":  "Starts with every point alone and merges the closest groups step by step.",
        "best":  "Small to medium datasets where you want to compare several values of K.",
        "worst": "Large datasets, because it is slow.",
    },
}

# ── Scalers offered in the Clean and Cluster steps ──
SCALER_OPTIONS = ["StandardScaler", "MinMaxScaler", "RobustScaler"]

# ── Limits that keep the app responsive and within memory ──
MAX_CATEGORIES         = 50      # text columns with more distinct values are refused (one-hot encoding)
AGGLOMERATIVE_MAX_ROWS = 10000   # Agglomerative needs memory that grows with rows squared
METRIC_SAMPLE_ROWS     = 10000   # silhouette is estimated on a sample above this many rows
SWEEP_MAX_ROWS         = 5000    # elbow and silhouette sweeps use a sample above this many rows
TSNE_MAX_ROWS          = 5000    # t-SNE is replaced by PCA above this many rows

# ── Session state defaults ──
SESSION_DEFAULTS = {
    "step":                0,
    "df_raw":              None,
    "df_clean":            None,
    "df_features":         None,   # working copy used by the Features step (cleaned data plus new features)
    "df_engineered":       None,   # the locked feature set used for clustering
    "X_processed":         None,
    "labels":              None,
    "model":               None,
    "model_name":          "",
    "model_scaler":        "",     # the scaler actually used for the last model
    "metrics":             {},
    "preprocessing_done":  False,
    "eda_done":            False,
    "engineering_done":    False,
    "clustering_done":     False,
    "outlier_method":      "None",
    "scaler":              "StandardScaler",
    "imputer":             "Mean",
    "automl_results":      [],
    "reduction":           "PCA",
    "feat_sig":            None,   # columns shown on the Features step, used to reset its selection
    "feature_flash":       None,   # one-time message after a feature is created
    # Recovery / confirmation flags
    "confirm_reset":       False,
    "created_features":    [],
    "uploader_nonce":      0,      # changing this gives the file uploader a new key, which empties it
}

# ── Step-specific session keys (for partial reset) ──
# Restarting from step N clears this step's keys AND all later steps' keys.
STEP_RESET_KEYS: dict = {
    0: ["df_raw", "df_clean", "df_features", "df_engineered",
        "X_processed", "labels", "model", "model_name", "model_scaler", "metrics",
        "preprocessing_done", "eda_done", "engineering_done",
        "clustering_done", "automl_results", "created_features",
        "feature_flash", "feat_sig"],
    1: ["eda_done"],
    2: ["df_clean", "df_features", "df_engineered",
        "X_processed", "labels", "model", "model_name", "model_scaler", "metrics",
        "preprocessing_done", "engineering_done",
        "clustering_done", "automl_results", "created_features",
        "feature_flash", "feat_sig"],
    3: ["df_features", "df_engineered",
        "X_processed", "labels", "model", "model_name", "model_scaler", "metrics",
        "engineering_done", "clustering_done", "automl_results",
        "created_features", "feature_flash", "feat_sig"],
    4: ["X_processed", "labels", "model", "model_name", "model_scaler",
        "metrics", "clustering_done", "automl_results"],
    5: [],
    6: [],
}

# ── Widget keys whose choices depend on the columns of the data ──
# Cleared when a different dataset is loaded, because their options no longer exist.
DATA_WIDGET_KEYS = [
    "clean_keep", "eda_feat", "sc_x", "sc_y", "sc_c", "out_feat", "cat_sel",
    "ra", "rb", "ia", "ib", "feat_selected", "hover",
]

# ── Every widget key the app uses; cleared by "Start over" ──
ALL_WIDGET_KEYS = DATA_WIDGET_KEYS + [
    "clean_imputer", "clean_outlier", "clean_scaler",
    "c_scaler", "c_red", "algo_select", "km_k", "km_init", "km_iter",
    "db_eps", "db_min", "agg_k", "agg_link",
    "a_scaler", "a_red", "automl_k", "elbow_max_k", "glossary_search",
]
