"""Step 6 - Learn: beginner, intermediate and advanced notes, plus a glossary.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import streamlit as st

from components.ui import (
    progress_tracker,
    reset_session,
    section,
)
from pipeline.common import _safe_html

# ============================================================
# STEP 6 — LEARN
# ============================================================

def step_learn() -> None:
    section("Step 7 · Learning Module — Beginner to Pro")

    st.markdown("### Learning guide")
    st.caption("Short notes on clustering, from a first model to production.")

    t1, t2, t3, t4 = st.tabs(["Beginner", "Intermediate", "Advanced", "Glossary"])

    with t1:
        _beginner_content()
    with t2:
        _intermediate_content()
    with t3:
        _advanced_content()
    with t4:
        _glossary()

    progress_tracker()

    # ── Restart with confirmation ──
    section("Start a New Analysis")
    if st.session_state.get("confirm_reset"):
        st.warning("This will clear all data and results. Are you sure?")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, start fresh", type="primary", key="learn_confirm_reset"):
                reset_session()
                st.rerun()
        with c2:
            if st.button("Cancel", key="learn_cancel_reset"):
                st.session_state.confirm_reset = False
                st.rerun()
    else:
        if st.button("Start New Analysis", type="primary", key="learn_new_analysis"):
            st.session_state.confirm_reset = True
            st.rerun()


# ── Learn content helpers ────────────────────────────────────

def _beginner_content() -> None:
    topics = [
        (
            "What is Machine Learning?",
            "Machine learning is a branch of artificial intelligence where computers learn patterns "
            "from data rather than following explicit, hand-coded rules. Instead of a programmer writing "
            "instructions like 'if age &gt; 60 and income &gt; 50,000 then label as high-value', a machine "
            "learning algorithm looks at thousands of examples and discovers those rules on its own. "
            "This is powerful because the patterns in real data are often too complex or numerous for a "
            "human to specify manually. The result is a <strong>model</strong> — a mathematical function "
            "that takes inputs and produces predictions or groupings.",
            "A music streaming platform uses ML to recommend songs. It doesn't have a rule for every "
            "artist and listener. Instead, it finds patterns: 'listeners who liked X also liked Y.' "
            "The algorithm discovers this automatically from millions of play histories.",
        ),
        (
            "What is Clustering?",
            "Clustering is a type of <strong>unsupervised machine learning</strong> — 'unsupervised' "
            "means there are no labels or correct answers in the training data. The algorithm looks at "
            "the raw features and discovers natural groups by itself, based purely on which points are "
            "similar to each other. This is different from classification (where you already have labels "
            "like 'spam/not spam') or regression (where you predict a number). "
            "Clustering asks: 'Are there hidden groups here I didn't know about?'",
            "A retailer uploads 50,000 customer transaction records — no labels. "
            "Clustering automatically discovers 'high-value frequent buyers', 'occasional discount seekers', "
            "and 'one-time purchasers'. The business can then target each group differently.",
        ),
        (
            "How Does KMeans Work?",
            "KMeans is the most popular clustering algorithm. It works in four repeating steps: "
            "<strong>1. Initialise</strong>: randomly place K cluster centres (centroids) in the data space. "
            "<strong>2. Assign</strong>: assign each data point to the nearest centroid. "
            "<strong>3. Update</strong>: move each centroid to the mean (average position) of all "
            "points assigned to it. "
            "<strong>4. Repeat</strong>: repeat steps 2–3 until the centroids stop moving significantly. "
            "The algorithm converges when no point changes its cluster assignment between iterations.",
            "Think of K magnets placed randomly among iron filings. Each filing is attracted to the "
            "nearest magnet. Then each magnet moves to the centre of its filings. This repeats until "
            "the magnets settle — those stable positions are your cluster centres.",
        ),
        (
            "What is a Silhouette Score?",
            "The Silhouette Score measures how well each data point fits within its assigned cluster "
            "compared to neighbouring clusters. For each point, it calculates: "
            "<strong>a</strong> = average distance to other points in the same cluster, and "
            "<strong>b</strong> = average distance to points in the nearest other cluster. "
            "The score = (b − a) / max(a, b). "
            "<strong>+1</strong> means the point is clearly in the right cluster. "
            "<strong>0</strong> means the point is on the boundary between two clusters. "
            "<strong>−1</strong> means the point may be in the wrong cluster.",
            "Score of 0.7+ = excellent, well-separated clusters. "
            "Score of 0.5–0.7 = reasonable structure. "
            "Score below 0.3 = overlapping or poorly-defined clusters.",
        ),
        (
            "What is Scaling and Why Does It Matter?",
            "Scaling transforms your features so they operate on the same numeric range. "
            "Without scaling, features with larger values dominate distance calculations. "
            "For example: Age (0–100) and Annual Salary (0–100,000). "
            "A difference of 1 year in age = distance of 1. "
            "A difference of 1,000 in salary = distance of 1,000. "
            "The algorithm 'sees' salary differences as 1,000× more important than age differences — "
            "not because they are, but simply because of the numeric scale. "
            "<strong>StandardScaler</strong> fixes this by converting each feature to have mean=0 and std=1.",
            "After StandardScaler: a 1-unit difference in any feature means exactly '1 standard deviation "
            "away from average' — now all features compete on equal footing.",
        ),
    ]
    for title, body, example in topics:
        with st.expander(f"{title}"):
            st.markdown(
                f'<div style="font-size:0.88rem;color:#5b6170;line-height:1.85;margin-bottom:1rem">{body}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div style="background:rgba(34,211,238,0.05);border-left:3px solid #0369a1;'
                f'border-radius:4px;padding:0.9rem 1rem;font-size:0.85rem;color:#5b6170;line-height:1.75;">'
                f'<strong>Real-world example:</strong> {example}</div>',
                unsafe_allow_html=True,
            )


def _intermediate_content() -> None:
    topics = [
        (
            "The Full ML Pipeline",
            "A real ML project is never just 'train a model'. There are eight typical stages, and skipping "
            "any of them leads to results that look correct in isolation but fail in practice. "
            "Each stage feeds the next — bad data at stage 1 produces bad clusters at stage 7, "
            "no matter how sophisticated the algorithm.",
            ["1. <strong>Load Data</strong> — get the raw dataset into a structured format",
             "2. <strong>EDA</strong> — understand distributions, correlations, outliers",
             "3. <strong>Clean</strong> — handle missing values, remove noise, scale features",
             "4. <strong>Feature Engineering</strong> — create, select, and transform inputs",
             "5. <strong>Preprocessing</strong> — encode categoricals, apply final scaling",
             "6. <strong>Model Selection</strong> — choose algorithm and tune hyperparameters",
             "7. <strong>Evaluation</strong> — measure quality with multiple metrics",
             "8. <strong>Interpret & Deploy</strong> — explain clusters, save model, monitor drift"],
        ),
        (
            "When to Use Each Algorithm",
            "Choosing the right algorithm matters as much as tuning its parameters. "
            "The key factors are: do you know K? Is your data large? Do you expect noise/outliers? "
            "Are clusters roughly round or do they have complex shapes?",
            [
                "<strong>KMeans</strong>: best default. Fast, scalable, well-understood. Use when K is known, data is clean, and clusters are roughly spherical.",
                "<strong>DBSCAN</strong>: best for noisy data with outliers. Discovers K automatically. Handles arbitrary cluster shapes. Struggles with varying densities.",
                "<strong>Agglomerative</strong>: best when you want a hierarchy of merges. Good for small-to-medium datasets where you want to compare several K values.",
            ],
        ),
        (
            "What is Feature Engineering?",
            "Feature engineering is the practice of creating new, more informative inputs by "
            "combining or transforming existing columns. The intuition is that raw features often "
            "capture individual measurements, but the relationships between them carry more signal. "
            "A customer's 'total spend' and 'number of visits' are useful, but "
            "'spend per visit' may more clearly separate high-value from budget-conscious customers. "
            "Feature engineering is part art, part domain knowledge — the best features come from "
            "understanding your data's business context.",
            [
                "<strong>Ratio features</strong> (A ÷ B): 'Revenue per Employee', 'Spend per Visit', 'Conversions per Click'",
                "<strong>Interaction features</strong> (A × B): 'Age × Income' can capture a different 'life stage' dimension",
                "<strong>Log transforms</strong>: useful for skewed distributions like income or population — compresses large values",
                "<strong>Binning</strong>: turning continuous age into 'under 25 / 25–45 / over 45' can make clusters more interpretable",
                "<strong>Feature selection</strong>: removing low-variance or highly-correlated features often improves clustering quality",
            ],
        ),
        (
            "What is Imputation?",
            "Imputation is the process of filling in missing values so that algorithms (which cannot "
            "handle NaN values) can run on your data. The choice of imputation strategy affects your "
            "clustering results more than most people realise — different strategies can shift cluster "
            "boundaries. The best strategy depends on why values are missing: "
            "Are they missing randomly? Are they systematically missing for one group?",
            [
                "<strong>Mean imputation</strong>: replaces missing values with the column average. Fast, but sensitive to outliers and assumes data is normally distributed.",
                "<strong>Median imputation</strong>: replaces with the middle value. Better than mean for skewed distributions or when outliers exist.",
                "<strong>KNN imputation</strong>: finds the K most similar rows (by other features) and borrows their values. Most accurate, but slowest.",
                "<strong>Drop Rows</strong>: removes any row with at least one missing value. Only use when missingness is rare and your dataset is large.",
                "<strong>Rule of thumb</strong>: if < 5% of values are missing, mean/median is fine. If > 20% are missing in a column, consider dropping the entire column instead.",
            ],
        ),
        (
            "Choosing K — The Elbow and Silhouette Methods",
            "Choosing the number of clusters K is the most common challenge in KMeans clustering. "
            "There's no single correct answer — K is a tuning decision, not a discovery. "
            "Always triangulate between at least two methods, and validate the final K "
            "against business logic: 'Does splitting customers into 5 groups give us actionable "
            "segments, or are some indistinguishable?'",
            [
                "<strong>Elbow method</strong>: plot inertia (WCSS) vs K. The 'elbow' — where the curve flattens — suggests diminishing returns. Pick the K at the bend.",
                "<strong>Silhouette sweep</strong>: plot Silhouette Score vs K. Pick the K with the highest score.",
                "<strong>Domain knowledge</strong>: business logic often dictates K. A marketing team may only be able to run 3 campaigns — so K=3 regardless of the elbow.",
                "<strong>Stability test</strong>: run KMeans 5× with different random seeds. If K=4 always gives similar clusters, that K is stable.",
                "<strong>Gap statistic</strong>: a more rigorous method that compares inertia to that of random data. Computationally expensive but statistically principled.",
            ],
        ),
        (
            "The Curse of Dimensionality",
            "As the number of features increases, distance metrics become unreliable. "
            "In high-dimensional spaces, the difference between the nearest and farthest neighbour "
            "approaches zero — meaning all points seem equally far apart. This makes "
            "distance-based clustering (KMeans, DBSCAN) less effective. "
            "The curse is real: with 50 features, KMeans may produce meaningless clusters "
            "even on perfectly structured data.",
            [
                "<strong>Fix 1: PCA</strong> — reduce to the top N components that explain 80–90% of variance. Often 2–10 components replace 50+ original features.",
                "<strong>Fix 2: Feature selection</strong> — remove low-variance features and one from each highly-correlated pair.",
                "<strong>Fix 3: Cosine similarity</strong> — for text/document data, use cosine distance instead of Euclidean. It's less affected by dimensionality.",
                "<strong>Rule of thumb</strong>: for N features, aim for datasets with at least 10×N rows. Fewer rows than this and clusters will be statistically unreliable.",
            ],
        ),
    ]
    for title, intro, bullets in topics:
        with st.expander(f"{title}"):
            st.markdown(
                f'<div style="font-size:0.88rem;color:#5b6170;line-height:1.85;margin-bottom:0.9rem">{intro}</div>',
                unsafe_allow_html=True,
            )
            for b in bullets:
                st.markdown(
                    f'<div style="font-size:0.85rem;color:#5b6170;line-height:1.9;padding:0.2rem 0 0.2rem 0.5rem;'
                    f'border-left:2px solid #e5e7eb;margin:0.3rem 0">• {b}</div>',
                    unsafe_allow_html=True,
                )


def _advanced_content() -> None:
    topics = [
        (
            "Evaluation Beyond Silhouette",
            "Relying on a single metric is dangerous — every metric has blind spots. "
            "Use a battery of internal metrics (no ground truth needed) and, where possible, "
            "external metrics (if you have partial labels). "
            "The most important validation is ultimately human: do the clusters make sense to "
            "domain experts? Can you name them? Would different business decisions follow from "
            "different clusters? If yes, you have good clusters.",
            [
                "<strong>Silhouette Score</strong>: good overall measure. Penalises overlapping clusters. Can be fooled by convex shapes.",
                "<strong>Davies-Bouldin Index</strong>: lower = better. Penalises clusters that are large relative to their inter-cluster distance. Faster to compute than Silhouette.",
                "<strong>Calinski-Harabasz (Variance Ratio)</strong>: higher = better. Works well for compact, well-separated clusters. Biased toward larger K.",
                "<strong>Dunn Index</strong>: ratio of min inter-cluster distance to max intra-cluster diameter. Higher = better. Sensitive to noise.",
                "<strong>ARI / NMI (external)</strong>: Adjusted Rand Index and Normalised Mutual Information require ground truth labels. Use for benchmarking on labelled datasets.",
            ],
        ),
        (
            "Preprocessing Choices and Their Effects",
            "The preprocessing pipeline — scaler, imputer, encoder — affects your clustering results "
            "as much as the algorithm choice. There is no universal best approach; the optimal "
            "preprocessing depends on your data's distribution, the presence of outliers, and the "
            "algorithm you're using.",
            [
                "<strong>StandardScaler</strong>: assumes Gaussian-ish distribution. Best default for KMeans and Agglomerative.",
                "<strong>RobustScaler</strong>: uses IQR instead of std. Best when outliers are present and you can't or won't remove them.",
                "<strong>MinMaxScaler</strong>: compresses to [0,1]. Good for neural network inputs; with DBSCAN, choose ε only after scaling, because ε is measured in the scaled units.",
                "<strong>PCA before clustering</strong>: can help by removing noise dimensions, but can hurt by collapsing meaningful variation. Test both with and without.",
                "<strong>Mixed data (numeric + categorical)</strong>: one-hot encoding inflates dimensionality. Consider Gower distance or FAMD (Factor Analysis of Mixed Data) for heavy categorical data.",
                "<strong>Order matters</strong>: always impute → scale → encode. Encoding before scaling causes the scaler to treat binary indicators the same as continuous measurements.",
            ],
        ),
        (
            "DBSCAN Parameter Tuning",
            "DBSCAN has two parameters — ε (epsilon) and min_samples — that are notoriously "
            "difficult to tune. The wrong values produce either everything as noise (ε too small) "
            "or one giant cluster (ε too large). There are principled methods for choosing both.",
            [
                "<strong>ε from k-distance graph</strong>: for each point, compute the distance to its k-th nearest neighbour (where k = min_samples). Sort these distances in ascending order and plot them. The 'knee' of this curve is a good ε.",
                "<strong>min_samples rule of thumb</strong>: set to 2 × number of features (after encoding). For low-dimensional data (2–4 features), min_samples = 4 is a safe start.",
                "<strong>HDBSCAN</strong>: a hierarchical extension that removes the need for ε entirely. It finds clusters at varying density levels. Available as a separate Python package (hdbscan). Often outperforms DBSCAN on real-world data.",
                "<strong>When DBSCAN produces one giant cluster</strong>: ε is too large. Reduce it by 30–50%.",
                "<strong>When DBSCAN produces mostly noise</strong>: ε is too small or min_samples is too high. Increase ε or reduce min_samples.",
            ],
        ),
        (
            "Production Deployment",
            "Deploying a clustering model to production introduces challenges that don't exist "
            "in a notebook: new data arrives in real-time, cluster assignments must be stable "
            "across time, and models need versioning and monitoring.",
            [
                "<strong>Sklearn Pipeline</strong>: wrap your preprocessor and model in a single sklearn Pipeline object. This ensures the exact same transformations are applied to new data as were applied to training data. Save with joblib.",
                "<strong>Cluster drift</strong>: re-run clustering monthly on fresh data. Track whether the Silhouette Score degrades — this indicates that customer behaviour or data distribution has shifted.",
                "<strong>Label assignment</strong>: for KMeans, new data points can be assigned to clusters by finding the nearest centroid (model.predict()). DBSCAN doesn't natively support this — build a KNN classifier trained on cluster labels instead.",
                "<strong>MLflow / Weights & Biases</strong>: log your preprocessing config, algorithm, K value, and all metrics for every experiment. This makes it easy to roll back to a previous version if a new model underperforms.",
                "<strong>Monitoring</strong>: track the distribution of records per cluster over time. A cluster that grows from 10% to 50% of records may indicate that cluster is no longer meaningful.",
            ],
        ),
        (
            "Interpreting and Communicating Clusters",
            "The hardest part of unsupervised learning is explaining results to stakeholders who "
            "don't know what a Silhouette Score is. Good cluster interpretation requires translating "
            "statistical structure into actionable business narrative.",
            [
                "<strong>Name your clusters</strong>: use the mean values per cluster to assign human labels. 'Cluster 2' is useless; 'High-Income Occasional Buyers' is actionable.",
                "<strong>Feature importance</strong>: identify which features differ most between clusters using ANOVA F-statistic or simple mean comparisons. Those are the features that 'define' each cluster.",
                "<strong>Radar/spider plots</strong>: visualise cluster profiles as overlapping polygons — excellent for stakeholder presentations because they show all features simultaneously.",
                "<strong>T-tests / statistical validation</strong>: confirm that the mean differences between clusters on key features are statistically significant, not just noise.",
                "<strong>Business validation</strong>: the ultimate test. Show cluster profiles to domain experts. If they say 'these segments make complete sense given what we know about our customers', you have good clusters.",
            ],
        ),
    ]
    for title, intro, bullets in topics:
        with st.expander(f"{title}"):
            st.markdown(
                f'<div style="font-size:0.88rem;color:#5b6170;line-height:1.85;margin-bottom:0.9rem">{intro}</div>',
                unsafe_allow_html=True,
            )
            for b in bullets:
                st.markdown(
                    f'<div style="font-size:0.85rem;color:#5b6170;line-height:1.9;padding:0.2rem 0 0.2rem 0.5rem;'
                    f'border-left:2px solid #e5e7eb;margin:0.3rem 0">• {b}</div>',
                    unsafe_allow_html=True,
                )


def _glossary() -> None:
    terms = {
        # Core concepts
        "Clustering":           "Unsupervised grouping of data points by similarity. No labels required — the algorithm discovers groups automatically.",
        "Unsupervised Learning": "ML where the algorithm finds patterns without any pre-labelled examples. Clustering is the primary unsupervised task.",
        "Feature":              "A single measurable property of your data (a column). Also called a variable, attribute, or dimension.",
        "Centroid":             "The centre point of a cluster — calculated as the mean of all data points assigned to that cluster. Used by KMeans.",
        # Algorithms
        "KMeans":               "A clustering algorithm that partitions data into K groups by iteratively assigning points to the nearest centroid and updating centroid positions.",
        "DBSCAN":               "Density-Based Spatial Clustering. Groups points in high-density regions and labels low-density points as noise (-1). Does not require specifying K.",
        "Agglomerative":        "Hierarchical bottom-up clustering. Starts with each point as its own cluster and merges the closest pairs step by step.",
        # Metrics
        "Silhouette Score":     "Measures cluster separation quality. Range: −1 to +1. Above 0.5 is good; above 0.7 is excellent. Measures how similar each point is to its own cluster vs the nearest other cluster.",
        "Davies-Bouldin":       "Lower = better. Average ratio of within-cluster scatter to inter-cluster distance. Penalises clusters that are large relative to their separation.",
        "Calinski-Harabasz":    "Higher = better. Ratio of between-cluster to within-cluster dispersion. Fast to compute. Can be biased towards larger K.",
        "Inertia (WCSS)":       "Within-Cluster Sum of Squares. Total squared distance of each point from its centroid. Lower = tighter clusters. Used in the Elbow method.",
        "Noise Points":         "Points labelled -1 by DBSCAN. They don't belong to any cluster because they are too far from any dense region. Often genuine outliers.",
        # Preprocessing
        "StandardScaler":       "Transforms each feature to mean=0 and standard deviation=1. The recommended default scaler for most clustering algorithms.",
        "MinMaxScaler":         "Scales each feature to the range [0, 1]. Use when you need bounded values. Sensitive to outliers.",
        "RobustScaler":         "Uses median and IQR instead of mean and std. Best choice when your data has outliers you cannot or do not want to remove.",
        "Imputation":           "Filling in missing values in a dataset. Strategies include mean, median, KNN, or dropping rows with any missing value.",
        "One-Hot Encoding":     "Converting a categorical feature (e.g. Gender: Male/Female) into multiple binary (0/1) columns (Gender_Male, Gender_Female).",
        # Dimensionality reduction
        "PCA":                  "Principal Component Analysis. Compresses many features into fewer 'super-features' (components) that retain maximum variance. Used here for 2D visualisation.",
        "t-SNE":                "t-Distributed Stochastic Neighbour Embedding. Non-linear dimensionality reduction for visualisation. Preserves local structure better than PCA but is not suitable for distance calculations.",
        # Methods
        "Elbow Method":         "A technique for choosing K in KMeans. Plot inertia vs K — the 'elbow' (where improvement slows) suggests the optimal K.",
        "Silhouette Sweep":     "Plot Silhouette Score vs K. Choose the K with the highest score. Use alongside the Elbow method.",
        "Feature Engineering":  "Creating new features by combining or transforming existing columns (e.g. A ÷ B for a ratio, A × B for an interaction).",
        "Low Variance":         "A feature where almost all values are the same. Such features carry little information and may add noise. Variance Threshold is a common filter.",
        "Z-Score":              "Measures how many standard deviations a point is from the mean. |z| > 3 typically indicates an outlier. Formula: z = (x − mean) / std.",
        "IQR":                  "Interquartile Range — the range between the 25th and 75th percentile. A robust measure of spread not affected by extreme values. Used in IQR outlier detection.",
        # Advanced
        "AutoML":               "Automated Machine Learning. Tries many algorithm/hyperparameter combinations automatically and returns the best result. Used here to compare 18 to 28 configurations, depending on the maximum K you choose (fewer for data with more than 10,000 rows).",
        "Hyperparameter":       "A setting chosen before training (e.g. K in KMeans, ε in DBSCAN). Unlike model parameters, hyperparameters are not learned from data — you must tune them.",
        "Linkage":              "In Agglomerative clustering, linkage defines how distance between clusters is measured. Ward (minimise variance), complete (max distance), average, or single (min distance).",
        "Cluster Drift":        "When the distribution of incoming data shifts over time, causing previously good cluster assignments to become stale. Monitor by recomputing metrics on fresh data periodically.",
    }

    # ── Search / filter ──
    search = st.text_input("Search glossary", placeholder="Type a term…", key="glossary_search")
    filtered = {
        k: v for k, v in terms.items()
        if not search or search.lower() in k.lower() or search.lower() in v.lower()
    }

    if not filtered:
        st.info(f"No terms matching '{search}'. Try a shorter search.")
        return

    st.caption(f"Showing {len(filtered)} of {len(terms)} terms")

    c1, c2 = st.columns(2)
    for i, (term, defn) in enumerate(filtered.items()):
        col = c1 if i % 2 == 0 else c2
        with col:
            st.markdown(
                f'<div style="background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;'
                f'padding:0.9rem 1rem;margin-bottom:0.7rem;">'
                f'<div style="font-family:sans-serif;font-size:0.75rem;color:#0369a1;'
                f'margin-bottom:0.3rem;font-weight:500">'
                f'{_safe_html(term)}</div>'
                f'<div style="font-size:0.85rem;color:#5b6170;line-height:1.6">'
                f'{_safe_html(defn)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
