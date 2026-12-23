"""Builds the Markdown analysis report shown and downloaded in the Results step.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


def generate_report(df_r: pd.DataFrame, metrics: dict, model_name: str) -> str:
    """Build a Markdown string summarising the complete analysis."""
    num_cols = [c for c in df_r.select_dtypes(include=np.number).columns if c != "Cluster"]

    lines = [
        "# ML Clustering Analysis Report",
        "",
        f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "**Tool:** ML Clustering Studio",
        "",
        "---",
        "",
        "## 1. Dataset Overview",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Rows | {len(df_r)} |",
        f"| Numeric features used | {len(num_cols)} |",
        f"| Feature names | {', '.join(num_cols[:10])}{'…' if len(num_cols) > 10 else ''} |",
        "",
        "## 2. Preprocessing Choices",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Imputer | {st.session_state.get('imputer', 'Mean')} |",
        f"| Scaler used for clustering | {st.session_state.get('model_scaler') or st.session_state.get('scaler', 'StandardScaler')} |",
        f"| Outlier handling | {st.session_state.get('outlier_method', 'None')} |",
        f"| Visualisation | {st.session_state.get('reduction', 'PCA')} |",
        "",
        "## 3. Model",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Algorithm | {model_name} |",
        f"| Clusters found | {metrics.get('Clusters', '?')} |",
    ]

    noise = metrics.get("Noise pts", 0)
    if noise > 0:
        lines.append(f"| Noise points (DBSCAN) | {noise} |")

    lines += [
        "",
        "## 4. Evaluation Metrics",
        "",
        "| Metric | Value | Interpretation |",
        "|---|---|---|",
    ]

    interp = {
        "Silhouette ↑":      "Higher is better. >0.5 = strong clusters, >0.7 = excellent.",
        "Davies-Bouldin ↓":  "Lower is better. Measures average cluster similarity.",
        "Calinski-Harabasz ↑": "Higher is better. Ratio of between-to-within cluster dispersion.",
    }
    for k, v in metrics.items():
        if k not in ("Clusters", "Noise pts"):
            lines.append(f"| {k} | {v} | {interp.get(k, '—')} |")

    lines += [
        "",
        "## 5. Cluster Sizes",
        "",
    ]
    sizes = df_r["Cluster"].value_counts().sort_index()
    lines.append("| Cluster | Count | % of Total |")
    lines.append("|---|---|---|")
    for cluster_id, count in sizes.items():
        pct = round(count / len(df_r) * 100, 1)
        lines.append(f"| Cluster {cluster_id} | {count} | {pct}% |")

    if num_cols:
        lines += [
            "",
            "## 6. Cluster Profiles (Mean Feature Values)",
            "",
        ]
        profile = df_r.groupby("Cluster")[num_cols].mean().round(3)
        lines.append(profile.to_markdown())

        lines += [
            "",
            "## 7. Cluster Descriptions",
            "",
        ]
        overall_means = df_r[num_cols].mean()
        for cluster_id in sorted(df_r["Cluster"].unique()):
            if cluster_id == -1:
                lines.append("**Cluster -1 (Noise):** Outlier points not assigned to any cluster by DBSCAN.")
                continue
            cluster_data = df_r[df_r["Cluster"] == cluster_id][num_cols].mean()
            n = (df_r["Cluster"] == cluster_id).sum()
            pct = round(n / len(df_r) * 100, 1)
            # 10% margin measured as a share of the magnitude, so negative means compare correctly
            margin = {f: 0.1 * abs(overall_means[f]) for f in num_cols}
            above = [f for f in num_cols if cluster_data[f] > overall_means[f] + margin[f]]
            below = [f for f in num_cols if cluster_data[f] < overall_means[f] - margin[f]]
            desc_parts = []
            if above:
                desc_parts.append(f"above-average {', '.join(above[:3])}")
            if below:
                desc_parts.append(f"below-average {', '.join(below[:3])}")
            desc = "; ".join(desc_parts) if desc_parts else "near-average across all features"
            lines.append(f"**Cluster {cluster_id}** ({n} records, {pct}%): Characterised by {desc}.")
            lines.append("")

    lines += [
        "",
        "## 8. Next Steps",
        "",
        "- **Label your clusters**: Review the profiles above and assign business-meaningful names "
        "(e.g. 'High-Value Customers', 'Occasional Buyers').",
        "- **Validate with domain experts**: The best cluster count balances statistical metrics "
        "with business interpretability.",
        "- **Test stability**: Run the same algorithm on a different random seed or sample "
        "to confirm clusters are stable.",
        "- **Consider DBSCAN**: If you used KMeans, try DBSCAN to see if noise points reveal outliers.",
        "- **Deploy**: Save the model using the `.joblib` export and wrap it in a sklearn Pipeline "
        "with the scaler for production use.",
        "",
        "---",
        "*Generated by ML Clustering Studio*",
    ]

    return "\n".join(lines)


