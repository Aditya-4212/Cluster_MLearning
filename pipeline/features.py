"""Step 3 - Feature engineering: new features, low-variance check and PCA.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import streamlit as st

from components.ui import (
    explain,
    nav_buttons,
    recovery_panel,
    section,
)
from pipeline.common import _clear_downstream, _need, _safe_html
from utils.charts import (
    pca_variance_chart,
)
from utils.data import (
    get_low_variance_features,
    get_numeric_cols,
    get_pca_explained,
)

# ============================================================
# STEP 3 — FEATURE ENGINEERING
# ============================================================

def step_features() -> None:
    section("Step 4 · Feature Engineering & Selection")
    _need("df_clean", "Complete the cleaning step first.")
    df = st.session_state.df_clean

    explain(
        "What is Feature Engineering?",
        "Feature engineering is the process of creating new, more informative inputs for your model "
        "by combining or transforming existing columns. For example, if you have 'Total Spend' and "
        "'Number of Visits', dividing them creates 'Spend per Visit' — a feature that may reveal "
        "customer value more clearly than either original column alone. "
        "You can also remove noisy features — counterintuitively, fewer but better features "
        "often produce <em>cleaner</em> clusters than many weak ones.",
        kind="learn",
    )

    # The working copy has its own session key, so the cleaned data is never changed here.
    base = st.session_state.df_features if st.session_state.df_features is not None else df
    num_cols = get_numeric_cols(base)
    df_eng   = base.copy()

    flash = st.session_state.get("feature_flash")
    if flash:
        st.success(flash)
        st.session_state.feature_flash = None

    # Show previously created features
    created = st.session_state.get("created_features", [])
    if created:
        st.markdown(
            f'<div class="success-box"><strong>Features created this session:</strong> '
            f'{", ".join(_safe_html(f) for f in created)}</div>',
            unsafe_allow_html=True,
        )

    # ── Ratio / Interaction features ──
    section("Create New Features")
    if len(num_cols) >= 2:
        with st.expander("Add ratio feature (A ÷ B)", expanded=st.session_state.get("expand_ratio", False)):
            c1, c2, c3 = st.columns(3)
            feat_a = c1.selectbox("Numerator",   num_cols, key="ra")
            feat_b = c2.selectbox("Denominator", num_cols, index=1, key="rb")
            feat_n = c3.text_input("Name", value=f"{feat_a}_per_{feat_b}")
            if st.button("Create Ratio Feature", key="create_ratio"):
                if not feat_n.strip():
                    st.warning("Give the feature a name.")
                elif feat_n in df_eng.columns:
                    st.warning(f"Feature '{feat_n}' already exists. Choose a different name.")
                else:
                    # A zero denominator gives a blank value, not infinity.
                    denom = df_eng[feat_b].where(df_eng[feat_b].abs() > 1e-12)
                    new_col = df_eng[feat_a] / denom
                    if new_col.notna().sum() == 0:
                        st.warning("Every row has a zero in the denominator, so this ratio would be empty. Choose another denominator.")
                    else:
                        df_eng[feat_n] = new_col
                        st.session_state.df_features = df_eng
                        st.session_state.created_features = list(st.session_state.get("created_features", [])) + [feat_n]
                        st.session_state.expand_ratio = True
                        st.session_state.feature_flash = f"Created: {feat_n}"
                        st.rerun()

        with st.expander("Add interaction feature (A × B)", expanded=st.session_state.get("expand_interact", False)):
            c1, c2, c3 = st.columns(3)
            feat_a2 = c1.selectbox("Feature A", num_cols, key="ia")
            feat_b2 = c2.selectbox("Feature B", num_cols, index=min(1, len(num_cols) - 1), key="ib")
            feat_n2 = c3.text_input("Name", value=f"{feat_a2}_x_{feat_b2}")
            if st.button("Create Interaction Feature", key="create_interact"):
                if not feat_n2.strip():
                    st.warning("Give the feature a name.")
                elif feat_n2 in df_eng.columns:
                    st.warning(f"Feature '{feat_n2}' already exists. Choose a different name.")
                else:
                    df_eng[feat_n2] = df_eng[feat_a2] * df_eng[feat_b2]
                    st.session_state.df_features = df_eng
                    st.session_state.created_features = list(st.session_state.get("created_features", [])) + [feat_n2]
                    st.session_state.expand_interact = True
                    st.session_state.feature_flash = f"Created: {feat_n2}"
                    st.rerun()
    else:
        st.info("Need ≥ 2 numeric columns to create ratio or interaction features.")

    # ── Feature selection ──
    section("Feature Selection")
    num_cols2 = get_numeric_cols(df_eng)
    low_var   = get_low_variance_features(df_eng) if num_cols2 else []
    if low_var:
        safe_lv = ", ".join(_safe_html(c) for c in low_var)
        st.markdown(
            f'<div class="warn-box"><strong>Low Variance Features:</strong> '
            f'{safe_lv} — these are near-constant and may add noise without adding signal. '
            f'Consider deselecting them below.</div>',
            unsafe_allow_html=True,
        )

    # When the columns change (a feature was added, or the data was re-cleaned), the selection
    # starts again from the default, so a new feature is included without manual action.
    signature = tuple(df_eng.columns)
    if st.session_state.get("feat_sig") != signature:
        st.session_state.pop("feat_selected", None)
        st.session_state.feat_sig = signature

    selected = st.multiselect(
        "Features to include in clustering",
        df_eng.columns.tolist(),
        default=[c for c in df_eng.columns if c not in low_var], key="feat_selected",
    )

    # ── PCA chart ──
    section("PCA Variance Explained")
    indiv, cum = get_pca_explained(df_eng)
    if indiv is not None:
        st.plotly_chart(pca_variance_chart(indiv, cum), use_container_width=True)
        explain(
            "What is PCA?",
            "<strong>Principal Component Analysis (PCA)</strong> is a technique that compresses "
            "many features into fewer 'super-features' called components, while preserving as much "
            "information (variance) as possible. The chart shows how many components are needed to "
            "explain 80% of the total variance in your data. "
            "In the clustering and results steps, PCA is used purely for <em>visualisation</em> — "
            "to reduce your data to 2D so it can be plotted. The actual clustering happens in the "
            "full feature space.",
            kind="learn",
        )

    if st.button("Lock Features & Continue →", type="primary", key="features_proceed"):
        if not selected:
            st.error("Please select at least one feature.")
            st.stop()
        df_final = df_eng[selected]
        _clear_downstream()
        st.session_state.df_features = df_eng
        st.session_state.df_engineered = df_final
        st.session_state.engineering_done = True
        st.session_state.step = 4
        st.rerun()

   # nav_buttons(back_step=2, back_label="Cleaning", proceed_label="Lock & Continue →",
   #             proceed_key="features_nav_proceed") 
    nav_buttons(back_step=2, back_label="Cleaning", show_proceed=False)
    recovery_panel(3)


