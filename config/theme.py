# ============================================================
# config/theme.py
# Minimal CSS: system font, plain boxes, thin accent borders.
# ============================================================

CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1200px; }

.sec {
    font-size: 0.85rem; font-weight: 600; letter-spacing: 0.02em;
    color: #4b5563; border-bottom: 1px solid #e5e7eb;
    padding-bottom: 0.35rem; margin: 1.6rem 0 1rem;
}

.card, .insight, .warn-box, .success-box, .learn-box {
    border: 1px solid #e5e7eb; border-radius: 6px;
    padding: 0.85rem 1rem; margin: 0.6rem 0;
    background: #ffffff; color: #374151; font-size: 0.92rem; line-height: 1.6;
}
.insight      { border-left: 3px solid #2563eb; }
.warn-box     { border-left: 3px solid #d97706; }
.success-box  { border-left: 3px solid #059669; }
.learn-box    { border-left: 3px solid #7c3aed; }
</style>
"""


def inject_css() -> None:
    """Call once at app startup."""
    import streamlit as st
    st.markdown(CSS, unsafe_allow_html=True)
