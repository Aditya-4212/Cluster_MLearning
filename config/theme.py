# ============================================================
# config/theme.py
# Minimal CSS: system font, plain boxes, thin accent borders.
# ============================================================

import base64
from pathlib import Path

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

/* Sidebar pipeline: hover effect, pulse on the current stage, flowing connectors */
.ml-row { padding: 2px 6px; margin: 0 -6px; border-radius: 8px; cursor: default;
          transition: transform 0.2s, background 0.2s; }
.ml-row:hover { transform: translateX(6px); background: rgba(37, 99, 235, 0.14); }
.ml-dot { flex: none; transition: transform 0.2s, box-shadow 0.2s; }
.ml-row:hover .ml-dot { transform: scale(1.18); box-shadow: 0 0 10px rgba(37, 99, 235, 0.7); }
.ml-here { animation: ml-pulse 1.6s ease-out infinite; }
@keyframes ml-pulse {
    0%   { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.65); }
    100% { box-shadow: 0 0 0 10px rgba(37, 99, 235, 0); }
}
.ml-line { position: relative; overflow: hidden; }
.ml-line::after {
    content: ""; position: absolute; left: 0; width: 100%; height: 6px;
    background: #2563eb; animation: ml-flow 1.4s linear infinite;
}
@keyframes ml-flow { from { top: -6px; } to { top: 100%; } }
@media (prefers-reduced-motion: reduce) {
    .ml-here, .ml-line::after { animation: none; }
    .ml-line::after { display: none; }
    .ml-row, .ml-dot { transition: none; }
}
</style>
"""


_BG_FILE = Path(__file__).resolve().parent.parent / "assets" / "background.png"


def _background_css(dark: bool) -> str:
    """The background picture, with a white tint (light) or a navy tint (dark) over it."""
    data = base64.b64encode(_BG_FILE.read_bytes()).decode()
    tint = "rgba(4, 16, 34, 0.86)" if dark else "rgba(255, 255, 255, 0.35)"
    side = "rgba(8, 22, 44, 0.96)" if dark else "rgba(240, 249, 255, 0.92)"
    return f"""
<style>
.stApp {{
    background: linear-gradient({tint}, {tint}),
                url("data:image/png;base64,{data}") center / cover fixed;
}}
[data-testid="stHeader"]  {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {side}; }}
</style>
"""


_DARK_CSS = """
<style>
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li,
.stApp label, .stApp summary, .stApp td, .stApp th,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"],
[data-testid="stWidgetLabel"] * { color: #e2e8f0 !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #94a3b8 !important; }
.sec { color: #cbd5e1; border-color: #334155; }
.card, .insight, .warn-box, .success-box, .learn-box {
    background: #10213c; color: #e2e8f0; border-top-color: #334155;
    border-right-color: #334155; border-bottom-color: #334155;
}
[style*="color: rgb(91, 97, 112)"] { color: #cbd5e1 !important; }
[style*="color: rgb(180, 83, 9)"]  { color: #fbbf24 !important; }
[style*="color: rgb(4, 120, 87)"]  { color: #34d399 !important; }
[style*="color: rgb(190, 18, 60)"] { color: #fb7185 !important; }
[style*="color: rgb(3, 105, 161)"] { color: #38bdf8 !important; }
[style*="background: rgb(249, 250, 251)"] { background: #10213c !important; border-color: #334155 !important; }
[data-testid="stFileUploaderFile"] * { color: #e2e8f0 !important; }

/* Buttons (the primary ones keep their colour) */
.stApp button[kind="secondary"], .stApp button[data-testid="stBaseButton-secondary"] {
    background: #13294a; border-color: #334e75; color: #e2e8f0;
}
.stApp button[kind="primary"] p { color: #ffffff !important; }

/* Inputs, dropdowns, uploader, expanders */
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"], .stApp input,
[data-testid="stFileUploaderDropzone"] {
    background: #13294a !important; color: #e2e8f0 !important; border-color: #334e75 !important;
}
[data-testid="stFileUploaderDropzone"] *, [data-baseweb="select"] svg { color: #e2e8f0 !important; fill: #e2e8f0; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
    background: #13294a !important; color: #e2e8f0 !important;
}
[data-testid="stExpander"] details { background: rgba(16, 33, 60, 0.85); border-color: #334155; }
[data-testid="stTooltipIcon"] svg { stroke: #94a3b8; }

/* Charts keep their dark lettering, so they sit on a light panel */
[data-testid="stPlotlyChart"] { background: #f8fafc; border-radius: 8px; padding: 6px; }
</style>
"""


def inject_css(dark: bool = False) -> None:
    """Call once on every run."""
    import streamlit as st
    st.markdown(CSS + _background_css(dark) + (_DARK_CSS if dark else ""), unsafe_allow_html=True)
