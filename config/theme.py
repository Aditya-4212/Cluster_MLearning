# ============================================================
# config/theme.py
# Look and feel, taken from the ML Cluster APP frontend.
# Colours live in CSS variables: a dark set (the default) and a light set.
# The Dark mode toggle in the sidebar switches between them.
# ============================================================

import streamlit as st

_FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800"
    "&family=IBM+Plex+Mono:wght@400;500;600&family=Outfit:wght@300;400;500&display=swap');"
)

DARK_VARS = {
    "bg": "#07080f", "bg2": "#0d0e1a", "card": "#111225", "card2": "#181930",
    "border": "#1e2035", "border2": "#2a2c4a",
    "cyan": "#22d3ee", "violet": "#a78bfa", "emerald": "#34d399",
    "amber": "#fbbf24", "rose": "#fb7185",
    "text": "#e2e4f0", "muted": "#8b90b0", "dim": "#2e3050",
    "input": "#13294a", "plot": "#f8fafc",
}

LIGHT_VARS = {
    "bg": "#f1f5f9", "bg2": "#ffffff", "card": "#ffffff", "card2": "#f8fafc",
    "border": "#e2e8f0", "border2": "#cbd5e1",
    "cyan": "#0284c7", "violet": "#7c3aed", "emerald": "#059669",
    "amber": "#b45309", "rose": "#be123c",
    "text": "#1f2937", "muted": "#475569", "dim": "#cbd5e1",
    "input": "#ffffff", "plot": "#f8fafc",
}

_FIXED = {
    "font-head": "'Syne', sans-serif",
    "font-mono": "'IBM Plex Mono', monospace",
    "font-body": "'Outfit', sans-serif",
}

# Component rules. They only read the CSS variables above, so they work in both modes.
_COMPONENTS = """
html, body, [class*="css"] {
    font-family: var(--font-body) !important;
}
.block-container { padding: 1.5rem 2rem 3rem; max-width: 1400px; }

/* Hero */
.hero { padding: 1.2rem 0 0.8rem; margin-bottom: 1rem; }
.hero-title {
    font-family: var(--font-head); font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, var(--cyan) 0%, var(--violet) 60%, var(--rose) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0; line-height: 1.1;
}
.hero-sub { font-size: 0.9rem; color: var(--muted); margin-top: 0.5rem; font-family: var(--font-mono); }

/* Section headings */
.sec {
    font-family: var(--font-mono); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted);
    border-bottom: 1px solid var(--border); padding-bottom: 0.4rem;
    margin: 1.8rem 0 1.2rem; display: flex; align-items: center; gap: 0.5rem;
}
.sec::before { content: ''; width: 6px; height: 6px; border-radius: 50%; background: var(--cyan); flex-shrink: 0; }

/* Cards and boxes */
.card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;
    position: relative; overflow: hidden;
}
.card-title {
    font-family: var(--font-head); font-size: 1rem; font-weight: 700;
    color: var(--text); margin-bottom: 0.6rem;
}
.card-desc { font-size: 0.85rem; color: var(--muted); line-height: 1.6; margin-bottom: 0.8rem; }

.insight {
    background: linear-gradient(135deg, rgba(34,211,238,0.06), rgba(167,139,250,0.06));
    border: 1px solid rgba(34,211,238,0.22); border-left: 3px solid var(--cyan);
    border-radius: 8px; padding: 0.9rem 1.1rem; margin: 0.8rem 0;
    font-size: 0.88rem; color: var(--muted); line-height: 1.7;
}
.insight strong { color: var(--cyan); }
.warn-box {
    background: rgba(251,191,36,0.07); border: 1px solid rgba(251,191,36,0.25);
    border-left: 3px solid var(--amber); border-radius: 8px;
    padding: 0.8rem 1rem; margin: 0.6rem 0; font-size: 0.88rem; color: var(--muted);
}
.warn-box strong { color: var(--amber); }
.success-box {
    background: rgba(52,211,153,0.07); border: 1px solid rgba(52,211,153,0.25);
    border-left: 3px solid var(--emerald); border-radius: 8px;
    padding: 0.8rem 1rem; margin: 0.6rem 0; font-size: 0.88rem; color: var(--muted);
}
.success-box strong { color: var(--emerald); }
.learn-box {
    background: rgba(167,139,250,0.07); border: 1px solid rgba(167,139,250,0.25);
    border-radius: 8px; padding: 1rem 1.2rem; margin: 1rem 0;
}
.learn-title {
    font-family: var(--font-mono); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.15em; text-transform: uppercase; color: var(--violet); margin-bottom: 0.5rem;
}
.learn-body { font-size: 0.88rem; color: var(--muted); line-height: 1.8; }
.learn-body strong { color: var(--text); }
.recovery-title {
    font-family: var(--font-mono); font-size: 0.65rem; font-weight: 600;
    letter-spacing: 0.15em; text-transform: uppercase; color: var(--rose); margin-bottom: 0.6rem;
}

/* Sidebar: one list of steps */
[data-testid="stSidebar"] { border-right: 1px solid var(--border) !important; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: var(--font-head); font-weight: 700; letter-spacing: 0.01em;
}
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start; text-align: left; font-family: var(--font-body) !important;
    text-transform: none !important; letter-spacing: 0 !important; font-size: 0.95rem !important;
    padding: 0.55rem 0.9rem !important; min-height: 2.5rem;
}

/* Buttons */
.stButton > button {
    font-family: var(--font-mono) !important; font-size: 0.75rem !important;
    letter-spacing: 0.06em !important; text-transform: uppercase !important;
    border-radius: 8px !important; padding: 0.55rem 1.4rem !important;
    transition: transform 0.15s, box-shadow 0.15s !important; font-weight: 600 !important;
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--cyan), #0ea5e9) !important;
    color: #ffffff !important; border: none !important;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px); box-shadow: 0 6px 22px rgba(34,211,238,0.28) !important;
}
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] {
    background: var(--card) !important; color: var(--text) !important; border: 1px solid var(--border2) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 0 !important; border-bottom: 1px solid var(--border) !important; }
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-mono) !important; font-size: 0.7rem !important;
    letter-spacing: 0.08em !important; text-transform: uppercase !important; padding: 0.7rem 1.1rem !important;
}
.stTabs [aria-selected="true"] { color: var(--cyan) !important; }

/* Metrics, tables, expanders, uploader */
[data-testid="stMetric"] {
    background: var(--card2); border: 1px solid var(--border2);
    border-radius: 8px; padding: 0.8rem 1rem;
}
div[data-testid="stMetricValue"] { font-family: var(--font-mono) !important; }
div[data-testid="stMetricLabel"] {
    font-family: var(--font-mono) !important; font-size: 0.7rem !important;
    letter-spacing: 0.1em !important; text-transform: uppercase !important;
}
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
[data-testid="stExpander"] { border-radius: 8px !important; }
[data-testid="stFileUploadDropzone"] {
    border: 1px dashed var(--border2) !important; border-radius: 10px !important;
}
[data-testid="stFileUploadDropzone"]:hover { border-color: var(--cyan) !important; }
hr { border-color: var(--border) !important; }

/* Plotly charts keep dark lettering, so they sit on a light panel */
[data-testid="stPlotlyChart"] { background: var(--plot); border-radius: 8px; padding: 6px; }
"""

# Streamlit's own widgets read the same variables, so they follow the mode too.
_STREAMLIT_COLOURS = """
.stApp { background: var(--bg) !important; }
[data-testid="stHeader"] { background: var(--bg) !important; }
[data-testid="stSidebar"] { background: var(--bg2) !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp summary, .stApp td, .stApp th, [data-testid="stMetricValue"],
[data-testid="stMetricLabel"], [data-testid="stWidgetLabel"] * { color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"], .stApp input,
[data-testid="stFileUploaderDropzone"] {
    background: var(--input) !important; color: var(--text) !important; border-color: var(--border2) !important;
}
[data-testid="stFileUploaderDropzone"] *, [data-baseweb="select"] svg { color: var(--text) !important; fill: var(--text); }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
    background: var(--input) !important; color: var(--text) !important;
}
[data-testid="stExpander"] details { background: var(--card); border-color: var(--border); }
[data-testid="stExpander"] summary { color: var(--text) !important; }
.stApp [data-testid="stAlert"] { color: var(--text); }
"""


def _root_block(mode_vars: dict) -> str:
    lines = [f"  --{name}: {value};" for name, value in {**mode_vars, **_FIXED}.items()]
    return ":root {\n" + "\n".join(lines) + "\n}"


def build_css(dark: bool = True) -> str:
    """The full stylesheet for one mode. Pure text, so it can be tested without Streamlit."""
    vars_ = DARK_VARS if dark else LIGHT_VARS
    return (
        "<style>\n" + _FONTS + "\n" + _root_block(vars_) + "\n"
        + _COMPONENTS + _STREAMLIT_COLOURS + "\n</style>"
    )


def inject_css(dark: bool = True) -> None:
    """Call once on every run. The dark look is the default."""
    st.markdown(build_css(dark), unsafe_allow_html=True)
