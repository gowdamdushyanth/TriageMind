"""
Triage Mind — Application Styling

Provides a dark cybersecurity dashboard theme for Streamlit.
"""


def get_soc_css() -> str:
    """Return the CSS used to style the Triage Mind interface."""

    return """
    <style>

    /* Main application background */
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #f1f5f9;
        font-weight: 700;
        letter-spacing: -0.4px;
    }

    /* Paragraphs and general text */
    p, label, .stMarkdown {
        color: #cbd5e1;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #070c17;
        border-right: 1px solid #1e293b;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f8fafc;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #111c2f;
        border: 1px solid #263449;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    /* Buttons */
    .stButton > button {
        background-color: #16a34a;
        color: #ffffff;
        border: 1px solid #22c55e;
        border-radius: 8px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #15803d;
        border-color: #4ade80;
        color: #ffffff;
    }

    /* Text input fields */
    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {
        background-color: #111c2f;
        color: #f1f5f9;
        border-color: #334155;
        border-radius: 8px;
    }

    /* Containers and bordered panels */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #0f192b;
        border-color: #263449;
        border-radius: 12px;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #263449;
        border-radius: 8px;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background-color: #0f192b;
        border: 1px solid #263449;
        border-radius: 8px;
    }

    /* Status colours */
    .severity-critical {
        color: #f87171;
        font-weight: 700;
    }

    .severity-high {
        color: #fb923c;
        font-weight: 700;
    }

    .severity-medium {
        color: #facc15;
        font-weight: 700;
    }

    .severity-low {
        color: #4ade80;
        font-weight: 700;
    }

    /* Custom information panel */
    .soc-card {
        background-color: #111c2f;
        border: 1px solid #263449;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }

    /* Application branding */
    .brand-title {
        color: #4ade80;
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .brand-subtitle {
        color: #94a3b8;
        font-size: 0.85rem;
    }

    /* Divider */
    hr {
        border-color: #263449;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 8px;
    }

    /* Footer */
    .soc-footer {
        color: #64748b;
        font-size: 0.8rem;
        text-align: center;
        padding-top: 25px;
    }

    </style>
    """