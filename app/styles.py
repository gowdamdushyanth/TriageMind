"""Look of the TriageMind interface. Base colours come from .streamlit/config.toml; this adds cards, navigation and badges."""


def get_soc_css() -> str:
    """CSS for the whole application. Status colours always appear together with a text label."""

    return """
<style>
:root {
  --tm-card: #101a2c; --tm-line: #24344f; --tm-ink: #e8eef7; --tm-ink-2: #a3b3ca; --tm-accent: #338ced;
  --tm-good: #0aac23; --tm-warning: #fbb315; --tm-serious: #f18a59; --tm-critical: #dc3c3d;
}
.stApp { background: radial-gradient(1100px 420px at 70% -160px, #14294a 0%, rgba(10,17,32,0) 70%), #0a1120; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1 { font-size: 2rem !important; letter-spacing: -0.02em; padding-bottom: 0 !important; }
h2 { font-size: 1.35rem !important; letter-spacing: -0.01em; }
h3 { font-size: 1.08rem !important; }
[data-testid="stCaptionContainer"] { opacity: 1; }
[data-testid="stCaptionContainer"] p { color: var(--tm-ink-2); }

/* Sidebar and navigation: the radio group is drawn as a menu, and stays a real radio group for keyboard and screen reader */
[data-testid="stSidebar"] { background: #070d19; border-right: 1px solid var(--tm-line); }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap: 2px; width: 100%; margin-top: 10px; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div, [data-testid="stSidebar"] [data-testid="stRadio"] { width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] { width: 100%; padding: 8px 10px; margin: 0; border-radius: 8px; cursor: pointer; transition: background .12s ease; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { color: var(--tm-ink-2); font-size: .94rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p [role="img"] { margin-right: 6px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: #111d33; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { background: #16294a; box-shadow: inset 3px 0 0 var(--tm-accent); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: var(--tm-ink); font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:focus-visible) { outline: 2px solid var(--tm-accent); }
.tm-brand { display: flex; align-items: center; gap: 10px; margin: -6px 0 2px; }
.tm-brand svg { flex: none; }
.tm-brand b { color: var(--tm-ink); font-size: 1.25rem; letter-spacing: -0.01em; }
.tm-brand span { color: var(--tm-ink-2); font-size: .8rem; display: block; line-height: 1.2; }
.tm-state { color: var(--tm-ink-2); font-size: .84rem; line-height: 1.75; }
.tm-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; background: var(--tm-good); }
.tm-dot.off { background: #5b6b84; }

/* Cards */
.tm-grid { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(172px, 1fr)); margin: 4px 0 10px; }
.tm-kpi { background: var(--tm-card); border: 1px solid var(--tm-line); border-radius: 12px; padding: 14px 16px 12px; }
.tm-kpi .l { color: var(--tm-ink-2); font-size: .84rem; line-height: 1.3; }
.tm-kpi .v { color: var(--tm-ink); font-size: 1.75rem; font-weight: 650; line-height: 1.25; letter-spacing: -0.01em; margin: 2px 0; overflow-wrap: anywhere; }
.tm-kpi .n { color: var(--tm-ink-2); font-size: .8rem; line-height: 1.4; }
.tm-lead { color: var(--tm-ink-2); font-size: 1.02rem; line-height: 1.55; max-width: 92ch; margin: 2px 0 12px; }
[data-testid="stMetric"] { background: var(--tm-card); border: 1px solid var(--tm-line); border-radius: 12px; padding: 14px 16px; }
[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 600; }
[data-testid="stTable"] { font-size: .9rem; }
[data-testid="stExpander"] details { background: rgba(16,26,44,.6); border-color: var(--tm-line); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }

/* Pipeline strip */
.tm-flow { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 2px 0 16px; counter-reset: step; }
.tm-flow > div { background: var(--tm-card); border: 1px solid var(--tm-line); border-radius: 10px; padding: 12px 14px; }
.tm-flow b { display: block; color: var(--tm-ink); font-size: .95rem; margin-bottom: 2px; }
.tm-flow span { color: var(--tm-ink-2); font-size: .82rem; line-height: 1.4; display: block; }
@media (max-width: 900px) { .tm-flow { grid-template-columns: 1fr; } }

/* Severity and decision labels */
.tm-badge { display: inline-flex; align-items: center; gap: 7px; border: 1px solid var(--tm-line); border-radius: 999px; padding: 2px 11px 2px 9px; font-size: .84rem; color: var(--tm-ink); background: #0d1728; white-space: nowrap; }
.tm-badge i { width: 9px; height: 9px; border-radius: 50%; background: #5b6b84; }
.tm-badge.low i { background: var(--tm-good); } .tm-badge.medium i { background: var(--tm-warning); }
.tm-badge.high i { background: var(--tm-serious); } .tm-badge.critical i { background: var(--tm-critical); }
.tm-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 2px 0 10px; }
.tm-chips span { background: #0d1728; border: 1px solid var(--tm-line); border-radius: 6px; padding: 3px 9px; font-size: .84rem; color: var(--tm-ink-2); }
.tm-chips b { color: var(--tm-ink); font-weight: 600; margin-left: 5px; }

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 8px; font-weight: 600; }
[data-testid="stFormSubmitButton"] > button { background: var(--tm-accent); border-color: var(--tm-accent); color: #fff; }
.tm-foot { color: #7f90aa; font-size: .8rem; border-top: 1px solid var(--tm-line); margin-top: 28px; padding-top: 12px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""
