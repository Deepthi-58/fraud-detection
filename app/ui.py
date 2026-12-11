"""The dashboard's small design system: one stylesheet + a few HTML building blocks.

Every page uses these helpers, so spacing, colours, cards and badges look the
same everywhere. Change a value here and the whole app follows.

Colours (light theme):
  surface  #ffffff   page #f6f7f9   border #e4e7ec
  ink      #191919   muted #666666  primary #2370cd (blue)
  status   critical #dc3c3d, serious #f18a59, good #0aac23 - always shown
           with a text label, never colour alone
"""
import html

import streamlit as st

PRIMARY = "#2370cd"
SERIES = "#257de0"          # single-series chart colour
MUTED_SERIES = "#c9d3e0"    # context bars (e.g. "other days")
STATUS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#0aac23",
          "fraud": "#dc3c3d", "legit": "#0aac23", "Review": "#2370cd", "Approve": "#98a2b3"}

CSS = """
<style>

:root {
  --surface: #ffffff; --page: #f6f7f9; --border: #e4e7ec; --border-strong: #d0d5dd;
  --ink: #191919; --ink-2: #344054; --muted: #666666; --primary: #2370cd; --primary-dark: #1b64be;
  --primary-soft: #eef4fc; --radius: 12px;
  --shadow: 0 1px 2px rgba(16, 24, 40, .04), 0 1px 3px rgba(16, 24, 40, .06);
}
.stApp { background: var(--page); }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] { display: none; }
[data-testid="stSidebarNav"] a { border-radius: 8px; margin: 1px 0; transition: background .15s ease; }
[data-testid="stSidebarNav"] a:hover { background: var(--page); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: var(--primary-soft); }
[data-testid="stSidebarNav"] a[aria-current="page"] span { color: var(--primary) !important; font-weight: 600; }
[data-testid="stNavSectionHeader"] {
  font-size: .72rem !important; text-transform: uppercase; letter-spacing: .06em;
  color: var(--muted) !important; font-weight: 600; margin-top: .9rem;
}
[data-testid="stSidebarHeader"] { padding-bottom: .5rem; }
[data-testid="stSidebarLogo"], [data-testid="stLogo"] { height: 2.25rem !important; max-width: 100%; }

/* ---------- page header ---------- */
.page-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
  flex-wrap: wrap; margin-bottom: 1.25rem; }
.page-title { font-size: 1.6rem; font-weight: 700; color: var(--ink); margin: 0; line-height: 1.2; }
.page-sub { color: var(--muted); font-size: .95rem; margin-top: .3rem; }
.page-meta { display: flex; gap: .5rem; flex-wrap: wrap; }

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
  background: var(--surface); border-radius: var(--radius) !important; box-shadow: var(--shadow);
}
.stMarkdown p.card-title { font-weight: 600; color: var(--ink); font-size: 1rem; margin: 0 0 .1rem; }
.stMarkdown p.card-sub { color: var(--muted); font-size: .85rem; margin: 0 0 .75rem; }

/* KPI grid: wraps to 2 or 1 columns on smaller screens */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;
  margin-bottom: 1rem; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1rem 1.1rem; box-shadow: var(--shadow); }
.kpi-label { color: var(--muted); font-size: .8rem; font-weight: 500; }
.kpi-value { color: var(--ink); font-size: 1.65rem; font-weight: 700; margin-top: .2rem;
  font-variant-numeric: tabular-nums; }
.kpi-hint { color: var(--muted); font-size: .78rem; margin-top: .15rem; }

/* badges: dot (colour) + label (ink) */
.badge { display: inline-flex; align-items: center; gap: .4rem; padding: .2rem .6rem; border-radius: 999px;
  background: var(--page); border: 1px solid var(--border); color: var(--ink-2); font-size: .78rem;
  font-weight: 500; white-space: nowrap; }
.badge .dot { width: 7px; height: 7px; border-radius: 50%; }

/* reasons list with impact bars */
.reason { display: grid; grid-template-columns: 1fr 90px; gap: .75rem; align-items: center;
  padding: .55rem 0; border-bottom: 1px solid var(--border); font-size: .88rem; color: var(--ink-2); }
.reason:last-child { border-bottom: 0; }
.bar { height: 6px; background: var(--page); border-radius: 4px; overflow: hidden; }
.bar > span { display: block; height: 100%; background: var(--primary); border-radius: 4px; }

/* key-value list */
.kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .75rem 1rem; }
.kv div span { display: block; color: var(--muted); font-size: .75rem; }
.kv div b { color: var(--ink); font-weight: 600; font-size: .92rem; font-variant-numeric: tabular-nums; }

/* big score */
.score { font-size: 2.6rem; font-weight: 700; color: var(--ink); line-height: 1; font-variant-numeric: tabular-nums; }
.score-sub { color: var(--muted); font-size: .85rem; margin-top: .35rem; }

.empty { text-align: center; color: var(--muted); padding: 2.5rem 1rem; font-size: .92rem; }

/* ---------- buttons & inputs ---------- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 8px; font-weight: 500; transition: all .15s ease; min-height: 2.5rem;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  box-shadow: 0 1px 2px rgba(16, 24, 40, .08);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--primary-dark); border-color: var(--primary-dark);
}
.stButton > button:focus-visible { box-shadow: 0 0 0 3px rgba(35, 112, 205, .25) !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
[data-testid="stCaptionContainer"] { color: var(--muted); }

/* ---------- small screens ---------- */
@media (max-width: 640px) {
  .block-container { padding: 4.25rem .9rem 2rem; }
  .kpi-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; }
  .kpi { padding: .85rem .9rem; }
  .page-title { font-size: 1.3rem; }
  .kpi-value { font-size: 1.35rem; }
  .score { font-size: 2.1rem; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


ASSETS = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "assets")


def brand(status_text, connected):
    """Logo at the top of the sidebar; returns the connection badge (HTML)."""
    import os
    st.logo(os.path.join(ASSETS, "logo.svg"), size="large", icon_image=os.path.join(ASSETS, "icon.svg"))
    return badge(status_text, colour=STATUS["Low"] if connected else STATUS["Medium"])


def badge(text, tone=None, colour=None):
    colour = colour or STATUS.get(tone or text, "#98a2b3")
    return f'<span class="badge"><span class="dot" style="background:{colour}"></span>{esc(text)}</span>'


def page_header(title, subtitle="", meta_html=""):
    st.markdown(
        f"""<div class="page-head"><div><div class="page-title" role="heading" aria-level="1">{esc(title)}</div>
        <div class="page-sub">{esc(subtitle)}</div></div><div class="page-meta">{meta_html}</div></div>""",
        unsafe_allow_html=True)


def card_title(title, subtitle=""):
    sub = f'<p class="card-sub">{esc(subtitle)}</p>' if subtitle else '<div style="height:.5rem"></div>'
    st.markdown(f'<p class="card-title">{esc(title)}</p>{sub}', unsafe_allow_html=True)


def kpis(items):
    """items: list of (label, value, hint)."""
    cells = "".join(
        f'<div class="kpi"><div class="kpi-label">{esc(l)}</div><div class="kpi-value">{esc(v)}</div>'
        f'<div class="kpi-hint">{esc(h)}</div></div>' for l, v, h in items)
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def reasons(items):
    if not items:
        st.markdown('<div class="empty">No strong fraud signals for this payment.</div>', unsafe_allow_html=True)
        return
    top = max(r["impact"] for r in items) or 1
    rows = "".join(
        f'<div class="reason"><div>{esc(r["text"])}</div>'
        f'<div class="bar" title="impact +{r["impact"]:.2f}"><span style="width:{100 * r["impact"] / top:.0f}%"></span></div></div>'
        for r in items)
    st.markdown(rows, unsafe_allow_html=True)


def key_values(pairs):
    cells = "".join(f"<div><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in pairs)
    st.markdown(f'<div class="kv">{cells}</div>', unsafe_allow_html=True)


def empty(text):
    st.markdown(f'<div class="empty">{esc(text)}</div>', unsafe_allow_html=True)


def val(x, default="–"):
    """Display value: None / NaN / empty -> a dash."""
    if x is None or (isinstance(x, float) and x != x) or (isinstance(x, str) and not x.strip()):
        return default
    return x


def card(row):
    """'visa · credit' from whatever card details exist."""
    parts = [val(row.get(c), "") for c in ("card4", "card6")]
    return " · ".join(p for p in parts if p) or "–"


def money(x):
    return "–" if val(x) == "–" else f"${x:,.2f}"


def pct(x, digits=1):
    return "–" if val(x) == "–" else f"{100 * x:.{digits}f}%"


def bar_chart(df, x, y, x_title, y_title, highlight=None, fmt=",.0f"):
    """Single-series bar chart: thin bars, rounded top, recessive axes, hover tooltip.
    `highlight` = one x value drawn in the series colour, the others muted."""
    import altair as alt
    colour = (alt.condition(alt.datum[x] == highlight, alt.value(SERIES), alt.value(MUTED_SERIES))
              if highlight is not None else alt.value(SERIES))
    return (alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=18)
            .encode(x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=fmt, tickCount=4)),
                    color=colour,
                    tooltip=[alt.Tooltip(f"{x}:O", title=x_title), alt.Tooltip(f"{y}:Q", title=y_title, format=fmt)])
            .properties(height=240)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=False, domainColor="#d0d5dd", tickColor="#d0d5dd",
                            labelColor="#666666", titleColor="#666666", labelFont="Inter", titleFont="Inter")
            .configure_axisY(grid=True, gridColor="#eef0f3", domain=False, ticks=False))
