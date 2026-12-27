"""Shared pieces of the interface: page header, cards, badges and one chart style."""

from __future__ import annotations

import html
import re
from typing import Any, Iterable

import altair as alt
import pandas as pd
import streamlit as st

# Checked for colour-blind separation and contrast on the card colour (#101a2c). Order matters: never cycle it.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]
MUTED = "#5b6b84"
INK, INK_2, GRID, SURFACE = "#e8eef7", "#a3b3ca", "#1e2c44", "#101a2c"
SEVERITIES = ["Low", "Medium", "High", "Critical"]
SEVERITY_COLORS = {"Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}
AXIS = 46  # height of an axis with its title; Streamlit counts it inside the chart's height
BLUES = ["#101a2c", "#0f4a96", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]  # dark surface: more = lighter


def esc(value: Any) -> str:
    return html.escape(str(value))


def literal(value: Any) -> str:
    """Text from a log, a file or a language model for Markdown, shown exactly as written. Without this, a picture link in Gemini's answer would be
    loaded by the browser at once and could carry data out (OWASP LLM05:2025, improper output handling). No web address becomes a link."""
    text = re.sub(r"(?i)(://|www\.)", lambda m: m[0][0] + "\u2060" + m[0][1:], str(value))  # an invisible character
    return re.sub(r"([\\`*_{}\[\]<>#~$|:.])", r"\\\1", text)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """A CSV export in which no text can start a spreadsheet formula (OWASP, CSV injection): an apostrophe goes before such a sign. This also holds
    after a semicolon, a tab or a new line, because a spreadsheet may split the text there. Numbers stay as they are."""
    def safe(value: Any) -> Any:
        if not isinstance(value, str) or len(value) < 2:
            return value
        try:
            float(value)
            return value
        except ValueError:
            return re.sub(r"(^|[;\t\r\n])([\s\"']*)(?=[=+\-@\uff1d\uff0b\uff0d\uff20])", r"\1\2'", value)

    words = {name: frame[name].map(safe) for name in frame.columns if not pd.api.types.is_numeric_dtype(frame[name])}
    return frame.assign(**words).rename(columns=safe).to_csv(index=False).encode("utf-8")


def page_header(title: str, lead: str) -> None:
    st.title(title)
    st.markdown(f'<p class="tm-lead">{esc(lead)}</p>', unsafe_allow_html=True)


def kpis(items: Iterable[tuple[str, str, str]]) -> None:
    """Cards of (label, value, note); five or six are drawn in rows of three, so that no card stands alone."""
    items = list(items)
    columns = ' style="grid-template-columns: repeat(auto-fit, minmax(240px, 1fr))"' if len(items) in (5, 6) else ""
    cards = "".join(f'<div class="tm-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>'
                    f'<div class="n">{esc(note)}</div></div>' for label, value, note in items)
    st.markdown(f'<div class="tm-grid"{columns}>{cards}</div>', unsafe_allow_html=True)


def badge(text: str) -> str:
    level = str(text).lower()
    return f'<span class="tm-badge {level if level.title() in SEVERITIES else ""}"><i></i>{esc(text)}</span>'


def chips(pairs: Iterable[tuple[str, Any]]) -> None:
    st.markdown('<div class="tm-chips">' + "".join(f"<span>{esc(k)}<b>{esc(v)}</b></span>" for k, v in pairs) + "</div>",
                unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<div class="tm-foot">TriageMind is a research prototype. It supports an analyst and never acts on its own: '
                "every finding needs human review.</div>", unsafe_allow_html=True)


def show(chart: alt.TopLevelMixin, title: str | None = None, note: str | None = None, key: str | None = None) -> None:
    """Draw a chart in the common style."""
    if title:
        st.markdown(f"**{title}**")
    styled = (chart.configure(background="transparent", font="system-ui, 'Segoe UI', sans-serif")
              .configure_view(stroke=None)
              .configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor=GRID, domainColor="#3a4b68", tickColor="#3a4b68",
                              labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelLimit=260)
              .configure_legend(labelColor=INK, titleColor=INK_2, labelFontSize=12, titleFontSize=12, orient="top",
                                titleFontWeight="normal", symbolType="square")
              .configure_header(labelColor=INK, titleColor=INK_2, labelFontSize=13, labelFontWeight="bold"))
    st.altair_chart(styled, width="stretch", theme=None, key=key)
    if note:
        st.caption(note)


def bars(frame: pd.DataFrame, category: str, value: str, *, fmt: str = ".2f", highlight: str | None = None,
         domain: tuple[float, float] | None = None, title: str | None = None, reference: tuple[float, str] | None = None,
         colors: dict[str, str] | None = None, tooltip: list[str] | None = None, row_height: int = 30) -> alt.LayerChart:
    """Horizontal bars in the frame's order with the value at the tip. One colour; `highlight` names the bar the text is about."""
    top = float(frame[value].max() or 1)
    scale = alt.Scale(domain=list(domain) if domain else [0, top * 1.12 or 1], nice=False)
    axis = alt.Axis(grid=True, tickCount=5, labelBound=4, title=title or value, **({"format": fmt} if "%" in fmt else {}))
    base = alt.Chart(frame).encode(
        y=alt.Y(f"{category}:N", sort=list(frame[category]), title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8)),
        tooltip=[alt.Tooltip(f"{c}", format=fmt) if c == value else alt.Tooltip(f"{c}") for c in (tooltip or [category, value])])
    if colors:
        fill = alt.Color(f"{category}:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())), legend=None)
    elif highlight is not None:
        fill = alt.condition(alt.datum[category] == highlight, alt.value(SERIES[0]), alt.value(MUTED))
    else:
        fill = alt.value(SERIES[0])
    marks = base.mark_bar(size=18, cornerRadiusEnd=4).encode(x=alt.X(f"{value}:Q", scale=scale, axis=axis), color=fill)
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
        x=alt.X(f"{value}:Q", scale=scale), text=alt.Text(f"{value}:Q", format=fmt))
    layers = [marks, text]
    if reference:
        at = pd.DataFrame({"at": [reference[0]], "name": [reference[1]]})
        layers.insert(1, alt.Chart(at).mark_rule(strokeDash=[6, 4], color=INK_2, size=1.5).encode(x="at:Q", tooltip=["name", "at"]))
        layers.append(alt.Chart(at).mark_text(align="left", baseline="bottom", dx=4, dy=-2, color=INK_2, fontSize=11).encode(
            x="at:Q", y=alt.value(0), text="name"))
    return alt.layer(*layers).properties(height=row_height * len(frame) + AXIS)


def grouped_bars(frame: pd.DataFrame, category: str, value: str, series: str, order: list[str], *, fmt: str = ".2f",
                 domain: tuple[float, float] | None = None, title: str | None = None) -> alt.Chart:
    """Two to four series side by side for every category, with a legend."""
    scale = alt.Scale(domain=list(domain)) if domain else alt.Undefined
    return alt.Chart(frame).mark_bar(size=9, cornerRadiusEnd=3).encode(
        y=alt.Y(f"{category}:N", sort=list(dict.fromkeys(frame[category])), title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=8)),
        yOffset=alt.YOffset(f"{series}:N", sort=order),
        x=alt.X(f"{value}:Q", scale=scale, title=title or value, axis=alt.Axis(tickCount=5)),
        color=alt.Color(f"{series}:N", sort=order, title=None, scale=alt.Scale(domain=order, range=SERIES[:len(order)])),
        tooltip=[category, series, alt.Tooltip(value, format=fmt)],
    ).properties(height=(32 if len(order) <= 2 else 19 * len(order)) * frame[category].nunique() + AXIS + 28)  # room for every bar of a group


def heatmap(frame: pd.DataFrame, x: str, y: str, value: str, *, order_x: list[str], order_y: list[str], fmt: str = ".0%",
            x_title: str, y_title: str, text: bool = True, tooltip: list[Any] | None = None, height: int = 340,
            blank_below: float = .015) -> alt.LayerChart:
    """One-hue heat map, dark = little, light = much. Values under ``blank_below`` of the largest one get no number."""
    base = alt.Chart(frame).encode(
        x=alt.X(f"{x}:N", sort=order_x, title=x_title, axis=alt.Axis(orient="top", labelAngle=-35 if len(order_x) > 5 else 0, ticks=False, domain=False)),
        y=alt.Y(f"{y}:N", sort=order_y, title=y_title, axis=alt.Axis(ticks=False, domain=False)))
    top = float(frame[value].max() or 1)
    cells = base.mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(range=BLUES, domain=[0, top * .2, top * .4, top * .6, top * .8, top]), legend=None),
        tooltip=tooltip or [x, y, alt.Tooltip(value, format=fmt)])
    if not text:
        return alt.layer(cells).properties(height=height)
    labels = base.transform_filter(alt.datum[value] >= top * blank_below).mark_text(fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=fmt),
        color=alt.condition(alt.datum[value] > top * .62, alt.value("#0b0b0b"), alt.value(INK)))
    return alt.layer(cells, labels).properties(height=height)


def severity_counts(counts: dict[str, int], noun: str = "incidents") -> alt.LayerChart:
    """Counts per severity; free-text incidents can also be Informational, shown only when there are any."""
    levels = (["Informational"] if counts.get("Informational") else []) + SEVERITIES
    frame = pd.DataFrame([{"severity": s, noun: int(counts.get(s, 0))} for s in levels])
    return bars(frame, "severity", noun, fmt=",d", colors={"Informational": MUTED, **SEVERITY_COLORS}, title=noun)


def deferral(curve: pd.DataFrame, answered: float, wrong: float, name: str | None = None, height: int = 260) -> alt.LayerChart:
    """Share of wrong answers against the share of alerts answered, with one point marked. The curve has the columns coverage and error_rate."""
    plot = pd.DataFrame({"answered": curve["coverage"] * 100, "wrong": curve["error_rate"] * 100})
    x = alt.X("answered:Q", title="alerts answered (%)", scale=alt.Scale(domain=[0, 100]))
    y = alt.Y("wrong:Q", title="wrong among them (%)", scale=alt.Scale(domain=[0, 30]), axis=alt.Axis(tickCount=4))
    tips = [alt.Tooltip("answered", format=".0f", title="answered (%)"), alt.Tooltip("wrong", format=".1f", title="wrong (%)")]
    near = alt.selection_point(nearest=True, on="pointerover", fields=["answered"], empty=False)
    here = pd.DataFrame({"answered": [answered], "wrong": [wrong]})
    layers = [alt.Chart(plot).mark_line(color=SERIES[0], strokeWidth=2).encode(x, y),
              alt.Chart(plot).mark_point(size=90, filled=True, color=SERIES[0]).encode(
                  x, y, opacity=alt.condition(near, alt.value(1), alt.value(0)), tooltip=tips).add_params(near),
              alt.Chart(here).mark_point(size=130, filled=True, opacity=1, color=SERIES[1], stroke=SURFACE, strokeWidth=2).encode(x, y, tooltip=tips)]
    if name:
        layers.append(alt.Chart(here).mark_text(align="right", dx=-12, color=INK, fontSize=12).encode(x, y, text=alt.value(name)))
    return alt.layer(*layers).properties(height=height)


def text_table(frame: pd.DataFrame) -> None:
    """A table of sentences: the text wraps, so nothing is cut off. Cells are shown as written: no Markdown, and no web address becomes a link."""
    st.table(frame.map(lambda value: literal(f"{value:g}" if isinstance(value, float) else value)).set_index(frame.columns[0]))


def table(frame: pd.DataFrame, label: str = "Show the numbers as a table", digits: int | None = 3, **options: Any) -> None:
    with st.expander(label):
        st.dataframe(frame.round(digits) if digits is not None else frame, hide_index=True, width="stretch", **options)
