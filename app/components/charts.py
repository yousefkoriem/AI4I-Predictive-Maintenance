"""Shared Altair charts using the beige/green palette."""
import altair as alt
import pandas as pd

from app.settings import AMBER, GREEN, LIGHT_GREEN, RED, SAND

RISK_COLORS = alt.Scale(domain=["Low", "Medium", "High"], range=[LIGHT_GREEN, AMBER, RED])


def _style(chart: alt.Chart) -> alt.Chart:
    return chart.configure(background="transparent").configure_view(strokeWidth=0)


def category_bar(df: pd.DataFrame, category: str, value: str, color: str = GREEN, height: int = 240):
    chart = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=3).encode(
        x=alt.X(f"{category}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{value}:Q", title=None),
        tooltip=[category, value],
    ).properties(height=height)
    return _style(chart)


def risk_bar(df: pd.DataFrame, height: int = 240):
    """df has columns Risk and Count."""
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Risk:N", sort=["Low", "Medium", "High"], title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Count:Q", title=None),
        color=alt.Color("Risk:N", scale=RISK_COLORS, legend=None),
        tooltip=["Risk", "Count"],
    ).properties(height=height)
    return _style(chart)


def histogram(df: pd.DataFrame, column: str, threshold: float | None = None, height: int = 240):
    base = alt.Chart(df).mark_bar(color=GREEN, opacity=0.85).encode(
        x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=20, extent=[0, 1]), title="Failure probability"),
        y=alt.Y("count()", title=None),
    ).properties(height=height)
    if threshold is not None:
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=RED, strokeDash=[5, 4]).encode(x="t:Q")
        base = base + rule
    return _style(base)


def time_line(df: pd.DataFrame, height: int = 240):
    """df has timestamp and Failure Prob."""
    pts = alt.Chart(df).mark_circle(color=GREEN, size=60).encode(
        x=alt.X("timestamp:T", title=None),
        y=alt.Y("Failure Prob:Q", scale=alt.Scale(domain=[0, 1]), title="Failure probability"),
        tooltip=["timestamp", alt.Tooltip("Failure Prob:Q", format=".3f")],
    )
    line = alt.Chart(df).mark_line(color=SAND).encode(x="timestamp:T", y="Failure Prob:Q")
    return _style((line + pts).properties(height=height))


def probability_gauge(prob: float, threshold: float, height: int = 70):
    """Horizontal bar 0..1 with a decision-threshold marker."""
    data = pd.DataFrame({"p": [prob]})
    bar = alt.Chart(data).mark_bar(color=RED if prob >= threshold else GREEN, size=26).encode(
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), title=None))
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color="#2B2B24", size=3).encode(x="t:Q")
    return _style((bar + rule).properties(height=height))


def mode_probability_chart(df: pd.DataFrame, height: int = 260):
    """df: Mode, Probability, Threshold, Flagged (bool)."""
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Mode:N", sort="-x", title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability"),
        color=alt.condition("datum.Flagged", alt.value(RED), alt.value(LIGHT_GREEN)),
        tooltip=["Mode", alt.Tooltip("Probability:Q", format=".3f"), alt.Tooltip("Threshold:Q", format=".2f")],
    )
    ticks = alt.Chart(df).mark_tick(color="#2B2B24", thickness=3, size=22).encode(
        y=alt.Y("Mode:N", sort="-x"), x="Threshold:Q")
    return _style((bars + ticks).properties(height=height))
