"""French Plotly conventions for archived and live evidence."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import LABELS

PALETTE = ("#082B43", "#009D80", "#577C96", "#B27637", "#788E9C")


def draw(fig, key, height=355):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12, r=18, t=26, b=14),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(color="#212C33", size=13), colorway=PALETTE,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", title_text=""),
        hoverlabel=dict(bgcolor="#082B43", font_color="#fff"), separators=", ",
    )
    fig.update_xaxes(gridcolor="#E1E8ED", zerolinecolor="#A5B6C2")
    fig.update_yaxes(gridcolor="#E1E8ED", zerolinecolor="#A5B6C2")
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "responsive": True,
                            "modeBarButtonsToRemove": ["select2d", "lasso2d"]})


def bars(frame, x, y, key, **kwargs):
    draw(px.bar(frame, x=x, y=y, labels=LABELS, color_discrete_sequence=PALETTE, **kwargs), key)


def waterfall(base, margin, groups, key):
    shown = groups.reindex(groups.abs().nlargest(10).index)
    other = float(groups.sum() - shown.sum())
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute", *(["relative"] * (len(shown) + 1)), "total"],
        y=["Marge de référence", *shown.index, "Autres variables", "Marge finale"],
        x=[base, *shown.tolist(), other, margin],
        increasing={"marker": {"color": PALETTE[1]}}, decreasing={"marker": {"color": "#A44150"}},
        totals={"marker": {"color": PALETTE[0]}}, connector={"line": {"color": "#617b95"}},
        hovertemplate="%{y}<br>%{x:.4f} log-odds<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title_text="Marge additive en log-odds")
    draw(fig, key, height=520)

