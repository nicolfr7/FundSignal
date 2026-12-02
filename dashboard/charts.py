"""French Plotly conventions for archived and live evidence."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import LABELS

PALETTE = ("#76BDFF", "#63DBC0", "#B6A1FC", "#E6AE70", "#A9BDCF")


def draw(fig, key, height=355):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=12, r=18, t=26, b=14),
        paper_bgcolor="#101d2d", plot_bgcolor="#101d2d",
        font=dict(color="#D8E6F5", size=13), colorway=PALETTE,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", title_text=""),
        hoverlabel=dict(bgcolor="#223951", font_color="#fff"), separators=", ",
    )
    fig.update_xaxes(gridcolor="#24364B", zerolinecolor="#455B72")
    fig.update_yaxes(gridcolor="#24364B", zerolinecolor="#455B72")
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "responsive": True,
                            "modeBarButtonsToRemove": ["select2d", "lasso2d"]})


def bars(frame, x, y, key, **kwargs):
    draw(px.bar(frame, x=x, y=y, labels=LABELS, color_discrete_sequence=PALETTE, **kwargs), key)


def lines(frame, x, y, key, **kwargs):
    draw(px.line(frame, x=x, y=y, labels=LABELS, color_discrete_sequence=PALETTE, **kwargs), key)


def confusion(row, key):
    fig = go.Figure(go.Heatmap(
        z=[[int(row.tn), int(row.fp)], [int(row.fn), int(row.tp)]],
        x=["Négatif prédit", "Positif prédit"], y=["Négatif observé", "Positif observé"],
        texttemplate="%{z}", colorscale=[[0, "#14263c"], [.5, "#245e87"], [1, "#368ac0"]],
        showscale=False, hovertemplate="%{y}<br>%{x}<br>%{z} dépôts<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    draw(fig, key, height=270)


def waterfall(base, margin, groups, key):
    shown = groups.reindex(groups.abs().nlargest(7).index)
    other = float(groups.sum() - shown.sum())
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["absolute", *(["relative"] * (len(shown) + 1)), "total"],
        y=["Marge de référence", *shown.index, "Autres variables", "Marge finale"],
        x=[base, *shown.tolist(), other, margin],
        increasing={"marker": {"color": PALETTE[1]}}, decreasing={"marker": {"color": "#F29492"}},
        totals={"marker": {"color": PALETTE[0]}}, connector={"line": {"color": "#617b95"}},
        hovertemplate="%{y}<br>%{x:.4f} log-odds<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Marge additive en log-odds")
    draw(fig, key, height=430)

