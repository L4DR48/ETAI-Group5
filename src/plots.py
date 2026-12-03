"""Plot style and chart helpers shared by the notebooks (plotly)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from scipy.stats import gaussian_kde

from src.cleaning import TARGET

BLUE, ORANGE, GREY, RED = "#2f6690", "#d9822b", "#9aa5b1", "#c0392b"


def set_style():
    """Plot style used in every chart of the notebooks."""
    pio.templates["eda"] = go.layout.Template(layout=dict(
        font=dict(size=13), title=dict(font=dict(size=17)), height=450,
        margin=dict(t=80, l=60, r=30, b=50), hoverlabel=dict(bgcolor="white"),
        uniformtext=dict(minsize=11, mode="show")))
    pio.templates.default = "plotly_white+eda"


def rate_by_bins(data, column, bins, labels=None, fig=None, row=None, col=None, title=None, xlabel=None):
    """Bar chart of the repeat-purchase rate per bin of `column`, with the row count on each bar.
    Draws into subplot (row, col) of `fig` when given, otherwise shows its own figure."""
    groups = pd.cut(data[column], bins=bins, labels=labels)
    summary = data.groupby(groups, observed=True)[TARGET].agg(["mean", "size"])
    own_figure = fig is None
    fig = go.Figure() if own_figure else fig
    pos = {} if own_figure else dict(row=row, col=col)
    overall = data[TARGET].mean()
    fig.add_bar(x=summary.index.astype(str), y=summary["mean"], marker_color=BLUE, showlegend=False,
                text=[f"n={n}" for n in summary["size"]], textposition="outside",
                hovertemplate="%{x}<br>repeat rate: %{y:.2f}<br>%{text}<extra></extra>", **pos)
    fig.add_hline(y=overall, line_dash="dash", line_color=ORANGE, **pos)
    fig.update_yaxes(range=[0, 1.1], title_text="repeat rate", **pos)
    fig.update_xaxes(title_text=xlabel or column, **pos)
    if own_figure:
        fig.update_layout(title=f"{title or f'Repeat rate by {column}'}<br><sup>dashed line = overall rate ({overall:.2f})</sup>")
        fig.show()
    return summary


def add_density(fig, values, color, name, row=1, col=1, showlegend=True):
    """Smoothed distribution (KDE) of `values` as a filled line in subplot (row, col)."""
    values = values[np.isfinite(values)]
    grid = np.linspace(values.min(), values.max(), 200)
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    fig.add_scatter(x=grid, y=gaussian_kde(values)(grid), mode="lines", fill="tozeroy", name=name,
                    line=dict(color=color, width=2), fillcolor=f"rgba({r},{g},{b},0.3)",
                    legendgroup=name, showlegend=showlegend, row=row, col=col)