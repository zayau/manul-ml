"""Maps of winter herd loss by soum, one map per winter."""

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from manul_ml.labels import DZUD_LOSS

# Loss classes: below the dzud threshold in grey, then darker blue for more
# loss. One hue going darker reads as "more loss" without a key.
EDGES = [-np.inf, DZUD_LOSS, 0.25, 0.40, np.inf]
CLASSES = [
    (f"under {DZUD_LOSS:.0%}", "#d9d9d9"),
    (f"{DZUD_LOSS:.0%}-25%", "#9ecae1"),
    ("25-40%", "#4292c6"),
    ("40% or more", "#08519c"),
]
UNKNOWN = {"color": "white", "edgecolor": "#969696", "hatch": "////", "lw": 0.3}


def loss_colours(loss: pd.Series) -> pd.Series:
    """The fill colour of each loss class. NaN stays NaN."""
    classes = pd.cut(loss, EDGES, labels=False, right=False)
    return classes.map(dict(enumerate(colour for _, colour in CLASSES)))


def dzud_map(
    losses: pd.DataFrame,
    soums: gpd.GeoDataFrame,
    winters: Sequence[int],
    credit: str = "",
) -> Figure:
    """One map per winter, side by side, soums coloured by herd loss.

    ``losses`` is the output of ``winter_losses``, ``soums`` the outlines
    from ``soums.geoparquet``. Soums with no known loss are white and hatched,
    so "unknown" never looks like "no dzud". ``credit``, if given, is printed
    small in the bottom right corner of the last map.
    """
    # A bare Figure, not pyplot: no global state and no window, so it is safe
    # in tests and CI. The caller saves it.
    fig = Figure(figsize=(7 * len(winters), 4.8), layout="constrained")
    axes = fig.subplots(1, len(winters), squeeze=False)[0]

    for ax, winter in zip(axes, winters):
        rows = losses.loc[
            losses["winter"] == winter, ["asid", "loss", "dzud", "end_source"]
        ]
        shown = soums.merge(rows, on="asid", how="left")
        known = shown["loss"].notna()
        colours = loss_colours(shown["loss"])

        shown[known].plot(ax=ax, color=colours[known], edgecolor="white", lw=0.3)
        if (~known).any():
            shown[~known].plot(ax=ax, **UNKNOWN)

        # Count the label itself, so the title always matches the dzud column.
        # sum() skips NA, the soums we can't label.
        hit = int(shown["dzud"].sum())
        season = f"{winter - 1}-{winter % 100:02d}"  # 2010 is winter 2009-10
        title = f"Winter {season}: {hit} of {int(known.sum())} soums lost {DZUD_LOSS:.0%} or more"
        if (shown["end_source"] == "june_survey").any():
            title += "\n(December estimated from the June survey)"
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()

    if credit:
        last = axes[-1]
        # transAxes: (1, 0) is the bottom right corner of the last map.
        note = last.text(
            1,
            0,
            credit,
            transform=last.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#636363",
        )
        # Leave the text out of the layout. Counted in it, it pushes the key
        # down or shrinks the maps to make room.
        note.set_in_layout(False)

    handles = [Patch(facecolor=c, edgecolor="white", label=l) for l, c in CLASSES]
    handles.append(
        Patch(facecolor="white", edgecolor="#969696", hatch="////", label="unknown")
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        title="Share of the herd lost over the winter, in sheep units",
    )
    return fig
