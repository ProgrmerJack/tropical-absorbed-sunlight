"""Style of the figures, and the plotted numbers of every panel as a table."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .paths import FIGURES, RESULTS

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#6f6e69", "#e4e3df", "#ffffff"
BLUE, GREEN, ORANGE, GREY = "#2a78d6", "#1baf7a", "#eb6834", "#8a8983"
DASHED = (0, (4, 2))
MINUS = "\u2212"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def title(axis, text, x=0.0, pad=8, size=9.5):
    axis.set_title(text, loc="left", fontsize=size, color=INK, weight="bold", pad=pad, x=x)


def grid(axis, which="both"):
    axis.grid(axis=which, color=GRID, lw=0.7)
    axis.set_axisbelow(True)


def shade(axis, first, last, color=GRID, alpha=0.45):
    """Pale band behind the years since 2019."""
    axis.axvspan(first, last, color=color, alpha=alpha, lw=0, zorder=0)


def signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", MINUS)


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for kind in ("png", "pdf"):
        figure.savefig(FIGURES / f"{name}.{kind}", dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)
    print(f"  figures/{name}.png, .pdf")


def store_panel(panel, table, digits=4):
    """The plotted numbers of a panel, results/figure_data/<panel>.csv; units stand in the names of the
    columns.
    """
    folder = RESULTS / "figure_data"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).round(digits).to_csv(folder / f"{panel}.csv", index=False)
