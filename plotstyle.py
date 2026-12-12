"""Common Matplotlib style for all figures of the paper."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#2a6fb0", "#d9822b", "#3c9a5f", "#b8433f", "#7b5ea7", "#8c6d31", "#5f6b75"]


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    return plt
