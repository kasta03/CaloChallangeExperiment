"""AGH colours and matplotlib settings for the figures."""

import matplotlib.pyplot as plt

RED = "#A71930"
GREEN = "#00693C"
LIGHT_GREEN = "#3C9A68"
PURPLE = "#7A3A9E"
RUST = "#C8622A"
GREY = "#77787B"
NEUTRAL = "#D3D4D6"
BLACK = "#1E1E1E"
INK_SOFT = "#4A4A4C"
GRID = "#E6E6E7"


def apply():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "axes.titlecolor": BLACK,
            "axes.edgecolor": GREY,
            "axes.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "savefig.dpi": 200,
        }
    )
