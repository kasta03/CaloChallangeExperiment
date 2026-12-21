"""AGH colours and common matplotlib settings for the report and notes figures.

AGH visual identity: red RGB(167, 25, 48), green RGB(0, 105, 60), black RGB(30, 30, 30) and
grey RGB(119, 120, 123). AGH red and AGH green have the same lightness, so a reader with a
red-green colour deficiency cannot tell them apart; the categorical order therefore puts a
lighter AGH green next to the red. The order was checked with a colour-vision simulation
(protanopia, deuteranopia): neighbouring colours stay distinguishable.
"""

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

RED = "#A71930"  # AGH red
GREEN = "#00693C"  # AGH green
BLACK = "#1E1E1E"  # AGH black
GREY = "#77787B"  # AGH grey
LIGHT_GREEN = "#3C9A68"  # lighter AGH green
PINK = "#D86C82"  # lighter AGH red
PURPLE = "#7A3A9E"  # purple of the AGH research-university mark, lightened
RUST = "#C8622A"

# Fixed order of the series colours; a figure with n series uses the first n.
CATEGORICAL = [RED, LIGHT_GREEN, GREEN, PINK, PURPLE, RUST]

REFERENCE = (
    "#B5B6B8"  # reference lines: ideal scaling, target value, curriculum switches
)
NEUTRAL = "#D3D4D6"  # neutral area, e.g. "no action"
INK_SOFT = "#4A4A4C"  # tick labels, error bars
GRID = "#E6E6E7"

# One-hue ramps for heatmaps (light = low, dark = high).
GREENS = LinearSegmentedColormap.from_list(
    "agh_greens", ["#F3F8F5", "#9CCBB0", LIGHT_GREEN, GREEN, "#003B22"]
)
REDS = LinearSegmentedColormap.from_list(
    "agh_reds", ["#FBF2F3", "#EBAAB5", PINK, RED, "#5C0D1A"]
)


def apply(font_size: float = 9) -> None:
    """Serif font as in the report text, AGH colours, recessive axes and grid."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": font_size,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "axes.titlecolor": BLACK,
            "axes.edgecolor": GREY,
            "axes.linewidth": 0.8,
            "axes.axisbelow": True,  # grid behind bars and areas
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": cycler(color=CATEGORICAL),
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "savefig.dpi": 200,
        }
    )
