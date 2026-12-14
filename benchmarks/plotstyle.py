"""One figure style for the report (docs/report/tiltax.tex: one column, 11 pt, text width 6.5 in) and the README.

The design is that of the polytope and order figures (docs/make_polytope_figure.py, docs/make_order_figure.py):
multi-panel strips at the full text width with "(a) ..." labels inside the axes instead of titles, thin spines, light
major grids, modest markers, small legends inside the panels and annotations placed at the data. Figures are drawn at
the size at which the report includes them, so that their text reads like its footnote size (9 pt labels, 8 pt ticks).
Colors are matplotlib's tab10; the method's variants share one hue family, baselines get distinct hues. Fonts are
Times-like (STIX).
"""

import math
import os

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

TEXT = 6.5  # text width of the report (inches): full-width figures
PAGE = TEXT  # full width (the name of the former IEEE double column, kept for the scripts that import it)
COLUMN = 3.4  # a small figure next to nothing, about half the text width (formerly the IEEE single column)
HEIGHT = 2.2  # a one-row strip

FONT = 9  # axis labels: \footnotesize of the 11 pt text
TICK = 8
LEGEND = 7.5
PANEL = 8.5  # the "(a) ..." labels inside the axes
NOTE = 7  # annotations at the data, legends in busy panels
DENSE = 6.5  # legends with many long entries in a crowded panel

TAB10 = plt.get_cmap("tab10").colors


def lighten(color, amount):
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def darken(color, amount):
    r, g, b = mcolors.to_rgb(color)
    return (r * (1 - amount), g * (1 - amount), b * (1 - amount))


# (method, dtype) -> (color, marker, label). tiltax variants share the blue family (CPU: green); baselines differ.
SERIES = {
    ("tiltax-gpu", "float32"): (TAB10[0], "o", "tiltax GPU, float32 (ours)"),
    ("tiltax-gpu-warp", "float32"): (TAB10[9], ">", "tiltax GPU + Warp, float32 (ours)"),
    ("tiltax-gpu", "float64"): (lighten(TAB10[0], 0.45), "X", "tiltax GPU, float64 (ours)"),
    ("tiltax-cpu", "float32"): (TAB10[2], "o", "tiltax CPU, float32 (ours)"),
    ("tiltax-cpu", "float64"): (lighten(TAB10[2], 0.45), "X", "tiltax CPU, float64 (ours)"),
    ("original", "float64"): (TAB10[1], "s", "NumPy truncated-mvn-sampler (CPU)"),
    ("scipy-genz", None): (TAB10[6], "D", "SciPy / Genz (CPU)"),
    ("botorch-liness-float32", None): (TAB10[4], "^", "BoTorch LinESS, float32 (GPU)"),
    ("botorch-liness-float64", None): (lighten(TAB10[4], 0.45), "v", "BoTorch LinESS, float64 (GPU)"),
    ("botorch-mvnxpb", None): (TAB10[4], "*", "BoTorch MVNXPB (GPU)"),
    ("gibbs", None): (TAB10[4], "v", "Gibbs (GPU)"),
    # Baselines from benchmarks/baselines/orthant.py (R via Rscript, Python/JAX MCMC), all CPU unless stated.
    ("r-truncatednormal", "float64"): (TAB10[5], "h", "R TruncatedNormal (Botev, CPU)"),
    ("r-truncatednormal", None): (TAB10[5], "h", "R TruncatedNormal (Botev, CPU)"),
    ("r-mvtnorm-genzbretz", None): (TAB10[8], "d", "R mvtnorm / Genz-Bretz (CPU)"),
    ("r-tmvtnorm-gibbs", None): (TAB10[8], "<", "R tmvtnorm Gibbs (CPU)"),
    ("r-tmvtnorm-rejection", "float64"): (lighten(TAB10[8], 0.4), "<", "R tmvtnorm rejection (CPU)"),
    ("tmg-hmc", None): (lighten(TAB10[3], 0.45), "*", "exact HMC, tmg-hmc (CPU)"),
    ("r-tmg", None): (TAB10[3], "p", "R tmg, exact HMC (CPU)"),
    ("r-hdtg-harmonic", None): (darken(TAB10[3], 0.35), "H", "R hdtg, harmonic HMC (CPU)"),
    ("r-hdtg-zigzag", None): (lighten(TAB10[3], 0.25), "X", "R hdtg, zig-zag HMC (CPU)"),
    ("blackjax-ess", None): (lighten(TAB10[4], 0.3), "^", "BlackJAX elliptical slice (GPU)"),
    ("blackjax-ess-float32", None): (darken(TAB10[4], 0.3), "<", "BlackJAX elliptical slice, float32 (GPU)"),
    ("blackjax-ess-float64", None): (lighten(darken(TAB10[4], 0.3), 0.45), ">",
                                     "BlackJAX elliptical slice, float64 (GPU)"),
    ("r-truncatednormal-qmc", None): (TAB10[5], "h", "R TruncatedNormal QMC (Botev, CPU)"),
    ("r-mvtnorm-lpmvnorm", None): (lighten(TAB10[8], 0.45), "<", "R mvtnorm lpmvnorm, MC (CPU)"),
    ("r-tlrmvnmvt-tlrqmc", None): (darken(TAB10[6], 0.3), "P", "R tlrmvnmvt TLR-QMC (CPU)"),
    ("r-tlrmvnmvt-genz", None): (lighten(TAB10[6], 0.4), "P", "R tlrmvnmvt Genz (CPU)"),
    ("r-vecctmvn-pmvn", None): (darken(TAB10[8], 0.35), "8", "R VeccTMVN, approximate (CPU)"),
    ("r-vecctmvn", "float64"): (darken(TAB10[8], 0.35), "8", "R VeccTMVN, approximate (CPU)"),
    ("julia-truncatedmvn", "float64"): (TAB10[3], "8", "Julia TruncatedMVN.jl (CPU)"),
    ("monte-carlo", None): (TAB10[5], "x", "Monte Carlo"),
}
COLORS = {"tiltax-gpu": TAB10[0], "tiltax-gpu-warp": TAB10[9], "tiltax-cpu": TAB10[2], "original": TAB10[1],
          "scipy-genz": TAB10[6], "gibbs": TAB10[4], "monte-carlo": TAB10[5], "reference": TAB10[7]}

# Markers of equal visual weight: stars and crosses look smaller than circles of the same size.
MARKER_SCALE = {"*": 1.45, "x": 1.05, "+": 1.15, "X": 1.1, "P": 1.1, "d": 1.05, "D": 0.85, "s": 0.9, "^": 1.05,
                "v": 1.05, "<": 1.05, ">": 1.05, "h": 1.05, "H": 1.05, "8": 1.0, "p": 1.05}
MARKERSIZE = 3.6


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        # STIXGeneral has a bold face
        "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT,
        "axes.titlesize": FONT,
        "axes.titleweight": "normal",
        "axes.labelsize": FONT,
        "axes.labelpad": 2.5,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND,
        "legend.title_fontsize": LEGEND,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.25,
        "legend.borderaxespad": 0.35,
        "legend.borderpad": 0.25,
        "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.grid.which": "major",
        "grid.linewidth": 0.4,
        "grid.color": "0.87",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.3,
        "lines.markersize": MARKERSIZE,
        "lines.markeredgewidth": 0.5,
        "patch.linewidth": 0.5,
        "errorbar.capsize": 1.5,
        "hatch.linewidth": 0.6,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def marker_size(marker, size=MARKERSIZE):
    return size * MARKER_SCALE.get(marker, 1.0)


def style(method, dtype=None, size=MARKERSIZE):
    """Line and marker of a series: modest filled markers with a thin, slightly darker edge."""
    color, marker, _ = SERIES[(method, dtype)]
    return dict(color=color, marker=marker, markersize=marker_size(marker, size), markerfacecolor=color,
                markeredgecolor=darken(color, 0.25), markeredgewidth=0.5)


def label(method, dtype=None):
    return SERIES[(method, dtype)][2]


CORNERS = {"upper left": (0.03, 0.97, "left", "top"), "upper right": (0.97, 0.97, "right", "top"),
           "lower left": (0.03, 0.03, "left", "bottom"), "lower right": (0.97, 0.03, "right", "bottom"),
           "upper center": (0.5, 0.97, "center", "top"), "lower center": (0.5, 0.03, "center", "bottom")}


def panel(ax, text, loc="upper left", box=True, fontsize=PANEL, xy=None, **kw):
    """The "(a) ..." label of a panel, inside the axes (instead of a title); `xy` overrides the corner's position."""
    x, y, ha, va = CORNERS[loc]
    if xy is not None:
        x, y = xy
    bbox = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85) if box else None
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, zorder=10, bbox=bbox, **kw)


def legend(ax, *args, box=False, **kw):
    """A small legend inside the axes; `box` puts a translucent white background behind it (over data)."""
    if box:
        kw = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85) | kw
    return ax.legend(*args, **kw)


def reference_line(ax, y, text):
    """Dashed gray horizontal reference (e.g. the original implementation), labeled in the legend."""
    ax.axhline(y, color="0.45", lw=0.9, ls=(0, (4, 2)), label=text)


def fit_width(fig, width, steps=3):
    """Widens a figure until its saved, cropped (bbox "tight") width is `width` inches. Axes positions are figure
    fractions, so the axes grow with the figure while the text keeps its size; figures are only widened, because
    shrinking cannot help when a legend or a label is what makes them too wide."""
    pad = 2 * mpl.rcParams["savefig.pad_inches"]
    shown = [leg for leg in fig.legends if leg.get_visible()]
    for leg in shown:  # a legend row above the panels does not grow with the figure: measure the panels only
        leg.set_visible(False)
    for _ in range(steps):
        cropped = fig.get_tightbbox(fig.canvas.get_renderer()).width + pad
        if cropped >= width - 0.01:
            break
        fig.set_size_inches(fig.get_figwidth() * width / cropped, fig.get_figheight())
    for leg in shown:
        leg.set_visible(True)


MINOR = os.environ.get("TILTAX_MINOR", "grid")  # "grid": minor ticks and a faint minor grid on log axes; "ticks"; ""


def log_minor_ticks(fig, grid=False):
    """Minor ticks at 2..9 times every power of ten on all log-scaled axes (matplotlib drops them on axes that span
    many decades), and optionally a faint grid at them."""
    for ax in fig.axes:
        for axis, scale, lim in ((ax.xaxis, ax.get_xscale(), ax.get_xlim()),
                                 (ax.yaxis, ax.get_yscale(), ax.get_ylim())):
            # beyond about a dozen decades minor ticks every decade would hatch the panel: keep the major ones only
            if scale == "log" and math.log10(max(lim) / max(min(lim), 1e-300)) <= 12:
                axis.set_minor_locator(mticker.LogLocator(base=10, subs=range(2, 10), numticks=100))
                axis.set_minor_formatter(mticker.NullFormatter())
            elif scale == "log":
                axis.set_minor_locator(mticker.NullLocator())
        if grid:
            ax.grid(True, which="minor", color="0.94", linewidth=0.3)


def save(fig, path, width=None):
    """PDF and PNG; a figure drawn at the text width (or `width`) is first widened to exactly that width once cropped,
    so that the report includes it at its natural size."""
    if MINOR:
        log_minor_ticks(fig, grid=MINOR == "grid")
    if width is None and abs(fig.get_figwidth() - TEXT) < 1e-6:
        width = TEXT
    if width is not None:
        fit_width(fig, width)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(f"wrote {path.with_suffix('.pdf')}")
