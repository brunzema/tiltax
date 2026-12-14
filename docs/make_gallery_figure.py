"""The class gallery of the README and the docs: one small 2-D panel per supported set or family, with 1000 exact
tiltax draws each in blue (fixed keys, on the CPU) on a tinted square, the set shaded in grey (for the complement, the
region outside the box), faint contours of the untruncated density, and the class name; light and dark versions.

    JAX_PLATFORMS=cpu uv run --group bench python docs/make_gallery_figure.py   # docs/figures/gallery*

Two rows: the sets (box, linear rows, order, polytope, union, outside a box, ellipsoid), for one correlated normal
except the ellipsoid, and the families (Student-t, mixture, heavy-tailed normal scale mixture, skew-normal), each cut by
a box or one-sided bounds that reach into the distribution, beside a note of what every class provides. The contours
are at the density levels exp(-r^2/2) times the maximum, r = 0.75, 1.5, 2.25, 3 (the normal's 0.75 to 3 standard
deviations), so that heavier tails show as wider outer contours.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from matplotlib.patches import Ellipse, Polygon, Rectangle

import benchmarks.plotstyle as ps

LIM = 3.0
LOC = np.array([0.3, -0.2])
COV = np.array([[1.0, 0.6], [0.6, 1.0]])
# The README's two themes, in the colours of the banner (docs/make_brand.py) and of GitHub's light and dark pages
THEMES = {
    "light": dict(page="#ffffff", card="#f6f8fa", line="#d1d9e0",
                  fill="#e3e7ec", edge="#8c959f", contour="#c4cbd3", draw="#0969da",
                  text="#1f2328", muted="#59636e"),
    "dark": dict(page="#0d1117", card="#161b22", line="#30363d",
                 fill="#262c36", edge="#7d8590", contour="#3d444d", draw="#58a6ff",
                 text="#e6edf3", muted="#9198a1"),
}
TH = dict(THEMES["light"])
INF = np.inf

HEXAGON = np.array([[-1.3, -0.5], [0.1, -1.3], [1.5, -0.7], [1.7, 0.6], [0.5, 1.45], [-0.9, 1.0]])
BOX = (np.array([-0.5, 0.0]), np.array([1.5, 2.0]))
UNION_BOX = (np.array([-1.0, -0.8]), np.array([1.2, 1.0]))
LINEAR = dict(A=np.array([[1.0, 1.0], [1.0, -2.0]]), lower=np.array([-0.5, -INF]), upper=np.array([INF, 1.0]))
ELL = dict(loc=np.array([0.6, -0.4]), cov=np.array([[1.0, 0.7], [0.7, 1.2]]), center=np.array([0.2, 0.1]),
           A=np.array([[1.5, -0.6], [-0.6, 1.0]]), radius=1.0)
T = dict(df=2.0, lower=np.array([0.7, -INF]), upper=np.array([INF, 0.4]))  # a quadrant beyond the mean
MIX = dict(weights=np.array([0.35, 0.3, 0.35]), locs=np.array([[-1.3, -1.6], [1.0, -0.4], [2.1, 1.5]]),
           covs=np.array([[[1.0, 0.9], [0.9, 1.0]], [[0.25, -0.12], [-0.12, 0.5]], [[0.4, -0.25], [-0.25, 0.4]]]),
           lower=np.array([-0.5, -1.0]), upper=np.array([2.0, 1.5]))
SLASH = dict(q=2.0, lower=np.array([-1.6, 0.4]), upper=np.array([INF, INF]))  # above the mean, open to the right
SKEW = dict(cov=np.array([[1.0, 0.5], [0.5, 1.0]]), Delta=np.array([[0.95], [0.3]]), gamma=np.zeros(1),
            Gamma=np.eye(1), lower=np.array([-1.0, -1.2]), upper=np.array([1.5, 1.8]))


def quadrilateral(center, angle, across, along, shear=0.0):
    """As in docs/make_union_figure.py: two rows and their bounds of a tilted rectangle or parallelogram."""
    t = np.deg2rad(angle)
    normal = np.array([-np.sin(t), np.cos(t)])
    a = np.stack([normal, np.array([np.cos(t), np.sin(t)]) + shear * normal])
    c = a @ np.asarray(center)
    return a, c - np.array([across, along]), c + np.array([across, along])


QUADS = [quadrilateral((-0.8, -0.3), 10, 0.9, 0.9), quadrilateral((0.3, 0.2), 35, 0.7, 1.1),
         quadrilateral((0.2, -1.0), -15, 0.6, 1.3, shear=0.5)]

# key, tag inside the panel, class label below it
PANELS = [
    ("box", "box", "TruncatedMVN"),
    ("linear", "linear rows", "Linear\nTruncatedMVN"),
    ("order", "$x_0\\leq x_1$", "Order\nTruncatedMVN"),
    ("polytope", "polytope", "Polytope\nTruncatedMVN"),
    ("union", "union", "TruncatedUnion"),
    ("outside", "outside a box", "TruncatedUnion\n.outside"),
    ("ellipsoid", "ellipsoid", "Ellipsoid\nTruncatedMVN"),
    ("t", "Student-$t_2$", "TruncatedMVT"),
    ("mixture", "mixture", "Truncated\nMixture"),
    ("slash", "heavy tails", "TruncatedNormal\nScaleMixture"),
    ("skew", "skew-normal", "UnifiedSkew\nNormal"),
]


# ---------------------------------------------------------------------------------------------------- geometry
def halfspaces(V):
    E = np.roll(V, -1, axis=0) - V
    G = np.c_[E[:, 1], -E[:, 0]]
    return G, np.einsum("ij,ij->i", G, V)


def clip(poly, g, h):
    """Sutherland-Hodgman: the part of a convex polygon with g x <= h."""
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        fp, fq = g @ p - h, g @ q - h
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            out.append(p + (q - p) * fp / (fp - fq))
    return np.array(out)


def region(G, h, lim=1.6 * LIM):
    poly = np.array([[-lim, -lim], [lim, -lim], [lim, lim], [-lim, lim]])
    for g, hh in zip(G, h):
        poly = clip(poly, g, hh)
    return poly


def box_rows(lo, up):
    G, h = [], []
    for k in range(2):
        e = np.eye(2)[k]
        if np.isfinite(up[k]):
            G.append(e), h.append(up[k])
        if np.isfinite(lo[k]):
            G.append(-e), h.append(-lo[k])
    return np.array(G), np.array(h)


def shade(ax, G, h):
    """The set {G x <= h}: shaded, with only its own sides stroked (sides that reach beyond the view are clipped)."""
    poly = region(G, h)
    ax.add_patch(Polygon(poly, facecolor=TH["fill"], edgecolor="none", zorder=0))
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        mid = 0.5 * (p + q)
        if np.min(np.abs(G @ mid - h)) < 1e-9:  # on one of the set's own sides, not on the clipping square
            ax.plot(*np.c_[p, q], color=TH["edge"], lw=0.7, zorder=1, solid_capstyle="butt")


def draw_set(ax, key):
    if key in ("box",):
        shade(ax, *box_rows(*BOX))
    elif key == "linear":
        shade(ax, np.vstack([-LINEAR["A"][0], LINEAR["A"][1]]), np.array([0.5, 1.0]))
    elif key == "order":
        shade(ax, *halfspaces(np.array([[-2.0, -2.0], [1.0, 1.0], [-2.0, 1.0]])))
    elif key == "polytope":
        shade(ax, *halfspaces(HEXAGON))
    elif key == "union":
        for a, lo, up in QUADS:
            corners = np.array([[lo[0], lo[1]], [up[0], lo[1]], [up[0], up[1]], [lo[0], up[1]]]) @ np.linalg.inv(a).T
            ax.add_patch(Polygon(corners, facecolor=TH["fill"], edgecolor="none", zorder=0))
        for a, lo, up in QUADS:
            corners = np.array([[lo[0], lo[1]], [up[0], lo[1]], [up[0], up[1]], [lo[0], up[1]]]) @ np.linalg.inv(a).T
            ax.add_patch(Polygon(corners, facecolor="none", edgecolor=TH["edge"], lw=0.6, zorder=1))
    elif key == "outside":
        ax.add_patch(Rectangle((-LIM, -LIM), 2 * LIM, 2 * LIM, facecolor=TH["fill"], edgecolor="none", zorder=0))
        lo, up = UNION_BOX
        ax.add_patch(Rectangle(lo, *(up - lo), facecolor=TH["card"], edgecolor=TH["edge"], lw=0.6, zorder=0.5))
    elif key == "ellipsoid":
        lam, V = np.linalg.eigh(ELL["A"])
        w, hgt = 2 * ELL["radius"] / np.sqrt(lam)
        angle = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
        ax.add_patch(Ellipse(ELL["center"], w, hgt, angle=angle, facecolor=TH["fill"], edgecolor=TH["edge"], lw=0.6,
                             zorder=0))
    elif key == "t":
        shade(ax, *box_rows(T["lower"], T["upper"]))
    elif key == "mixture":
        shade(ax, *box_rows(MIX["lower"], MIX["upper"]))
    elif key == "slash":
        shade(ax, *box_rows(SLASH["lower"], SLASH["upper"]))
    elif key == "skew":
        shade(ax, *box_rows(SKEW["lower"], SKEW["upper"]))


# ---------------------------------------------------------------------------------------------------- densities
def grid(k=160):
    g = np.linspace(-LIM, LIM, k)
    return np.stack(np.meshgrid(g, g), -1)


def density(key, g):
    """The untruncated density of panel `key` on the grid g (..., 2)."""
    if key == "ellipsoid":
        return sps.multivariate_normal(ELL["loc"], ELL["cov"]).pdf(g)
    if key == "t":
        return sps.multivariate_t(LOC, COV, df=T["df"]).pdf(g)
    if key == "mixture":
        parts = zip(MIX["weights"], MIX["locs"], MIX["covs"])
        return sum(w * sps.multivariate_normal(m, c).pdf(g) for w, m, c in parts)
    if key == "slash":  # X = LOC + Z / S, S = U^(1/q): the density integrates N(LOC, COV / s^2) over f_S(s) = q s^(q-1)
        s = np.linspace(1e-3, 1.0, 400)
        q = SLASH["q"]
        vals = np.stack([sps.multivariate_normal(LOC, COV / si**2).pdf(g) * q * si ** (q - 1) for si in s])
        return np.trapezoid(vals, s, axis=0)
    if key == "skew":  # SUN_{2,1} with unit variances, gamma = 0, Gamma = 1: 2 phi(x - LOC; cov) Phi(a^T (x - LOC))
        cov, delta = SKEW["cov"], SKEW["Delta"][:, 0]
        ci = np.linalg.solve(cov, delta)
        a = ci / np.sqrt(1.0 - delta @ ci)
        return 2.0 * sps.multivariate_normal(LOC, cov).pdf(g) * sps.norm.cdf((g - LOC) @ a)
    return sps.multivariate_normal(LOC, COV).pdf(g)


def contours(ax, key):
    g = grid()
    f = density(key, g)
    levels = f.max() * np.exp(-0.5 * np.array([3.0, 2.25, 1.5, 0.75]) ** 2)
    ax.contour(g[..., 0], g[..., 1], f, levels=levels, colors=TH["contour"], linewidths=0.35, zorder=1.5)


# ---------------------------------------------------------------------------------------------------- draws
def compute():
    import jax

    from tiltax import (
        EllipsoidTruncatedMVN,
        LinearTruncatedMVN,
        OrderTruncatedMVN,
        PolytopeTruncatedMVN,
        TruncatedMixture,
        TruncatedMVN,
        TruncatedMVT,
        TruncatedNormalScaleMixture,
        TruncatedUnion,
        UnifiedSkewNormal,
    )

    G, h = halfspaces(HEXAGON)
    A, lows, highs = map(np.stack, zip(*QUADS))
    make = {
        "box": lambda: TruncatedMVN.create(LOC, COV, *BOX),
        "linear": lambda: LinearTruncatedMVN.create(LOC, COV, LINEAR["A"], LINEAR["lower"], LINEAR["upper"]),
        "order": lambda: OrderTruncatedMVN.create(LOC, COV, [[0, 1]], -2.0, 1.0),
        "polytope": lambda: PolytopeTruncatedMVN.create(LOC, COV, G, np.full(len(h), -INF), h),
        "union": lambda: TruncatedUnion.create(LOC, COV, lows, highs, A=A),
        "outside": lambda: TruncatedUnion.outside(LOC, COV, *UNION_BOX),
        "ellipsoid": lambda: EllipsoidTruncatedMVN.create(ELL["loc"], ELL["cov"], ELL["center"], ELL["radius"],
                                                          A=ELL["A"]),
        "t": lambda: TruncatedMVT.create(LOC, COV, T["lower"], T["upper"], df=T["df"]),
        "mixture": lambda: TruncatedMixture.create(MIX["weights"], MIX["locs"], MIX["covs"], MIX["lower"],
                                                   MIX["upper"]),
        "slash": lambda: TruncatedNormalScaleMixture.create(LOC, COV, SLASH["lower"], SLASH["upper"], mixing="slash",
                                                            q=SLASH["q"]),
        "skew": lambda: UnifiedSkewNormal.create(LOC, SKEW["cov"], SKEW["Delta"], SKEW["gamma"], SKEW["Gamma"],
                                                 lower=SKEW["lower"], upper=SKEW["upper"]),
    }
    out = {}
    for k, (key, _, _) in enumerate(PANELS):
        x = np.asarray(make[key]().sample(jax.random.key(k), 1000))
        assert np.isfinite(x).all(), key
        out[key] = x
    return out


# ---------------------------------------------------------------------------------------------------- drawing
TAGS = {"order": "order  x\u2080 \u2264 x\u2081", "t": "Student-t\u2082"}


def panel(fig, rect, key, x):
    """One panel: the set and its draws on a tinted square with rounded corners, the set's name above it and the class
    below."""
    from matplotlib.patches import FancyBboxPatch

    _, tag, cls = next(p for p in PANELS if p[0] == key)
    l, b, w, h = rect
    side = min(0.84 * w, 0.70 * h * fig.get_figheight() / fig.get_figwidth())
    height = side * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes([l + (w - side) / 2, b + 0.16 * h, side, height])
    fig.patches.append(FancyBboxPatch((l + (w - side) / 2, b + 0.16 * h), side, height, zorder=-10,
                                      boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure,
                                      facecolor=TH["card"], edgecolor="none"))
    ax.patch.set_alpha(0.0)
    draw_set(ax, key)
    contours(ax, key)
    ax.scatter(x[:, 0], x[:, 1], s=1.3, color=TH["draw"], alpha=0.75, linewidths=0, rasterized=True, zorder=2)
    ax.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), aspect="equal", xticks=[], yticks=[])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(l + w / 2, b + h - 0.055 * h, TAGS.get(key, tag.replace("$", "")), ha="center", va="top", fontsize=10.5,
             color=TH["text"], family="sans-serif")
    fig.text(l + w / 2, b + 0.07 * h, cls.replace("\n", ""), ha="center", va="center", fontsize=7.0,
             color=TH["muted"], family="monospace")


def render(xs, theme):
    TH.update(THEMES[theme])
    ps.apply()
    plt.rcParams.update({"font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    keys, rows, height = [p[0] for p in PANELS], 2, 4.2
    fig = plt.figure(figsize=(10.0, height), facecolor=TH["page"])
    cols, gap = 6, 0.012
    vgap = gap * 10 / height
    w = (1 - (cols + 1) * gap) / cols
    h = (1 - (rows + 1) * vgap) / rows
    for k, key in enumerate(keys):
        row, col = divmod(k, cols)
        offset = (w + gap) / 2 if row == 1 else 0.0  # the second row of five, centered
        panel(fig, (gap + col * (w + gap) + offset, vgap + (rows - 1 - row) * (h + vgap), w, h), key, xs[key])
    out = ROOT / "docs" / "figures" / ("gallery" if theme == "light" else "gallery_dark")
    fig.savefig(out.with_suffix(".png"), dpi=180, facecolor=TH["page"])
    if theme == "light":
        fig.savefig(out.with_suffix(".pdf"), dpi=300, facecolor=TH["page"])
    plt.close(fig)
    print("wrote", out.with_suffix(".png"))


def main():
    xs = compute()
    for theme in THEMES:
        render(xs, theme)


if __name__ == "__main__":
    main()
