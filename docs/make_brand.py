"""The tiltax banner, icon and social preview: a correlated normal in halftone, truncated to a box.

The mark is the normal N(0, COV), tilted, as a grid of dots sized by its density. A box, lower <= X <= upper, out
along the long axis, cuts out part of it (`TruncatedMVN`): there the dots turn blue, sized by exact draws of the
normal truncated to the box (binned per dot). Renormalized, the truncated distribution outgrows the rest and piles up
against the side of the box nearest the mean. In the banner the draws come in: the blue dots grow from nothing as
60 000 exact draws accumulate in eight rounds (noisy at first, then settling on the truncated density), hold, and
empty again; renderers without SMIL show all draws.

Writes, next to this script:

banner.svg, banner_light.svg    the mark beside the dot-matrix name, 1260 x 396, for dark and light themes
banner_compact{,_light}.svg     the same without its card, cropped to the drawing (the README's header)
icon.svg                        the mark on the dark tile, 512 px
icon-small.svg                  the drawing for 32 and 16 px (the docs header logo): pixel dots shaded by colour
icon-<px>.png                   16 to 512 px (with rsvg-convert)
social_preview.png              1280 x 640, the dark banner's drawing centered (GitHub's size; uploaded by hand)

    JAX_PLATFORMS=cpu uv run python docs/make_brand.py
"""

import shutil
import subprocess
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
from tiltax import TruncatedMVN

HERE = Path(__file__).parent
THEMES = {
    "dark": dict(bg="#0d1117", border="#30363d", gray="#545d68", line="#e6edf3", name="#e6edf3", off="#30363d",
                 amber=["#0c3a73", "#1660c2", "#2f81f7", "#58a6ff", "#a5ccff"]),  # the accent, dim to bright
    "light": dict(bg="#ffffff", border="#d0d7de", gray="#b6bec7", line="#24292f", name="#24292f", off="#d8dee4",
                  amber=["#cfe2fb", "#8cbcf5", "#3d8bef", "#0969da", "#0a4fa8"]),
}

# --- the normal, the grid and the box, in data units (y up) -----------------------------------------------------------
TILT = np.deg2rad(40)
_R = np.array([[np.cos(TILT), -np.sin(TILT)], [np.sin(TILT), np.cos(TILT)]])
COV = _R @ np.diag([1.0, 0.55]) ** 2 @ _R.T
EXTENT, PITCH = 2.9, 0.26                               # the grid's Mahalanobis radius, its pitch
CENTER, HALF = _R @ [1.3, 0.0], np.array([0.85, 0.65])  # the box: its center and half its sides
N, ROUNDS = 60_000, 8                                   # draws, and the rounds they come in
COMPACT_VIEW = "38 8 1190 380"  # x, y, width, height of the compact banner's crop
ICON_CENTER, ICON_SCALE, ICON_SCALE_SMALL = np.array([0.45, 0.4]), 84.0, 6.6  # tile center (data), px per unit


def inside(p):
    return np.all(np.abs(p - CENTER) <= HALF, axis=-1)


def grid():
    """Cells of the square grid within Mahalanobis radius EXTENT, and the density there (1 at the mean)."""
    g = PITCH * np.arange(-15, 16)
    cells = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    m2 = np.einsum("ni,ij,nj->n", cells, np.linalg.inv(COV), cells)
    keep = m2 < EXTENT ** 2
    return cells[keep], np.exp(-0.5 * m2[keep])


def truncated(cells, pitch=PITCH, n=N, rounds=1, seed=0):
    """Per cell, the draws so far after each of `rounds` equal rounds of n exact draws in all, each counted at the
    nearest cell in the box, as a density: after the last round, the truncated density (in units of the untruncated
    density at the mean); before it, the same fraction of it as of the draws. Shape (rounds, cells)."""
    x = np.asarray(TruncatedMVN.create(np.zeros(2), COV, CENTER - HALF, CENTER + HALF).sample(jax.random.key(seed), n))
    kept = np.flatnonzero(inside(cells))
    nearest = kept[np.argmin(np.linalg.norm(x[:, None] - cells[kept][None], axis=-1), axis=1)]
    peak = 1 / (2 * np.pi * np.sqrt(np.linalg.det(COV)))
    return np.array([np.bincount(nearest[: n * (r + 1) // rounds], minlength=len(cells)) for r in range(rounds)]) / (
        n * pitch ** 2 * peak)


class Frame:
    """Data units to pixels around the center c, `scale` pixels per unit."""

    def __init__(self, c, scale):
        self.c, self.scale = np.asarray(c, float), scale

    def __call__(self, p):
        p = np.asarray(p, float)
        return self.c + self.scale * np.stack([p[..., 0], -p[..., 1]], -1)


def dots(points, radii, color):
    """Round dots as zero-length strokes with round caps, one path per radius."""
    out = []
    for r in np.unique(radii):
        d = "".join(f"M{x:.1f} {y:.1f}h0" for x, y in points[radii == r])
        out.append(f'<path d="{d}" stroke="{color}" stroke-width="{2 * r:g}" stroke-linecap="round"/>')
    return "".join(out)


def outline(frame, th, width):
    x0, y0 = frame(CENTER + [-HALF[0], HALF[1]])
    return (f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{2 * HALF[0] * frame.scale:.2f}" '
            f'height="{2 * HALF[1] * frame.scale:.2f}" fill="none" stroke="{th["line"]}" stroke-width="{width:g}" '
            'stroke-linejoin="round" opacity=".9"/>')


# the banner's timeline (seconds): the rounds come in, hold, the dots empty, a pause
START, FILL, HOLD, EMPTY, PAUSE = 0.4, 3.2, 6.0, 0.8, 0.6
T = START + FILL + HOLD + EMPTY + PAUSE


def mark(frame, th, values, dens, cells, vmax, width=3.0, animated=False):
    """Gray dots of the density, blue dots of the truncated density, the box. `values` (rounds, cells): the draws so
    far as in `truncated`; the last round is drawn, and with `animated`, the rounds come in over FILL s."""
    r_max = 0.46 * PITCH * frame.scale
    q = frame(cells)
    radius = lambda v: np.round(r_max * np.sqrt(np.minimum(v / vmax, 1)), 1)
    out = [dots(q, np.maximum(radius(dens), 0.6), th["gray"])]  # the density, under everything
    shades = th["amber"]
    tone = lambda v: shades[min(len(shades) - 1, int(len(shades) * (v / vmax) ** 0.7))]
    times = [0, START] + [START + FILL * (r + 1) / len(values) for r in range(len(values))]
    times += [START + FILL + HOLD, START + FILL + HOLD + EMPTY, T]
    key_times = ";".join(f"{t / T:.4f}" for t in times)
    for i in np.flatnonzero(values[-1] > 0):
        r = radius(values[-1, i])
        head = f'<circle cx="{q[i, 0]:.1f}" cy="{q[i, 1]:.1f}" r="{r:g}" fill="{tone(values[-1, i])}"'
        if not animated:
            out.append(head + "/>")
            continue
        rs = ";".join(f"{v:g}" for v in [0, 0, *radius(values[:, i]), r, 0, 0])
        out.append(f'{head}><animate attributeName="r" values="{rs}" keyTimes="{key_times}" dur="{T:g}s" '
                   'repeatCount="indefinite"/></circle>')
    out.append(outline(frame, th, width))
    return "".join(out)


# --- the banner -------------------------------------------------------------------------------------------------------
W, H = 1260, 396
WORDMARK = {  # 7-row pixel font, lowercase
    "t": [".#..", ".#..", "####", ".#..", ".#..", ".#..", "..##"],
    "i": [".#.", "...", "##.", ".#.", ".#.", ".#.", "###"],
    "l": ["##.", ".#.", ".#.", ".#.", ".#.", ".#.", "###"],
    "a": [".....", ".....", ".###.", "....#", ".####", "#...#", ".####"],
    "x": [".....", ".....", "#...#", ".#.#.", "..#..", ".#.#.", "#...#"],
}


def wordmark(x0, yc, pitch, th):
    lit, off = [], []
    x = x0
    for ch in "tiltax":
        g = WORDMARK[ch]
        for r, line in enumerate(g):
            for c, pix in enumerate(line):
                (lit if pix == "#" else off).append((x + pitch * c, yc + pitch * (r - 3)))
        x += pitch * (len(g[0]) + 1)
    lit, off = np.array(lit), np.array(off)
    return (dots(off, np.full(len(off), 0.08 * pitch), th["off"]) +
            dots(lit, np.full(len(lit), 0.46 * pitch), th["name"]))


def banner_body(values, dens, cells, vmax, th, framed=True):
    tile = (f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="{th["bg"]}" stroke="{th["border"]}" '
            'stroke-width="2"/>') if framed else ""
    return "\n".join([tile, mark(Frame((278, H / 2), 70.0), th, values, dens, cells, vmax, width=3, animated=True),
                      wordmark(526, H / 2, 22, th)])


def banner(values, dens, cells, vmax, th):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">',
        '<title id="t">tiltax</title>',
        f'<desc id="d">A correlated normal distribution as a grid of dots sized by its density, with a box; inside the '
        f'box blue dots grow as {N} exact draws of the distribution truncated to it come in, round by round. Beside '
        'it, the name tiltax in dot-matrix letters.</desc>',
        banner_body(values, dens, cells, vmax, th), "</svg>"]) + "\n"


def banner_compact(values, dens, cells, vmax, th):
    """The banner without its card, cropped to the drawing: the README's header, shown small."""
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{COMPACT_VIEW}" role="img" aria-labelledby="t">',
        '<title id="t">tiltax</title>', banner_body(values, dens, cells, vmax, th, framed=False), "</svg>"]) + "\n"


def social_preview(values, dens, cells, vmax):
    th = THEMES["dark"]
    x, y = (1280 - W) / 2, (640 - H) / 2
    return "\n".join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640">',
        f'<rect width="1280" height="640" fill="{th["bg"]}"/>',
        f'<svg x="{x:g}" y="{y:g}" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        banner_body(values, dens, cells, vmax, th, framed=False), "</svg>", "</svg>"]) + "\n"


# --- the icon ---------------------------------------------------------------------------------------------------------
def tile(size, th):
    k = size / 512
    return (f'<rect x="{2 * k:g}" y="{2 * k:g}" width="{size - 4 * k:g}" height="{size - 4 * k:g}" rx="{108 * k:g}" '
            f'fill="{th["bg"]}" stroke="{th["border"]}" stroke-width="{4 * k:g}"/>')


def view(center, small=False):
    """The icon's frame: ICON_CENTER at pixel (center, center)."""
    scale = ICON_SCALE_SMALL if small else ICON_SCALE
    return Frame(center - scale * np.array([ICON_CENTER[0], -ICON_CENTER[1]]), scale)


def icon(values, dens, cells, vmax):
    th = THEMES["dark"]
    return "\n".join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" role="img" aria-labelledby="t">',
        '<title id="t">tiltax: a correlated normal in dots and a box, the truncated part in blue</title>',
        tile(512, th), mark(view(256), th, values, dens, cells, vmax, width=9), "</svg>"]) + "\n"


def icon_small():
    """The drawing for 32 and 16 px: pixel dots (2 x 2 px squares on a 6 x 6 lattice of 4 px, about centered and
    aligned to the pixels, so 1 px on a 2 px lattice at 16 px), shaded by colour instead of sized, and a 1 px
    outline in the gaps between the dots."""
    th, frame = THEMES["dark"], view(15, small=True)
    nodes = np.stack(np.meshgrid(np.arange(5, 26, 4), np.arange(5, 26, 4)), -1).reshape(-1, 2).astype(float)
    cells = (nodes - frame.c) / frame.scale * [1, -1]  # back to data units
    m2 = np.einsum("ni,ij,nj->n", cells, np.linalg.inv(COV), cells)
    v = np.where(m2 < EXTENT ** 2, truncated(cells, pitch=4 / frame.scale)[-1], 0.0)
    gray = np.digitize(np.exp(-0.5 * m2), [0.06, 0.25, 0.6])
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" role="img" aria-labelledby="t">',
           '<title id="t">tiltax</title>', tile(32, th)]
    square = lambda pts: "".join(f"M{x - 1:g} {y - 1:g}h2v2h-2z" for x, y in pts)
    for k, col in enumerate(["#21262d", "#30363d", "#484f58", "#6e7681"]):
        out.append(f'<path d="{square(nodes[(v == 0) & (gray == k) & (m2 < EXTENT ** 2)])}" fill="{col}"/>')
    lv = np.minimum(3, (4 * (v / v.max()) ** 0.6).astype(int))
    for k, col in enumerate(th["amber"][1:]):
        out.append(f'<path d="{square(nodes[(v > 0) & (lv == k)])}" fill="{col}"/>')
    (x0, y0), (x1, y1) = (3 + 4 * np.round((frame(CENTER + s * HALF * [1, -1]) - 3) / 4) for s in (-1, 1))
    out += [f'<rect x="{x0:g}" y="{y0:g}" width="{x1 - x0:g}" height="{y1 - y0:g}" rx=".5" fill="none" '
            f'stroke="{th["line"]}" stroke-width="1" opacity=".9"/>', "</svg>"]
    return "\n".join(out) + "\n"


def main():
    cells, dens = grid()
    values = truncated(cells, rounds=ROUNDS)
    vmax = np.quantile(values[-1][values[-1] > 0], 0.99)
    for name, th in THEMES.items():
        path = HERE / f"banner{'' if name == 'dark' else '_light'}.svg"
        path.write_text(banner(values, dens, cells, vmax, th))
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
        path = HERE / f"banner_compact{'' if name == 'dark' else '_light'}.svg"
        path.write_text(banner_compact(values, dens, cells, vmax, th))
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
    (HERE / "icon.svg").write_text(icon(values, dens, cells, vmax))
    (HERE / "icon-small.svg").write_text(icon_small())
    social = HERE / "social_preview.svg"
    social.write_text(social_preview(values, dens, cells, vmax))
    if not shutil.which("rsvg-convert"):
        print("rsvg-convert not found: the PNGs were not written")
        return
    for size in (16, 32, 64, 180, 512):
        src = HERE / ("icon-small.svg" if size <= 32 else "icon.svg")
        subprocess.run(["rsvg-convert", "-w", str(size), src, "-o", HERE / f"icon-{size}.png"], check=True)
    subprocess.run(["rsvg-convert", "-w", "1280", social, "-o", HERE / "social_preview.png"], check=True)
    social.unlink()  # the static frame (no SMIL in a PNG) is all of the draws
    print(f"wrote {HERE}/icon.svg, icon-small.svg, icon-*.png and social_preview.png")


if __name__ == "__main__":
    main()
