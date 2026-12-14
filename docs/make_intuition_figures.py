# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Two figures that give intuition for Part II of the paper (docs/figures/tilt_intuition.pdf and
docs/figures/certificate_intuition.pdf, each with a .png).

    JAX_PLATFORMS=cpu uv run --group bench python docs/make_intuition_figures.py

tilt_intuition: a correlated bivariate normal truncated to x >= a. (a) The saddle-point problem psi(x_1; mu_1), concave
in x_1 and convex in mu_1, with the warm start and the damped Newton iterates. (b) The log weight along the first
whitened coordinate z_1 (in d = 2 it depends on z_1 alone), untilted and tilted, each relative to its bound: the gap to
zero is the log acceptance probability. Below, where each proposal puts z_1. (c) The empirical distribution of the
acceptance probabilities exp(psi - M) of 10^4 proposals under both walks, and the acceptance rates.

certificate_intuition: what the concavity certificate needs, on a hexagon in the walk's coordinates (half width).
Top: the section of z_2 given z_1, whose lower endpoint is a maximum of affine pieces (convex) and upper endpoint a
minimum (concave), with the smooth log-sum-exp relaxations used only for the bound. Bottom: the log mass of the section
under a standard normal step, log G_2(z_1), concave in z_1, and the relaxed log mass above it.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm, truncnorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmarks.plotstyle as ps  # noqa: E402
from tiltax import TruncatedMVN  # noqa: E402

FIGDIR = ROOT / "docs" / "figures"
BLUE, ORANGE, GREEN, RED, GREY = ps.TAB10[0], ps.TAB10[1], ps.TAB10[2], ps.TAB10[3], "0.45"


def log_mass(a, b):
    """log(Phi(b) - Phi(a)) elementwise, stable in both tails, for a < b (b may be +inf, a may be -inf)."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = np.full(a.shape, -np.inf)
    ok = a < b
    # evaluate from the side with the smaller mass: for a > 0 use the upper tails
    upper = ok & (a > 0)
    la, lb = log_ndtr(-a[upper]), log_ndtr(-b[upper])  # log Phibar
    out[upper] = la + np.log1p(-np.exp(lb - la))
    lower = ok & ~(a > 0)
    la, lb = log_ndtr(a[lower]), log_ndtr(b[lower])
    out[lower] = lb + np.log1p(-np.exp(la - lb))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Figure 1: the tilt flattens the log weight
# ---------------------------------------------------------------------------------------------------------------------
def tilt_figure(a=1.5, rho=0.7, n=10_000, seed=0):
    loc = np.zeros(2)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    lower, upper = np.full(2, a), np.full(2, np.inf)
    t = TruncatedMVN.create(jnp.asarray(loc), jnp.asarray(cov), jnp.asarray(lower), jnp.asarray(upper))
    perm = np.asarray(t.perm)
    L = np.asarray(t.chol)  # Cholesky factor of the reordered covariance
    C = np.asarray(t.factor)
    ell, ups = np.asarray(t.scaled_lower), np.asarray(t.scaled_upper)
    mu = np.asarray(t.tilt)
    psi_star = float(t.log_bound)
    c21 = C[1, 0]

    def psi(z1, mu1):
        """The log weight of the walk in d = 2 as a function of z_1 (mu_2 = 0, so z_2 does not enter)."""
        t1 = log_mass(ell[0] - mu1, ups[0] - mu1) + 0.5 * mu1**2 - mu1 * z1
        t2 = log_mass(ell[1] - c21 * z1, ups[1] - c21 * z1)
        return t1 + t2

    def walk(mu1, rng, n):
        """n proposals of the walk with tilt (mu1, 0): z_1, z_2 and the log weight."""
        lo1, hi1 = ell[0] - mu1, ups[0] - mu1
        z1 = mu1 + truncnorm.rvs(lo1, hi1, size=n, random_state=rng)
        lo2 = ell[1] - c21 * z1
        z2 = truncnorm.rvs(lo2, np.full(n, np.inf), size=n, random_state=rng)
        return z1, z2, psi(z1, mu1)

    rng = np.random.default_rng(seed)
    z1t, z2t, lwt = walk(mu[0], rng, n)
    z1u, z2u, lwu = walk(0.0, rng, n)
    # the bound of the untilted walk: sup over the feasible set (the sup is approached as z_1 grows)
    grid = np.linspace(ell[0], ell[0] + 60, 20001)
    m0 = float(np.max(psi(grid, 0.0)))
    log_p = float(np.asarray(t.log_normalizer(jax.random.PRNGKey(1), 2**16)[0]))
    alpha_t, alpha_u = np.exp(log_p - psi_star), np.exp(log_p - m0)
    acc_t = rng.uniform(size=n) < np.exp(lwt - psi_star)
    # conditional-mean paths: untilted (Genz) and the saddle point of the tilted walk
    zbar1 = truncnorm.mean(ell[0], ups[0])
    zbar2 = truncnorm.mean(ell[1] - c21 * zbar1, np.inf)
    xs1 = mu[0] + truncnorm.mean(ell[0] - mu[0], ups[0] - mu[0])
    xs2 = truncnorm.mean(ell[1] - c21 * xs1, np.inf)

    def to_x(z1, z2):
        z = np.stack([z1, z2])
        xp = loc[perm][:, None] + L @ z
        x = np.empty_like(xp)
        x[perm] = xp
        return x

    # the saddle-point problem in the free variables (x_1, mu_1): damped Newton from the warm start (zbar_1, 0)
    def grad(x1, mu1, h=1e-6):
        return np.array([(psi(x1 + h, mu1) - psi(x1 - h, mu1)) / (2 * h), (psi(x1, mu1 + h) - psi(x1, mu1 - h)) / (2 * h)])

    def newton(x1, mu1, steps=12):
        path = [(x1, mu1)]
        for _ in range(steps):
            g = grad(x1, mu1)
            h = 1e-4
            J = np.column_stack([(grad(x1 + h, mu1) - grad(x1 - h, mu1)) / (2 * h),
                                 (grad(x1, mu1 + h) - grad(x1, mu1 - h)) / (2 * h)])
            s = -np.linalg.solve(J, g)
            F = 0.5 * g @ g
            step = 1.0
            while 0.5 * grad(x1 + step * s[0], mu1 + step * s[1]) @ grad(x1 + step * s[0], mu1 + step * s[1]) > (1 - 1e-4 * step) * F and step > 1e-8:
                step /= 2
            x1, mu1 = x1 + step * s[0], mu1 + step * s[1]
            path.append((x1, mu1))
            if np.linalg.norm(grad(x1, mu1)) < 1e-10:
                break
        return np.array(path)

    path = newton(zbar1, 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, 2.5), gridspec_kw=dict(width_ratios=[1.0, 1.15, 0.85]))
    axes = [None] + list(axes)

    # (b) the saddle-point problem in (x_1, mu_1)
    ax = axes[1]
    xg = np.linspace(ell[0], ell[0] + 3.0, 200)
    mg = np.linspace(-0.6, 2.4, 200)
    XX, MM = np.meshgrid(xg, mg)
    PP = psi(XX, MM)
    levels = np.linspace(psi_star - 3.0, psi_star + 3.0, 25)
    ax.contour(XX, MM, PP, levels=levels, colors=GREY, linewidths=0.5)
    ax.contour(XX, MM, PP, levels=[psi_star], colors="k", linewidths=0.9)
    ax.axhline(0.0, color=ORANGE, lw=1.1)
    ax.axhline(mu[0], color=BLUE, lw=1.1)
    ax.plot(path[:, 0], path[:, 1], marker="o", ms=3, color=GREEN, lw=0.9, label="Newton iterates")
    ax.plot(zbar1, 0.0, marker="s", ms=5, color=ORANGE, ls="none", label=r"warm start $(\bar z_1,0)$")
    ax.plot(xs1, mu[0], marker="*", ms=9, color="k", ls="none", label=r"saddle point $(x_1^*,\mu_1^*)$", zorder=5)
    ax.set_xlim(xg[0], xg[-1])
    ax.set_ylim(mg[0], mg[-1])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel(r"$\mu_1$")
    ps.panel(ax, r"(a) $\psi(x_1;\mu_1)$: a saddle", loc="upper right")
    ps.legend(ax, loc="lower right", fontsize=ps.NOTE, handletextpad=0.3, box=True)

    # (c) the two slices of (b): log weight relative to the bound, along z_1, with where each walk puts z_1
    ax = axes[2]
    z = np.linspace(ell[0], ell[0] + 5.0, 400)
    ax.plot(z, psi(z, 0.0) - m0, color=ORANGE, lw=1.3, label=r"untilted, $\psi(z_1;\mathbf{0})-M_0$")
    ax.plot(z, psi(z, mu[0]) - psi_star, color=BLUE, lw=1.3, label=r"tilted, $\psi(z_1;\boldsymbol{\mu}^*)-\psi^*$")
    ax.axhline(0, color=GREY, lw=0.7, ls="--")
    ax.axvline(xs1, color="k", lw=0.6, ls=":")
    ax.text(xs1 + 0.08, 0.5, r"$z_1=x_1^*$", ha="left", va="center", fontsize=ps.NOTE)
    ax.set_ylim(-4.6, 0.9)
    ax.set_xlim(z[0], z[-1])
    ax.set_xlabel("first whitened coordinate $z_1$")
    ax.set_ylabel("log acceptance probability")
    ps.panel(ax, "(b) the slices $\\mu_1=0$ and $\\mu_1=\\mu_1^*$", loc="upper right")
    ps.legend(ax, loc="center right", fontsize=ps.NOTE, bbox_to_anchor=(1.0, 0.45))
    ins = ax.inset_axes([0.0, 0.0, 1.0, 0.24])
    ins.fill_between(z, 0, truncnorm.pdf(z, ell[0], ups[0]), color=ORANGE, alpha=0.35, lw=0)
    ins.fill_between(z, 0, truncnorm.pdf(z - mu[0], ell[0] - mu[0], ups[0] - mu[0]), color=BLUE, alpha=0.35, lw=0)
    ins.set_xlim(z[0], z[-1])
    ins.set_ylim(0, 2.1)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.patch.set_alpha(0)
    for sp in ins.spines.values():
        sp.set_visible(False)
    ins.text(z[-1] - 0.1, 1.9, r"density of $z_1$ under each walk", ha="right", va="top", fontsize=ps.NOTE, color=GREY)

    # (d) acceptance probabilities as ECDFs
    ax = axes[3]
    for lw_, M, color, name, alpha in [(lwu, m0, ORANGE, "untilted", alpha_u), (lwt, psi_star, BLUE, "tilted", alpha_t)]:
        v = np.sort(np.exp(lw_ - M))
        ax.step(v, np.arange(1, n + 1) / n, color=color, lw=1.3, where="post", label=rf"{name}, $\alpha={alpha:.2f}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"acceptance probability $e^{\psi-M}$")
    ax.set_ylabel("fraction of proposals")
    ps.panel(ax, "(c) acceptance probabilities", loc="upper left")
    ps.legend(ax, loc="center left", fontsize=ps.NOTE, bbox_to_anchor=(0.0, 0.6))
    for ax in axes[1:]:
        ax.grid(True, alpha=0.25, lw=0.5)
    fig.tight_layout(w_pad=1.2)
    ps.save(fig, FIGDIR / "tilt_intuition")
    print(f"a={a}, rho={rho}: log P={log_p:.3f}, psi*={psi_star:.3f}, M0={m0:.3f}, alpha tilted={alpha_t:.3f}, "
          f"untilted={alpha_u:.3f}, mu*={mu}, newton steps={len(path) - 1}")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 2: what the certificate needs
# ---------------------------------------------------------------------------------------------------------------------
def certificate_figure(tau=0.2):
    r = 2.0
    ang = np.pi / 6 + np.arange(6) * np.pi / 3
    verts = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)  # pointy at top and bottom
    lower_pieces, upper_pieces = [], []
    for i in range(6):
        (x0, y0), (x1, y1) = verts[i], verts[(i + 1) % 6]
        if abs(x1 - x0) < 1e-9:
            continue
        s = (y1 - y0) / (x1 - x0)
        b = y0 - s * x0
        (upper_pieces if (y0 + y1) / 2 > 0 else lower_pieces).append((s, b))
    lo = lambda z: np.max([s * z + b for s, b in lower_pieces], axis=0)
    up = lambda z: np.min([s * z + b for s, b in upper_pieces], axis=0)
    lo_s = lambda z: tau * logsumexp(np.stack([s * z + b for s, b in lower_pieces]) / tau, axis=0) - tau * np.log(len(lower_pieces))
    up_s = lambda z: -tau * logsumexp(-np.stack([s * z + b for s, b in upper_pieces]) / tau, axis=0) + tau * np.log(len(upper_pieces))
    x0, x1 = -r * np.cos(np.pi / 6), r * np.cos(np.pi / 6)
    z = np.linspace(x0, x1, 400)
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(3.1, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    ax.fill_between(z, lo(z), up(z), color=ps.lighten(BLUE, 0.88), lw=0)
    ax.plot(z, lo(z), color=BLUE, lw=1.3, label=r"$\lambda_2(z_1)$, convex")
    ax.plot(z, up(z), color=GREEN, lw=1.3, label=r"$\upsilon_2(z_1)$, concave")
    ax.plot(z, lo_s(z), color=BLUE, lw=1.0, ls=":", label="relaxed, for the bound")
    ax.plot(z, up_s(z), color=GREEN, lw=1.0, ls=":")
    for c in [-1.1, 0.0, 1.4]:
        ax.plot([c, c], [lo(np.array([c]))[0], up(np.array([c]))[0]], color="k", lw=1.0)
    ax.set_ylim(-2.4, 2.4)
    ax.set_ylabel("$z_2$")
    ps.legend(ax, loc="upper left", fontsize=ps.NOTE, bbox_to_anchor=(-0.02, 1.02), handlelength=1.6)
    axb.plot(z, log_mass(lo(z), up(z)), color="k", lw=1.3, label=r"$\log G_2(z_1)$, concave")
    axb.plot(z, log_mass(lo_s(z), up_s(z)), color="k", lw=1.0, ls=":", label="relaxed: lies above")
    for c in [-1.1, 0.0, 1.4]:
        axb.plot(c, log_mass(lo(np.array([c])), up(np.array([c])))[0], marker="o", ms=4, color="k")
    axb.set_ylim(-0.75, 0.08)
    axb.set_xlabel("$z_1$")
    axb.set_ylabel(r"$\log G_2$")
    ps.legend(axb, loc="lower center", fontsize=ps.NOTE, handlelength=1.6)
    for a_ in (ax, axb):
        a_.grid(True, alpha=0.25, lw=0.5)
    fig.tight_layout(h_pad=0.3)
    ps.save(fig, FIGDIR / "certificate_intuition", width=3.1)


if __name__ == "__main__":
    ps.apply()
    tilt_figure()
    certificate_figure()
