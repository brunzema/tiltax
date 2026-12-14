# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The figure of truncated normal scale mixtures (docs/figures/scale_mixture.pdf and .png).

    uv run --group bench python docs/make_scale_mixture_figure.py

Four laws with the same covariance (unit variances, correlation 1/2): the normal, the Student-t with 5 degrees of
freedom, the NIG with alpha = delta = 1 and the slash with q = 3, each written as loc + Z / S with the shape matrix
scaled by 1 / E[S^-2]. (a) A 2-d box: histograms of the first coordinate of exact samples against its marginal density,
the truncated density from `log_prob` integrated over the second coordinate. (b) P(X_i >= a for all i) in d = 10
against a, with error bars of two standard errors. (c) The radial variable of the NIG for the box of (b) at a = 2: its
law, the proposal at the saddle point, and its law given the box (the radii of accepted proposals).
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax import TruncatedMVN, TruncatedNormalScaleMixture, mvn_box_log_prob
from tiltax._scale import _GIG, radial_params
from tiltax._univariate import open_uniforms

# name -> (mixing parameters, E[S^-2]); None is the normal
LAWS = {
    "normal": (None, 1.0),
    r"Student-$t$, $\nu=5$": (dict(mixing="t", df=5.0), 5.0 / 3.0),
    r"NIG, $\alpha=\delta=1$": (dict(mixing="nig", alpha=1.0, delta=1.0), 1.0),
    r"slash, $q=3$": (dict(mixing="slash", q=3.0), 3.0),
}
COLORS = [ps.TAB10[7], ps.TAB10[0], ps.TAB10[1], ps.TAB10[2]]
MARKERS = ["o", "s", "D", "^"]


def correlation(d, rho=0.5):
    return rho * np.ones((d, d)) + (1 - rho) * np.eye(d)


def create(kw, var, d, lower, upper, **extra):
    if kw is None:
        return TruncatedMVN.create(np.zeros(d), correlation(d), lower, upper, **extra)
    return TruncatedNormalScaleMixture.create(np.zeros(d), correlation(d) / var, lower, upper, **kw, **extra)


def panel_marginals(ax):
    lower, upper = np.array([1.0, 1.0]), np.array([5.0, 5.0])
    x1 = np.linspace(lower[0], upper[0], 300)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    x2 = 0.5 * (upper[1] - lower[1]) * nodes + 0.5 * (upper[1] + lower[1])
    w2 = 0.5 * (upper[1] - lower[1]) * weights
    grid = np.stack(np.broadcast_arrays(x1[:, None], x2[None, :]), -1)
    bins = np.linspace(lower[0], upper[0], 21)
    centers = 0.5 * (bins[1:] + bins[:-1])
    for i, ((name, (kw, var)), color) in enumerate(zip(LAWS.items(), COLORS)):
        t = create(kw, var, 2, lower, upper)
        log_p, rel_err = t.log_normalizer(jax.random.key(0), 100_000)
        x = np.asarray(t.sample(jax.random.key(1), 100_000))
        marginal = np.exp(np.asarray(t.log_prob(grid, log_p))) @ w2
        hist, _ = np.histogram(x[:, 0], bins=bins, density=True)
        print(f"(a) {name}: P = {float(jnp.exp(log_p)):.4f} (rel. err. {float(rel_err):.0e}), "
              f"integral of the marginal {np.trapezoid(marginal, x1):.4f}")
        ax.plot(x1, marginal, color=color, lw=1.2)
        ax.plot(centers[hist > 0], hist[hist > 0], MARKERS[i], color=color, ms=3, mfc=ps.lighten(color, 0.3),
                mec=ps.darken(color, 0.25), mew=0.5)
    ax.set(xlim=(lower[0], upper[0]), yscale="log", ylim=(2e-4, 5), xlabel="$x_1$", ylabel="marginal density of $x_1$")
    ax.text(0.03, 0.04, "(a) box $[1,5]^2$:\nsamples, density", transform=ax.transAxes, va="bottom", ha="left",
            fontsize=ps.PANEL)


def panel_tails(ax):
    d = 10
    a = np.linspace(0.0, 4.0, 9)
    for i, ((name, (kw, var)), color) in enumerate(zip(LAWS.items(), COLORS)):
        p, err = [], []
        for ai in a:
            if kw is None:
                log_p, rel_err = mvn_box_log_prob(jax.random.key(2), np.zeros(d), correlation(d), ai, np.inf,
                                                  50_000)
            else:
                t = create(kw, var, d, ai, np.inf, pilot=0)
                log_p, rel_err = t.log_normalizer(jax.random.key(2), 50_000)
            p.append(float(jnp.exp(log_p)))
            err.append(2 * float(rel_err) * p[-1])
        print(f"(b) {name}: P = {np.array2string(np.array(p), precision=2)}, max rel. err. "
              f"{max(e / q for e, q in zip(err, p)) / 2:.1e}")
        ax.errorbar(a, p, yerr=err, color=color, marker=MARKERS[i], ms=3.5, lw=1.1, capsize=1.5, label=name,
                    mfc=ps.lighten(color, 0.3), mec=ps.darken(color, 0.25), mew=0.6)
    ax.set(yscale="log", xlabel="$a$", ylabel=r"$\mathbb{P}(X_i\geq a,\ i=1,\dots,10)$", xlim=(-0.15, 4.15))
    ax.text(0.03, 0.04, r"(b) $d=10$, correlation $0.5$", transform=ax.transAxes, va="bottom", fontsize=ps.PANEL)


def panel_radial(ax):
    d, a = 10, 2.0
    kw, var = LAWS[r"NIG, $\alpha=\delta=1$"]
    t = create(kw, var, d, a, np.inf)
    lam, chi, psi = (float(a) for a in radial_params(t.mixing, t.params))  # W = S^-2 ~ GIG(lam, chi, psi)
    eta = float(t.radial_tilt)
    # The radii of proposals (the first uniform of each), and of the accepted ones: the law of R given the box.
    n = 400_000
    v = open_uniforms(jax.random.key(3), (t._rows, n), jnp.float64)
    r = np.asarray(_GIG.draw(t.radial_tilt, v[0], (lam, chi, psi)))
    _, logw = t._walk(v)
    keep = np.log(np.asarray(open_uniforms(jax.random.key(4), (n,), jnp.float64))) < np.asarray(logw - t.log_bound)
    grid = np.linspace(1e-3, 3.5, 400)
    w = chi / grid**2  # r = sqrt(chi) S, so W = chi / r^2 and f_R(r) = f_W(chi / r^2) 2 chi / r^3
    target = stats.geninvgauss.pdf(w, lam, np.sqrt(chi * psi), scale=np.sqrt(chi / psi)) * 2 * chi / grid**3
    proposal = stats.truncnorm.pdf(grid, -eta, np.inf, loc=eta, scale=1.0)
    ax.hist(r[keep], bins=60, range=(0, 3.5), density=True, color=ps.lighten(COLORS[2], 0.55), lw=0,
            label="$R$ given the box")
    ax.plot(grid, target, color="0.25", lw=1.3, label="law of $R$")
    ax.plot(grid, proposal, color=COLORS[2], lw=1.3, ls=(0, (4, 1.5)), label=r"proposal $\mathcal{TN}(\eta^*,1)$")
    # The saddle point's radius is the proposal's mean (the eta-part of the stationarity conditions).
    rstar = eta + stats.norm.pdf(eta) / stats.norm.cdf(eta)
    ax.axvline(rstar, color="0.3", lw=0.8, ls=":", label=r"saddle point $r^*$")
    print(f"(c) NIG, a = {a}: eta* = {eta:.3f}, r* = {rstar:.3f}, acceptance {keep.mean():.3f}, mean of accepted R "
          f"{r[keep].mean():.3f}")
    ax.set(xlim=(0, 3.5), ylim=(0, 3.6), xlabel=r"$r=\sqrt{\chi}\,S$", ylabel="density")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.87), fontsize=ps.NOTE, handlelength=1.6)
    ax.text(0.97, 0.96, f"(c) NIG, radial variable, $a={a:g}$", transform=ax.transAxes, va="top", ha="right",
            fontsize=ps.PANEL, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))


def main():
    ps.apply()
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.3))
    panel_marginals(axes[0])
    panel_tails(axes[1])
    panel_radial(axes[2])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.8)
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    ps.save(fig, Path(__file__).parent / "figures" / "scale_mixture")


if __name__ == "__main__":
    main()
