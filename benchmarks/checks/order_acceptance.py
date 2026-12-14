# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Acceptance rates of order constraints (OrderTruncatedMVN) against linear constraints with rows checked by rejection
(LinearTruncatedMVN after reduce_constraints), for monotone GPs on 1-d and 2-d grids with values in [0, 1]: with a mean
that is not monotone (the constraints bind) and, on the 2-d grids, with a monotone mean and a smaller variance (mild).

The acceptance rate of an exact sampler is P / exp(psi*), with P estimated once (for LinearTruncatedMVN, P includes the
rows checked by rejection and psi* is the bound of the tilted rows), so no sampling is needed.

    uv run python -m benchmarks.checks.order_acceptance        # writes benchmarks/results/order_acceptance.json
"""

import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from benchmarks.common import RESULTS
from tiltax import LinearTruncatedMVN, OrderTruncatedMVN, reduce_constraints


def gp(points, ell, var=0.3, noise=1e-4):
    D = ((points[:, None] - points[None]) ** 2).sum(-1)
    return var * np.exp(-0.5 * D / ell**2) + noise * np.eye(len(points))


def problems():
    for d in [10, 20, 30, 40, 60]:
        s = np.linspace(0, 1, d)[:, None]
        yield "1-d", d, 0.5 + 0.3 * np.sin(4 * s[:, 0]), gp(s, 0.3), np.stack([np.arange(d - 1), np.arange(1, d)], 1)
    for n in [3, 4, 5, 6, 7]:
        g = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"), -1).reshape(-1, 2)
        idx = np.arange(n * n).reshape(n, n)
        rel = np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
                              np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)])
        # binding: a mean that is not monotone and the prior variance; mild: a monotone mean and a smaller variance,
        # so that the rows checked by rejection rarely fail
        yield "2-d", n * n, 0.5 + 0.2 * np.sin(3 * g[:, 0]) * np.cos(2 * g[:, 1]), gp(g, 0.4), rel
        yield "2-d mild", n * n, 0.5 + 0.3 * (g[:, 0] + g[:, 1] - 1), gp(g, 0.6, var=0.1), rel


def main():
    records = []
    for kind, d, loc, cov, rel in problems():
        rec = dict(kind=kind, d=d, relations=len(rel))
        A = np.zeros((len(rel), d))
        A[np.arange(len(rel)), rel[:, 1]], A[np.arange(len(rel)), rel[:, 0]] = 1.0, -1.0
        A, lo, up = reduce_constraints(np.vstack([A, np.eye(d)]), np.r_[np.zeros(len(rel)), np.zeros(d)],
                                       np.r_[np.full(len(rel), np.inf), np.ones(d)])
        lin = LinearTruncatedMVN.create(loc, cov, A, lo, up, pilot=0)
        log_p, rel_err = lin.log_normalizer(jax.random.key(0), 200_000)
        rec.update(rows=len(A), rejection_rows=int(lin.extra_A.shape[0]), log_p=float(log_p), rel_err=float(rel_err),
                   linear=float(np.exp(log_p - lin.log_bound)))
        for ordering in ["greedy", "search"]:
            t0 = time.time()
            o = OrderTruncatedMVN.create(loc, cov, rel, 0.0, 1.0, ordering=ordering, pilot=0)
            setup = time.time() - t0
            lp, re = o.log_normalizer(jax.random.key(1), 200_000)
            rec[f"order_{ordering}"] = float(np.exp(lp - o.log_bound))
            rec[f"order_{ordering}_log_p"], rec[f"order_{ordering}_rel_err"] = float(lp), float(re)
            rec[f"order_{ordering}_setup_s"] = setup
        records.append(rec)
        print(rec, flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "order_acceptance.json").write_text(json.dumps(dict(records=records), indent=1))


if __name__ == "__main__":
    main()
