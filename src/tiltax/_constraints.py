# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Removing linear inequality constraints that the others already imply (host-side, with SciPy)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def reduce_constraints(A: ArrayLike, lower: ArrayLike, upper: ArrayLike,
                       tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drops every bound of lower <= A x <= upper that the remaining ones imply, by linear programming.

    A one-sided bound a_i x >= l_i is implied if the minimum of a_i x subject to the other bounds is already >= l_i
    (and likewise for upper bounds); bounds are tested one after another, each against those still kept. Rows that lose
    both bounds are removed. The constrained set is unchanged, so samples and probabilities are too, but fewer rows
    remain: e.g. for a monotone vector on [0, 1] (d bounds on each side plus d - 1 differences) only x_1 >= 0,
    x_d <= 1 and the differences are left. That matters for `LinearTruncatedMVN`, which tilts on at most d rows and
    rejects on the rest. Runs on the host with `scipy.optimize.linprog`.

    Args:
        A: (m, d) constraint matrix.
        lower: (m,) lower bounds; -inf for rows bounded above only.
        upper: (m,) upper bounds; inf for rows bounded below only.
        tol: tolerance of the implication test.

    Returns:
        NumPy arrays `(A, lower, upper)` of the remaining rows.
    """
    from scipy.optimize import linprog  # a dependency of JAX

    A, lower, upper = (np.array(a, dtype=float) for a in (A, lower, upper))
    d = A.shape[1]
    keep_lo, keep_up = np.isfinite(lower), np.isfinite(upper)
    for i in range(len(A)):
        for side in ("lower", "upper"):
            keep = keep_lo if side == "lower" else keep_up
            if not keep[i]:
                continue
            keep[i] = False
            rows = np.r_[-A[keep_lo], A[keep_up]]
            bounds = np.r_[-lower[keep_lo], upper[keep_up]]
            sign = 1.0 if side == "lower" else -1.0  # minimize a x for a lower bound, maximize for an upper one
            res = linprog(sign * A[i], A_ub=rows if len(rows) else None, b_ub=bounds if len(rows) else None,
                          bounds=[(None, None)] * d, method="highs")
            implied = res.status == 0 and (res.fun >= lower[i] - tol if side == "lower" else -res.fun <= upper[i] + tol)
            keep[i] = not implied
    rows = keep_lo | keep_up
    return A[rows], np.where(keep_lo, lower, -np.inf)[rows], np.where(keep_up, upper, np.inf)[rows]
