# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Drop-in replacement for `TruncatedMVN` from github.com/brunzema/truncated-mvn-sampler.

Same constructor and `sample(n)` signature, NumPy in and out, samples of shape (d, n), computed in float64 like the
original. Swap `from minimax_tilting_sampler import TruncatedMVN` for `from tiltax.compat import TruncatedMVN`.
"""

import warnings
from functools import partial

import jax
import numpy as np

from tiltax._tmvn import TruncatedMVN as _TruncatedMVN

try:
    _x64 = partial(jax.enable_x64, True)
except AttributeError:  # jax < 0.7
    from jax.experimental import enable_x64 as _x64


class TruncatedMVN:
    """Normal distribution N(mu, cov) subject to lb < X < ub, sampled with minimax tilting (Botev, 2017).

    Args:
        mu: (D,) mean of the normal distribution.
        cov: (D, D) covariance of the normal distribution.
        lb: (D,) lower bounds.
        ub: (D,) upper bounds.
        seed: a random seed (int or None).
    """

    def __init__(self, mu, cov, lb, ub, seed=None):
        mu, cov, lb, ub = (np.asarray(a, dtype=np.float64) for a in (mu, cov, lb, ub))
        self.dim = len(mu)
        if not cov.shape[0] == cov.shape[1]:
            raise RuntimeError("Covariance matrix must be of shape DxD!")
        if not (self.dim == cov.shape[0] and self.dim == len(lb) and self.dim == len(ub)):
            raise RuntimeError("Dimensions D of mean (mu), covariance matric (cov), lower bound (lb) "
                               "and upper bound (ub) must be the same!")
        if np.any(np.asarray(ub) <= np.asarray(lb)):
            raise RuntimeError("Upper bound (ub) must be strictly greater than lower bound (lb) for all D dimensions!")
        self.mu, self.cov, self.lb, self.ub = (np.array(a, dtype=np.float64) for a in (mu, cov, lb, ub))
        seed = np.random.SeedSequence(seed).generate_state(1)[0]
        with _x64():
            self._key = jax.random.key(int(seed))
        self._dist = None

    def compute_factors(self):
        """Computes the reordered Cholesky factor and the optimal tilting parameters (done once, lazily)."""
        with _x64():
            self._dist = _TruncatedMVN.create(self.mu, self.cov, self.lb, self.ub)

    def reset(self):
        """Discards the cached factors so the next `sample` call recomputes them."""
        self._dist = None

    def sample(self, n):
        """Creates n samples from the truncated normal distribution.

        Args:
            n: number of samples (an int).

        Returns:
            A (D, n) NumPy array with the samples.
        """
        if not isinstance(n, int):
            raise RuntimeError("Number of samples must be an integer!")
        if n == 0:
            return np.zeros((self.dim, 0))
        if self._dist is None:
            self.compute_factors()
        with _x64():
            self._key, key = jax.random.split(self._key)
            x, info = self._dist.sample(key, n, max_rounds=10**4, return_info=True)
            x = np.asarray(x)
        if int(info["num_accepted"]) < n:
            warnings.warn(f"Only {int(info['num_accepted'])} of {n} samples were accepted; the remaining columns are "
                          "NaN.", RuntimeWarning, stacklevel=2)
        return x.T
