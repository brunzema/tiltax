# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""tiltax: exact samples, probabilities and gradients for truncated multivariate normal, Student-t and other normal
scale mixtures, under bounds, linear and order constraints, polytopes and ellipsoids, their mixtures and unions, and
the unified skew-normal and skew-t, by minimax tilting, in JAX."""

from importlib.metadata import PackageNotFoundError, version

from tiltax._composite import TruncatedMixture, TruncatedUnion
from tiltax._constraints import reduce_constraints
from tiltax._ellipsoid import EllipsoidTruncatedMVN
from tiltax._engine import NotPositiveDefiniteError
from tiltax._linear import LinearTruncatedMVN, LinearTruncatedMVT
from tiltax._order import OrderTruncatedMVN
from tiltax._polytope import PolytopeTruncatedMVN
from tiltax._scale import TruncatedNormalScaleMixture
from tiltax._sun import UnifiedSkewNormal, UnifiedSkewT
from tiltax._tmvn import TruncatedMVN, mvn_box_log_prob
from tiltax._tmvt import TruncatedMVT, mvt_box_log_prob
from tiltax._univariate import normal_box_log_prob, truncated_normal

__all__ = ["EllipsoidTruncatedMVN", "LinearTruncatedMVN", "LinearTruncatedMVT", "NotPositiveDefiniteError",
           "OrderTruncatedMVN", "PolytopeTruncatedMVN", "TruncatedMVN", "TruncatedMVT", "TruncatedMixture",
           "TruncatedNormalScaleMixture", "TruncatedUnion", "UnifiedSkewNormal", "UnifiedSkewT", "mvn_box_log_prob",
           "mvt_box_log_prob", "normal_box_log_prob", "reduce_constraints", "truncated_normal"]

try:
    __version__ = version("tiltax")
except PackageNotFoundError:  # not installed, e.g. run from a source checkout
    __version__ = "0+unknown"
