# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import os
import sys
import types
import warnings
from pathlib import Path

# Four CPU devices for the tests of `devices=` (test_multi_device.py); XLA reads the flag when JAX first runs, and it
# leaves GPUs alone.
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=4".strip()

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

# The NumPy predecessor, truncated-mvn-sampler (github.com/brunzema/truncated-mvn-sampler at 7786eae), as a reference.
REFERENCE = Path(__file__).parent / "reference" / "minimax_tilting_sampler.py"
sys.path.insert(0, str(REFERENCE.parent))


def reference_sampler():
    """The predecessor's `TruncatedMVN` class."""
    src = REFERENCE.read_text()
    module = types.ModuleType("reference_sampler")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # invalid escapes in the reference's docstrings
        exec(compile(src, str(REFERENCE), "exec"), module.__dict__)
    return module.TruncatedMVN


def random_problem(d, seed=0, mean_scale=0.3):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)) / np.sqrt(d)
    cov = A @ A.T + 0.2 * np.eye(d)
    mean = mean_scale * rng.standard_normal(d)
    lower = rng.uniform(-1.5, 0.5, d)
    upper = lower + rng.uniform(0.5, 3.0, d)
    upper[rng.random(d) < 0.3] = np.inf
    lower[rng.random(d) < 0.2] = -np.inf
    return mean, cov, lower, upper


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches():
    # The compiled functions pile up in the long-lived xdist workers, about 4 GB each over the fast tests: more than a
    # 16 GB CI runner holds with four workers. A module's compilations are of little use to the next.
    yield
    jax.clear_caches()


@pytest.fixture(params=["float64", "float32"])
def dtype(request):
    return np.dtype(request.param)
