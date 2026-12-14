# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The test suite on the benchmark machine's accelerator, as a campaign job (so that it holds the GPU lock).

    python -m benchmarks.checks.run_tests
"""

import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    tests = Path(__file__).resolve().parents[2] / "tests"
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning", str(tests)]))
