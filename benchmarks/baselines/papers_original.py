"""The original NumPy sampler on one exported instance (see papers.R for the file format); prints captured.

    python benchmarks/baselines/papers_original.py <instance.bin> <instance.json> <n> <out.json>
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "reference"))
from minimax_tilting_sampler import TruncatedMVN

meta = json.loads(Path(sys.argv[2]).read_text())
d, n = meta["d"], int(sys.argv[3])
v = np.fromfile(sys.argv[1], "<f8")
mu, lower, upper, cov = v[:d], v[d:2 * d], v[2 * d:3 * d], v[3 * d:].reshape(d, d)
printed = io.StringIO()
t0 = time.perf_counter()
with contextlib.redirect_stdout(printed):
    x = TruncatedMVN(mu, cov.copy(), lower, upper, seed=0).sample(n).T  # (n, d)
elapsed = time.perf_counter() - t0
feasible = bool(np.all((x >= lower - 1e-6) & (x <= upper + 1e-6)))
Path(sys.argv[4]).write_text(json.dumps(dict(method="original", instance=meta["name"], d=d, n=n, time=elapsed,
                                             rows=len(x), feasible=feasible, means=x.mean(0).tolist(),
                                             sds=x.std(0, ddof=1).tolist(),
                                             ses=(x.std(0, ddof=1) / np.sqrt(len(x))).tolist(),
                                             warnings=sorted(set(printed.getvalue().split("\n")) - {""}))))
