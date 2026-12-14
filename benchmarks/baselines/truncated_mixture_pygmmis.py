"""pygmmis (Melchior & Goulding, 2018) on one truncated data set, for benchmarks/applications/truncated_mixture.py.

Runs in its own environment (pygmmis 1.2.3, NumPy, SciPy; see the docstring of the application):

    python -I truncated_mixture_pygmmis.py job.json out.json

The job holds the data (N rows of d), the start (weights, locs, covs of the untruncated mixture), the box, the seed and
pygmmis' options. The selection callback is the box; pygmmis imputes the unobserved samples from the current fit at
every EM step (oversampling times the estimated number of missing samples).
"""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pygmmis

job = json.loads(Path(sys.argv[1]).read_text())
x = np.asarray(job["x"], float)
lower, upper = np.asarray(job["lower"]), np.asarray(job["upper"])
K, d = len(job["weights"]), x.shape[1]
gmm = pygmmis.GMM(K=K, D=d)
gmm.amp[:] = job["weights"]
gmm.mean[:] = job["locs"]
gmm.covar[:] = job["covs"]


class Counter(logging.Handler):  # counts EM iterations from pygmmis' per-iteration log lines
    iterations = 0

    def emit(self, record):
        if record.getMessage()[:1].isdigit():
            Counter.iterations += 1


log = logging.getLogger("pygmmis")
log.setLevel(logging.INFO)
log.addHandler(Counter())


def in_box(coords):
    return np.all((coords >= lower) & (coords <= upper), axis=1).astype(float)


t0 = time.perf_counter()
log_l, _ = pygmmis.fit(gmm, x, init_method="none", sel_callback=in_box, oversampling=job["oversampling"],
                       tol=job["tol"], maxiter=job["maxiter"], rng=np.random.RandomState(job["seed"]))
elapsed = time.perf_counter() - t0
out = dict(weights=gmm.amp.tolist(), locs=gmm.mean.tolist(), covs=gmm.covar.tolist(), time=elapsed,
           log_l=float(log_l), iterations=Counter.iterations, oversampling=job["oversampling"], tol=job["tol"],
           maxiter=job["maxiter"])
Path(sys.argv[2]).write_text(json.dumps(out))
