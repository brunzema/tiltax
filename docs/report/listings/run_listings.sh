#!/usr/bin/env bash
# Runs every listing included in tiltax.tex on the CPU and stores its stdout next to it (name.out); tour_figure.py runs
# tour.py and writes tour.out and the figure tour.pdf, shape_figure.py writes shape.pdf and prints the reference
# values of the shape listing's caption, and compose_figure.py writes compose.pdf.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
export JAX_PLATFORMS=cpu
for f in teaser compose tails batch mixed probability probit skew mixture models shape; do
    echo "== $f"
    (cd "$root" && uv run python "docs/report/listings/$f.py") > "$f.out"
    cat "$f.out"
done
echo "== tour"
(cd "$root" && uv run python docs/report/listings/tour_figure.py)
echo "== shape figure"
(cd "$root" && uv run python docs/report/listings/shape_figure.py)
echo "== compose figure"
(cd "$root" && uv run python docs/report/listings/compose_figure.py)
