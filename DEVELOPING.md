# Developing tiltax

How to set up, test, document, benchmark and release tiltax, and the conventions the code keeps. Bug reports and
questions are welcome as issues; for a larger change, please open an issue first.

## Setting up

tiltax uses [uv](https://docs.astral.sh/uv/) for environments and dependencies:

```bash
git clone https://github.com/brunzema/tiltax
cd tiltax
uv sync                       # tiltax and the dev group (pytest, SciPy)
uv sync --all-groups          # plus benchmarks, BoTorch baselines and the documentation
uv sync --extra warp          # plus NVIDIA Warp, for backend="warp" and its tests
```

## Tests

```bash
uv run pytest -n auto -m "not slow"    # the fast tests, a few minutes on a CPU
uv run pytest                          # every test, about 15 minutes on a 16-core CPU
uv run pytest tests/test_tmvn.py -q    # one file
JAX_PLATFORMS=cpu uv run pytest        # force the CPU on a GPU machine
uv run pytest --cov=tiltax             # with coverage
```

Tests that take more than about 3 s (millions of reference draws, long chains, large d) are marked
`@pytest.mark.slow`; mark new ones the same way, and run the whole suite before a pull request.

The tests enable float64 (`tests/conftest.py`) and compare against exact values, SciPy, and the original NumPy
implementation in `tests/reference/`. Every behavior change needs a test; statistical tests use fixed keys and
tolerances of several standard errors.

## Style

```bash
uvx ruff@0.17.1 check src tests examples docs/run_snippets.py
```

Lines are at most 120 characters; the rules are in `pyproject.toml`. Match the style, naming and comment density of
the surrounding code. Public functions and methods have Google-style docstrings with `Args`, `Returns` and `Raises`
sections, which the API reference renders, and type annotations. The source files start with an SPDX license header.

A few conventions of the library itself:

- Shapes are static: everything must work under `jit` and `vmap`, without data-dependent shapes or Python control
  flow on traced values.
- Failures are explicit: invalid inputs raise outside of tracing and give NaN under tracing; a result without NaN is
  exact. Do not return approximate samples.
- New user-facing behavior goes into the [changelog](CHANGELOG.md).

## Documentation

The documentation is built with [MkDocs](https://www.mkdocs.org) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/); the API reference is generated from the
docstrings by [mkdocstrings](https://mkdocstrings.github.io).

```bash
uv run --group docs mkdocs serve             # live preview at http://127.0.0.1:8000
uv run --group docs mkdocs build --strict    # warnings are errors
JAX_PLATFORMS=cpu uv run python docs/run_snippets.py   # runs every Python block of the guides
```

Every Python block in `docs/index.md`, `docs/migrating.md` and `docs/guide/*.md` must run as written; the blocks of a
page run in order in one fresh interpreter. Keep examples small enough that a page runs in well under a minute on a
CPU. A block that cannot run on a CPU (for example one that needs a GPU) is preceded by `<!-- snippet: skip -->`.
A `pycon` block (a session with `>>>` prompts) shows output; it runs as a doctest, so the output must match on a CPU
with the keys in the code (`...` matches anything).
`python docs/run_snippets.py README.md` checks the README's examples.

## Benchmarks

The benchmarks behind the numbers, tables and figures live in [`benchmarks/`](benchmarks), and
[`benchmarks/README.md`](benchmarks/README.md) describes them: each script is a module run from the repository root
with `python -m benchmarks.<area>.<name>`, writes one JSON file with its environment, settings and one record per
measurement to `benchmarks/results/`, and follows the timing protocol there (medians of repeated calls after an
untimed warm-up, compilation measured separately, the same rule for every baseline); figures are regenerated from the
results with `python -m benchmarks.plots`. Numbers in the README are enclosed in `<!--N-->...<!--/N-->` markers and
come from those results; change them only together with the results that produce them.
