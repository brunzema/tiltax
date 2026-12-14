## What and why

What this pull request changes and why. Link the issue it addresses (`Fixes #...`).

## Checklist

- [ ] Tests cover the change, and `uv run pytest` passes.
- [ ] `uvx ruff@0.17.1 check src tests examples docs/run_snippets.py` passes.
- [ ] Documentation updated (docstrings, guides); `uv run --group docs mkdocs build --strict` and
      `uv run python docs/run_snippets.py` pass.
- [ ] `CHANGELOG.md` updated for user-facing changes.
- [ ] Everything still works under `jit` and `vmap` (static shapes), and failures still give NaN, never approximate
      results.
