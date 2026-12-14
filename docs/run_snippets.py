# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""Runs the Python code blocks of the documentation, so that every example in it works as written.

Each page runs in a fresh interpreter (JAX's configuration, such as float64, is per process); the blocks of a page run
in order in one namespace, like a reader pasting them into one session. A `pycon` block (a session with `>>>`
prompts) runs as a doctest in the same namespace, so its output must match what it shows. A block preceded by the line
`<!-- snippet: skip -->` is not run (for code that needs a GPU or an optional dependency).

    JAX_PLATFORMS=cpu uv run python docs/run_snippets.py                  # the guides, index.md and migrating.md
    JAX_PLATFORMS=cpu uv run python docs/run_snippets.py README.md        # selected pages
"""

import argparse
import doctest
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAGES = ["README.md", "docs/index.md", "docs/migrating.md", "docs/guide/*.md"]
SKIP = "<!-- snippet: skip -->"
FENCE = re.compile(r"^(?P<indent>[ ]*)(?P<fence>```+|~~~+)[ ]*(?P<info>[^\n]*)$")


def code_blocks(text):
    """The Python and pycon blocks of a Markdown page, as (first line number, code, language), with skipped blocks
    left out."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        indent, fence = m["indent"], m["fence"]
        lang = m["info"].strip().lstrip("{").lstrip(".").split()[0].rstrip("}") if m["info"].strip() else ""
        skipped = i > 0 and lines[i - 1].strip() == SKIP
        start, body, i = i + 2, [], i + 1
        while i < len(lines) and not lines[i].strip().startswith(fence):
            body.append(lines[i][len(indent):] if lines[i].startswith(indent) else lines[i])
            i += 1
        i += 1
        if lang in ("python", "py", "pycon") and not skipped:
            blocks.append((start, "\n".join(body) + "\n", lang))
    return blocks


def run_page(path, verbose=False):
    """Runs the blocks of one page in this process (called in a fresh interpreter by `main`)."""
    namespace = {"__name__": "__main__"}
    for line, code, lang in code_blocks(Path(path).read_text()):
        start = time.perf_counter()
        if lang == "pycon":
            test = doctest.DocTestParser().get_doctest(code, namespace, f"block at line {line}", str(path), line - 1)
            runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
            if runner.run(test, clear_globs=False).failed:
                raise SystemExit(f"{path}: the output of the block at line {line} differs (above)")
        else:
            # Pad with blank lines, so that tracebacks give line numbers of the Markdown file.
            exec(compile("\n" * (line - 1) + code, str(path), "exec"), namespace)
        if verbose:
            print(f"  block at line {line}: {time.perf_counter() - start:.1f} s", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*",
                        help="Markdown files (default: README.md, the guides, index.md and migrating.md)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the output and time of every block")
    parser.add_argument("--run-page", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_page:
        run_page(args.run_page, args.verbose)
        return 0

    patterns = args.pages or DEFAULT_PAGES
    pages = []
    for pattern in patterns:
        found = sorted(ROOT.glob(pattern)) if any(c in pattern for c in "*?[") else [Path(pattern).resolve()]
        if not found:
            print(f"no pages match {pattern}", file=sys.stderr)
            return 2
        pages += found
    failed = []
    for page in pages:
        name = page.relative_to(ROOT) if page.is_relative_to(ROOT) else page
        count = len(code_blocks(page.read_text()))
        start = time.perf_counter()
        command = [sys.executable, __file__, "--run-page", str(page)] + (["--verbose"] if args.verbose else [])
        out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        status = "ok" if out.returncode == 0 else "FAILED"
        print(f"{status:6} {name} ({count} blocks, {time.perf_counter() - start:.1f} s)", flush=True)
        if args.verbose and out.returncode == 0:
            print(out.stdout + out.stderr, flush=True)
        if out.returncode != 0:
            failed.append(name)
            print(out.stdout[-3000:] + out.stderr[-6000:], file=sys.stderr)
    if failed:
        print(f"{len(failed)} of {len(pages)} pages failed: {', '.join(map(str, failed))}", file=sys.stderr)
        return 1
    print(f"all {len(pages)} pages ran")
    return 0


if __name__ == "__main__":
    sys.exit(main())
