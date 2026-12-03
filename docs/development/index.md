# Documentation development

The site uses Sphinx, MyST Markdown and PyData Sphinx Theme.
API entries come from public exports and docstrings. The complete example
catalog comes from `examples/manifest.json`; eight selected scripts also supply
an executed Sphinx-Gallery collection.

## Build and validate

From a checkout:

```bash
uv sync --inexact --group docs
uv run --no-sync python tools/check_docs.py
```

The checker cleans only `docs/_build/html` and `docs/_build/doctest`, then
builds HTML with warnings treated as errors, checks API/example
coverage, and executes tutorial snippets with the doctest builder. The HTML
build executes the gallery assertions and captures plots. Open
`docs/_build/html/index.html` after a successful run.

The docs group includes plotting but does not require the domain validation,
FMU, symbolic or export extras. No autodoc import mocks are used. A clean
core+docs environment is checked in CI.

For a quick preview, `sphinx-build -b html docs docs/_build/html` uses the same
content generation. The validation command always starts from a fresh Sphinx
environment. With the docs environment activated, `make check` or
`.\make.bat check` runs the same gate. Gallery runs are repeated so library changes cannot silently
reuse old results.

## Authoring rules

Write narrative pages in MyST Markdown. Python docstrings use reStructuredText
with supported NumPy or Google sections processed by Napoleon. Single
backticks render code; use explicit `{py:class}`, `{py:func}` and `{py:meth}`
roles when you want checked API links.

Use `{testcode}` blocks for short executable tutorials, with assertions and
document-local state. Ordinary fenced code is illustrative and is not executed.
Use `{literalinclude}` to show source without maintaining a second copy.

Define labeled equations with `{math}` and refer to them with `{eq}`.
State units, assumptions and limitations next to a model. Cite the original
reference where it informs an equation or physical claim.

## Adding an example or public API

Add a manifest entry for every new example script. Include title, subject,
extras, approximate runtime, a concrete validation description and whether it
belongs in the fast gallery. The build rejects missing, duplicate or stale
entries. Gallery entries must run with the core+docs dependencies.

Generated gallery copies preserve executable code and replace only the opening
docstring with the manifest introduction. The catalog always includes and
offers the original source. Generated files live in `docs/_generated` and are
not edited or committed.

Public objects receive a single target in their defining module. Package
re-exports and aliases link to that target. Constants and registries receive
explicit data entries. The build rejects public exports missing from the
Python reference inventory.

## Architecture notes

The notes below include design history and exploratory comparisons. Their
claims about external projects should be rechecked before guiding a dependency
or architecture decision. The maintained tutorials and theory chapters describe
the supported user workflow.

```{toctree}
:maxdepth: 1

../notes/01-simulation-loop-walkthrough
../notes/04-system-class-and-processing-order
../notes/06-solver-interface-vs-pathsim
../notes/03-automatic-differentiation
../notes/05-distributed-solver-options
../notes/02-blocksim-vs-pathsim
```
