# Documentation review — 2026-09-07

**Recommendation: keep Sphinx, retain MyST Markdown, and improve the content structure and validation.** For khimsim, migration to MkDocs does not offer enough benefit to justify converting the existing API and design documentation.

## What was verified

The existing configuration is Sphinx 9.1.0 + MyST Parser 5.1.0 + Napoleon, autodoc, apidoc, viewcode and intersphinx, using Alabaster. The build regenerates 40 API pages (package plus 39 submodules). The landing page links six design notes and the API; it has no tutorial sequence, example gallery or subject-oriented theory section.

A fresh HTML build completed, but strict validation exited 1 with **201 diagnostics**: 108 ERROR messages and 93 WARNING messages. Sphinx summarizes all of these as warnings. Classification: 194 docutils diagnostics, two short title underlines, and five ambiguous Python references. This is not a clean documentation build.

Command, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m sphinx -b html -E -a -W --keep-going -D "exclude_patterns=_build,Thumbs.db,.DS_Store,notes/README.md,api/modules.rst,reviews" docs docs/_build/review-html
```

The added `reviews` exclusion prevents this review's artifacts from entering the product documentation; all other exclusions match the project configuration. The source configuration was not changed. Evidence: [build log](documentation-build.log); generated HTML: [landing page](../_build/review-html/index.html). The build reflects the working files at review time; other work in this shared checkout may change them.

Public API inventory inspection found ten names from the 337-name `khimsim.__all__` without an object entry under either their public name or a defining-module name: `ARINC429_HIGH_SPEED`, `ARINC429_LOW_SPEED`, `GAMMA_AIR`, `GRAVITY_EARTH`, `P_REF`, `STATION_UNITS`, `T_REF`, `T_SEA_LEVEL`, `symbolic_registry`, `SUBSYSTEMS`. This tests reference targets, not prose quality. Other constants such as `EARTH_MU` do have defining-module entries.

## Findings and priorities

1. **Repair the API rendering before treating the site as a reliable reference.** Examples include unexpected indentation in `Block`, `FMUModelExchange`, `Reactor` and `ModalBody`; bare `|V|` in `power_flow` is parsed as an undefined substitution. Use consistent NumPy-style parameter/return sections, literal blocks for ASCII equations/code, and explicit math markup. MyST parses Markdown pages; it does not automatically turn Python docstrings into Markdown. Napoleon handles supported docstring sections, not arbitrary malformed text.
2. **Choose one canonical API target per object.** Root-package re-exports and defining-module pages both document objects, producing ambiguous links, including `ListClock`. Keep the root page as a categorized summary linking to canonical module/object pages; qualify cross-references and explicitly document public constants with data directives/doc-comments. Decide whether the exported registries are supported public API; document them or intentionally exclude them from the public contract.
3. **Add the user learning path.** The six notes explain implementation and compare architectures. They do not replace installation guidance, progressive tutorials or physical/numerical theory. The README and examples index contain useful material that is currently disconnected from the website navigation.
4. **Correct stale technical explanations.** The walkthrough presents `Scheduler.get_regions()` as the simulator path, while current simulation loops use `iter_regions()`. It describes input gathering as fancy indexing; inspect the current `_local_input` implementation when updating that account. The solver comparison calls nonlinear algebraic solves “exact by construction”; numerical root solves have convergence tolerances and possible failure. Replace this with the actual residual criterion and failure behavior. Framework-generated signatures will not correct these conceptual claims.
5. **Add a documentation check to CI.** The only workflow found publishes packages on release; it does not build docs or run examples. Fix the diagnostic backlog, then require a fresh `-W --keep-going` build, followed by a deliberate missing-reference policy (`-n` plus narrow documented exceptions), API inventory coverage and snippet execution. During cleanup, a checked baseline can prevent new diagnostics without hiding the existing ones.
6. **Keep build inputs reproducible.** Read the package version from one source rather than maintaining a second hardcoded `release`; use the lockfile. Verify a minimal core+docs environment separately from the full optional-dependency environment. The current successful rendering used the existing full environment, so it does not establish that the documented minimal install is sufficient. Audit mocked optional modules; mocks must not conceal broken core imports.
7. **Keep review reports outside published documentation.** These reports are maintenance artifacts and contain local paths and run logs. Exclude `reviews/**` or move them outside the Sphinx source tree before the normal product build includes them.

## Sphinx versus MkDocs for this library

| Requirement | Sphinx with MyST | MkDocs with extensions | Assessment |
|---|---|---|---|
| Python API | Existing autodoc/Napoleon/apidoc pipeline; object references and inventories | mkdocstrings-python uses Griffe to collect API structure and docstrings, often statically | Both capable; Sphinx already integrated |
| Tutorials | Markdown through MyST; executable snippets via doctest, optionally notebooks | Native Markdown authoring and local preview; execution requires additional tooling | Both suitable; no Markdown-driven need to migrate |
| Runnable examples | Sphinx-Gallery generates pages, figures and downloadable examples | mkdocs-gallery offers analogous capabilities | Sphinx fits the existing scientific scripts well |
| Theory | Labeled equations and cross-references through MyST/Sphinx; bibliographies can be added | Math rendering and academic navigation need chosen Markdown extensions/plugins | Sphinx provides the more cohesive setup for this project |
| HTML and printable manual | HTML plus LaTeX/PDF and EPUB builders | Primarily a static HTML site; other outputs depend on plugins | Sphinx if a theory manual becomes useful |
| Migration cost | Repair and expand current content | Convert RST/API directives and references, select plugins, validate imports and rendered equations | Spending effort on Sphinx content has higher value |

The capability comparison follows the official [Sphinx autodoc documentation](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html), [MkDocs overview](https://www.mkdocs.org/), [mkdocstrings-python documentation](https://mkdocstrings.github.io/python/), [MyST equations guide](https://myst-parser.readthedocs.io/en/latest/syntax/math.html), [Sphinx builders](https://www.sphinx-doc.org/en/master/usage/builders/index.html), and [Sphinx doctest guide](https://www.sphinx-doc.org/en/master/usage/extensions/doctest.html). The preference and cost assessment are specific to this repository, not a universal ranking.

As of this review, **Material for MkDocs has announced critical/security support through November 5, 2026, with new development focused on Zensical**. This is a Material theme announcement, not an end-of-life announcement for MkDocs itself. It matters here because [mkdocs-gallery currently documents Material as required](https://smarie.github.io/mkdocs-gallery/). A migration would therefore need an explicit long-term theme/gallery compatibility decision. [Material maintainer announcement](https://github.com/squidfunk/mkdocs-material/issues/8523).

## Proposed documentation system

Use **Sphinx + MyST + PyData Sphinx Theme**, retaining the current API extensions. Add `sphinx.ext.autosummary` for curated API tables, `sphinx.ext.doctest` for short tested snippets, and Sphinx-Gallery for the example collection. Enable MyST `dollarmath`/`amsmath` only if those authoring syntaxes are adopted; ordinary MyST math directives already support labeled equations. Add a bibliography extension when maintaining shared paper references becomes useful. Introduce MyST-NB only if notebook tutorials are actually needed. These additions are recommendations, not an installed or compatibility-tested environment. [PyData theme](https://pydata-sphinx-theme.readthedocs.io/en/stable/), [Sphinx-Gallery](https://sphinx-gallery.github.io/stable/index.html).

Recommended navigation:

- **Start here:** installation/extras; a five-minute first simulation; units, states and ports.
- **Tutorials:** first-order dynamics → coupled oscillator → sampled feedback → events/reset → writing a Block → trim/linearize → parameter study.
- **How-to guides:** choose solver/tolerances; debug algebraic loops; export results; import FMUs; manage large runs.
- **Examples:** categorized by subject, with tags for solver features, dependencies, runtime and difficulty.
- **Theory:** continuous and hybrid equations; sampled systems; event location/reset semantics; algebraic loops; numerical error/stiffness; energy and mass balances; domain assumptions and limitations.
- **API reference:** core contracts, sources/operators, analysis/results, then domain models; canonical object targets.
- **Development:** architecture notes, testing, contribution instructions and versioned change notes.

Each theory chapter should state variables/units, equations, assumptions, valid regimes, numerical treatment and limitations; link to the implementing API and an example that validates a relevant invariant or reference solution.

Maintain a single source for each executable item: docstrings supply the API; example scripts supply gallery code and figures; tutorials include tested snippets or named source sections. API generation guarantees current signatures only. Assertions, invariant checks and reviewed theory are what connect documentation to actual behavior.

## Gallery rollout and acceptance criteria

Start with approximately eight fast examples spanning continuous, discrete, events, control, data export and two physical subjects. Configure filename matching for the existing `exNN_` names; Sphinx-Gallery's default execution pattern targets `plot` names. Pilot the CLI argument handling, figure capture and script-relative output paths before converting all scripts. Add section titles and explanatory text; merely enabling the extension will not turn existing long `main()` functions into step-by-step tutorials. Configure PyVista/Plotly scrapers where relevant. [Gallery configuration](https://sphinx-gallery.github.io/stable/configuration.html).

Run fast examples and snippets on pull requests. Use an explicitly configured scheduled or release job for the full optional-dependency collection; no recurring task has been created here. Publish a complete example index on every build, clearly distinguishing executed results from source-only pages. Cache expensive runs only when the example, relevant library code and environment fingerprints match.

The example audit ran all 70 scripts successfully across the main batch and a longer manipulator rerun. Several take one to several minutes and require substantial validation dependencies, so executing every example on every local text edit would be costly. See [example review](2026-09-07-examples-review.md).

Completion criteria for the proposed upgrade: clean strict build, intentional coverage of every public API export, executable introductory tutorials, all examples discoverable by subject, labeled equations/references rendered correctly, and a tested path from every theory chapter to its API and validation example. No documentation migration or production configuration changes were made during this review.
