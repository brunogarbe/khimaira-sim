# Design notes

Long-form explanations of how the engine works and why it is built the way
it is. These are working notes, not API reference — the reference is built
from the docstrings alongside them.

They are read two ways: here on the repository, and as pages of the HTML
docs, where `myst-parser` renders these same files (`make html`). This
index is the landing page for the first; `../index.rst` is the toctree for
the second.

| Note | What it covers |
|---|---|
| [01 — Simulation loop walkthrough](01-simulation-loop-walkthrough.md) | Every stage of `Simulator.run()`, command by command: `compile()`, region cutting, one ODE solve per smooth piece, event location, result packaging. |
| [02 — blocksim vs PathSim](02-blocksim-vs-pathsim.md) | Feature-by-feature comparison against the closest other Python block-diagram simulator, and where each is genuinely ahead. |
| [03 — Automatic differentiation](03-automatic-differentiation.md) | What true AD is, why `sensitivity()` uses finite differences instead, and what it would take to change that. |
| [04 — The `System` class](04-system-class-and-processing-order.md) | The data model, and why `output`, `derivative`, `update` and the event list each need a *different* iteration order. |
| [05 — Distributed solvers](05-distributed-solver-options.md) | The three things "distributed" can mean here, and which one the architecture actually wants. |
| [06 — The `Solver` interface](06-solver-interface-vs-pathsim.md) | Why the interface is whole-interval and `solve_ivp`-shaped rather than single-stage and revert-capable. |

[jsbsim-trim-smoke-results.txt](jsbsim-trim-smoke-results.txt) is captured
evidence rather than prose: trim solutions, residuals, modes and hands-off
drift for the five aircraft the README names.

A printed PDF of note 01 sits beside it but is not tracked -- the markdown
is the source.

## Editing these

**Links into the source must be absolute GitHub URLs, not relative paths.**
A relative `../../src/blocksim/core.py` cannot resolve from the HTML site --
there is no source tree beside the pages -- and worse, when the link target
*does* exist on disk it makes `myst-parser` emit a node that Sphinx 9.1's
`document_toc` cannot handle, and the whole build dies with
`KeyError: 'anchorname'`. The failure is path-dependent, so it will not
reproduce in a checkout where the path happens not to resolve.

Line numbers are deliberately not in those links either. The ones the notes
were written with had already drifted by about eighty lines before anyone
noticed, which is worse than no anchor at all.
