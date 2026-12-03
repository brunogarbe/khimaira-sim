"""Sphinx configuration; generated reference and gallery inputs have no manual copies."""

from pathlib import Path
import os
import sys
import tomllib

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path[:0] = [str(ROOT / "src"), str(DOCS / "_ext")]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

from blocksim_docs import prepare_sources  # noqa: E402 -- uses the local extension path

prepare_sources(DOCS)
project = "blocksim"
author = "Bruno Garbe"
copyright = "2026, Bruno Garbe"
release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]["version"]

extensions = [
    "myst_parser",
    "blocksim_docs",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
    "sphinx_gallery.gen_gallery",
]
# Optional features import their dependencies lazily. Real imports in the
# core+docs environment deliberately expose accidental eager dependencies.
autodoc_mock_imports = []
autodoc_typehints = "description"
autodoc_member_order = "bysource"
default_role = "literal"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
myst_heading_anchors = 3
exclude_patterns = [
    "_build",
    "api",
    "_generated/gallery_sources",
    "reviews",
    "notes/README.md",
    "Thumbs.db",
    ".DS_Store",
]
html_theme = "pydata_sphinx_theme"
html_title = "blocksim"
html_theme_options = {
    "github_url": "https://github.com/brunogarbe/python-blocksim",
    "navigation_depth": 3,
    "show_nav_level": 1,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
sphinx_gallery_conf = {
    "examples_dirs": str(DOCS / "_generated" / "gallery_sources"),
    "gallery_dirs": "_generated/gallery",
    "filename_pattern": r"ex\d+_",
    "within_subsection_order": "FileNameSortKey",
    "abort_on_example_error": True,
    "run_stale_examples": True,
    "download_all_examples": False,
    "image_scrapers": ("matplotlib",),
    "reset_modules": ("matplotlib",),
    "capture_repr": (),
    "reset_argv": "blocksim_docs.gallery_argv",
    "first_notebook_cell": "from pathlib import Path\n__file__ = str(Path.cwd() / 'example.py')",
    "junit": "_build/gallery-junit.xml",
}
doctest_global_setup = "import numpy as np"

# Private implementation bases are displayed for context, but are not public
# reference pages. All public objects and other cross-references remain checked.
nitpicky = True
nitpick_ignore = [
    ("py:class", "blocksim.core._FeedbackLoop"),
    ("py:class", "blocksim.fmu._FMURealAccess"),
    ("py:class", "blocksim.propulsion._Turbomachine"),
]
