"""Sphinx configuration for the PROMISE documentation site.

Built locally with::

    pip install -r docs/requirements-docs.txt
    sphinx-build -b html docs docs/_build/html

and published to GitHub Pages by ``.github/workflows/docs.yml``.

Two rules keep this file (and therefore the docs job) cheap and reliable:

1. **Never import ``triomics`` here.** That package pulls in ``torch`` and
   ``torch_geometric``, which the docs runner does not need and cannot install
   quickly. There is intentionally no ``sphinx.ext.autodoc`` for the same reason.
2. **Never execute notebooks** (see ``nbsphinx_execute`` below). The tutorial
   needs a CUDA GPU, gated Prov-GigaPath weights and multi-GB sample data; CI has
   none of those. We render the outputs that were committed with the notebook.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# --------------------------------------------------------------------------
# Bring the tutorial notebook into this directory so nbsphinx can see it.
#
# The notebook's home is the repo root (that is where its relative paths such as
# "configs/human.yaml" resolve). Copying it here at build time — rather than
# committing a symlink — keeps the single source of truth at the root while
# working identically on Windows/Nextcloud checkouts, where git symlinks are
# unreliable. The copy is ignored by git (see docs/.gitignore) and refreshed
# only when the root notebook is newer.
# --------------------------------------------------------------------------

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent

#: Notebooks to publish, relative to the repo root. Add new tutorials here.
TUTORIALS: tuple[str, ...] = (
    "tutorial_train_and_pred_human_tonsil.ipynb",
    "tutorial_train_and_pred_human_breast_cancer_FFPE.ipynb",
    "tutorial_train_and_pred_human_breast_cancer_HER2.ipynb",
    "tutorial_pred_with_FM.ipynb",
)


def _stage_tutorials() -> None:
    """Copy each tutorial notebook from the repo root into ``docs/`` if stale."""
    for name in TUTORIALS:
        src = REPO_ROOT / name
        dst = DOCS_DIR / name
        if not src.exists():
            raise FileNotFoundError(
                f"docs/conf.py: tutorial source {src} is missing. "
                "The docs site is generated from it, so the build cannot continue."
            )
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        dst.write_bytes(src.read_bytes())


_stage_tutorials()

# --------------------------------------------------------------------------
# Project information
# --------------------------------------------------------------------------

project = "PROMISE"
copyright = "2026, PROMISE contributors"
author = "PROMISE contributors"
version = "1.0"
release = "1.0"

# --------------------------------------------------------------------------
# Extensions
# --------------------------------------------------------------------------

extensions = [
    "nbsphinx",  # .ipynb -> HTML, using the outputs stored in the file
    "myst_parser",  # Markdown pages, if any are added later
    "sphinx_copybutton",  # hover-to-copy on code blocks
    "IPython.sphinxext.ipython_console_highlighting",
]

# Notebooks are rendered from their committed outputs only. With the default
# ("auto"), Sphinx executes every notebook that has *no* stored outputs — a
# future commit that strips outputs would then make CI try to run STPath
# inference on a CPU runner and hang. "never" keeps the published site a
# deterministic render of what was committed: run the notebook locally, commit
# the results, and the site follows.
nbsphinx_execute = "never"

# Show "(run time: ...)" is meaningless for non-executed notebooks.
nbsphinx_execute_arguments: list[str] = []

# Fail the build on a notebook that cannot be converted, instead of silently
# publishing an empty page.
nbsphinx_allow_errors = False

# Markdown cells in the notebook are plain CommonMark; no LaTeX-only features
# are relied upon beyond matplotlib mathtext inside rendered figures.
nbsphinx_requirejs_options: dict[str, object] = {}

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]

# --------------------------------------------------------------------------
# Content layout
# --------------------------------------------------------------------------

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".ipynb_checkpoints",
    "requirements-docs.txt",
]

default_role = "code"

# --------------------------------------------------------------------------
# Output / theme
# --------------------------------------------------------------------------

html_theme = "sphinx_rtd_theme"

html_title = "PROMISE — predicting spatial proteins from RNA + H&E"
html_short_title = "PROMISE"
html_static_path: list[str] = []

html_theme_options = {
    "collapse_navigation": False,  # keep the tutorial's section tree visible
    "sticky_navigation": True,
    "navigation_depth": 4,
    "includehidden": True,
    "titles_only": False,
    "logo_only": False,
    "prev_next_buttons_location": "both",
    "style_external_links": True,
}

# The published notebook lives at the repo root but is rendered from a copy in
# docs/, so an RTD "Edit on GitHub" link would point at a path that does not
# exist in git and 404. Both source links are therefore hidden. If the notebook
# is ever moved into docs/ for real, set `html_show_sourcelink = True` and add:
#
#     html_context["display_github"] = True
#     html_context["repository"]     = "<org>/<repo>"   # or read GITHUB_REPOSITORY
#     html_context["github_version"] = "master"
#     html_context["conf_py_path"]   = "/docs/"
html_show_sourcelink = False
html_last_updated_fmt = "%Y-%m-%d"
