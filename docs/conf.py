from __future__ import annotations

import importlib.metadata
from typing import Any

from sphinx.ext import intersphinx

project = "FeatherPy"
copyright = "2024, Alec Thomson"
author = "Alec Thomson"
version = release = importlib.metadata.version("featherpy")

extensions = [
    "myst_nb",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinxarg.ext",
    "autoapi.extension",
]

autoapi_type = "python"
autoapi_dirs = ["../src/featherpy"]
autoapi_ignore = ["*/_version.py"]
autoapi_member_order = "groupwise"
autoapi_keep_files = False
autoapi_root = "api"
autoapi_add_toctree_entry = False
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]

exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    "jupyter_execute",
    "Thumbs.db",
    ".DS_Store",
    ".env",
    ".venv",
]

# Notebooks (MyST Markdown, see the tutorials) are executed on every build, so
# the documentation build tests them: any error in a cell fails the build.
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_show_tb = True
nb_execution_timeout = 600
nb_merge_streams = True

html_theme = "furo"
html_title = "FeatherPy"

html_theme_options: dict[str, Any] = {
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/AlecThomson/FeatherPy",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
    "source_repository": "https://github.com/AlecThomson/FeatherPy",
    "source_branch": "main",
    "source_directory": "docs/",
}

myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
]
myst_heading_anchors = 3

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "radio_beam": ("https://radio-beam.readthedocs.io/en/latest/", None),
}


def _resolve_type_alias(app, env, node, contnode):
    """Resolve the short type names used in docstrings through intersphinx.

    Docstrings name types as they are imported (``u.Quantity``, ``Beam``,
    ``NDArray``), and some numpy types are documented as data rather than
    classes, so retry unresolved Python references with the full name and any
    object type.
    """
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    if target == "optional":  # "(type, optional)" in a docstring
        return contnode
    aliases = {
        "u.Quantity": "astropy.units.Quantity",
        "u.UnitBase": "astropy.units.UnitBase",
        "SkyCoord": "astropy.coordinates.SkyCoord",
        "WCS": "astropy.wcs.WCS",
        "fits.Header": "astropy.io.fits.Header",
        "Time": "astropy.time.Time",
        "Beam": "radio_beam.Beam",
        "Path": "pathlib.Path",
        "NDArray": "numpy.typing.NDArray",
        "plt.Figure": "matplotlib.figure.Figure",
    }
    retry = node.deepcopy()
    retry["reftarget"] = aliases.get(target, target)
    retry["reftype"] = "obj"
    return intersphinx.missing_reference(app, env, retry, contnode)


def setup(app):
    app.connect("missing-reference", _resolve_type_alias)
