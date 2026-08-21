"""Local web UI for the diegest dissimilarity pipeline.

Requires the ``web`` extra (``uv sync --extra web``). Start it with the
``diegest-web`` console script, or import :func:`create_app` to mount it
yourself.
"""

from __future__ import annotations

__all__ = ["create_app", "main"]


def create_app(state=None):  # noqa: ANN001, ANN201 - thin lazy re-export
    """Build the FastAPI app (imported lazily so the extra stays optional)."""
    from .app import create_app as _create_app

    return _create_app(state)


def main(argv=None):  # noqa: ANN001, ANN201
    """``diegest-web`` console-script entry point."""
    from .serve import main as _main

    return _main(argv)
