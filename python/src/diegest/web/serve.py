"""``diegest-web`` console script: start uvicorn on localhost and print the URL."""

from __future__ import annotations

import argparse
import sys

__all__ = ["build_parser", "main"]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diegest-web",
        description=(
            "Local web UI for the diegest dissimilarity pipeline: preview "
            "Gaussian-process keypoints with live sliders, then run the full "
            "estimation."
        ),
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=(
            f"interface to bind (default {DEFAULT_HOST}). The app reads the local "
            "filesystem and has no authentication -- keep it on loopback."
        ),
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}"
    )
    parser.add_argument(
        "--source",
        help="dataset to load at startup (image directory or schema .mat path)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="open the URL in the default browser once the server is up",
    )
    parser.add_argument(
        "--log-level", default="warning", help="uvicorn log level (default warning)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        import uvicorn
    except ModuleNotFoundError:  # pragma: no cover - depends on the install
        print(
            "diegest-web needs the 'web' extra. Install it with:\n"
            "    uv sync --extra web\n"
            "or: pip install 'diegest[web]'",
            file=sys.stderr,
        )
        return 1

    from .app import create_app
    from .state import STATE

    if args.source:
        try:
            info = STATE.load(args.source)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"Could not load {args.source}: {exc}", file=sys.stderr)
            return 1
        print(f"Loaded {info['n_images']} images from {info['source']}", flush=True)

    url = f"http://{args.host}:{args.port}/"
    # flush: the URL is the whole point of this banner, and stdout is block
    # buffered whenever it is redirected to a file or a pipe.
    print(f"diegest web UI: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if args.open:
        import threading
        import webbrowser

        threading.Timer(0.7, webbrowser.open, args=(url,)).start()

    uvicorn.run(create_app(STATE), host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
