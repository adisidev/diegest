"""FastAPI app for the local diegest web UI.

The web equivalent of the MATLAB App Designer front end (``diegest.mlapp``):
point it at a dataset, scrub through the coins with the keypoint overlay drawn
on top, tune ``n_landmarks`` and ``rad_cut`` with live sliders, then launch the
full estimation.

Endpoints
---------
``GET  /``                     the single-page UI
``GET  /api/state``            loaded dataset summary + estimation job snapshot
``POST /api/load``             load a directory of images or a schema .mat
``GET  /api/image/{i}``        preprocessed frame as PNG (cached server-side)
``GET  /api/preview/{i}``      keypoints + ROI circle + metadata as JSON
``POST /api/run``              start the estimation in a background thread
``GET  /api/run``              poll estimation progress
``GET  /api/defaults``         pipeline defaults, so the UI has one source of truth

It reads the local filesystem by design -- this is a single-user tool bound to
localhost, not a service. There is no authentication and no path sandboxing;
don't expose the port.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from ..pipeline import (
    PipelineConfig,
    run_pipeline,
    write_distance_csv,
    write_labels_csv,
)
from .state import STATE, AppState, DatasetNotLoaded

__all__ = ["create_app", "DEFAULTS"]

_STATIC = Path(__file__).resolve().parent / "static"

# Slider bounds. n_landmarks follows the paper's reported range (50-400 covers
# the 160 / 190 / 300 values it discusses) and rad_cut spans "whole coin" to
# "centre only" for a 380-pixel frame.
DEFAULTS: dict[str, Any] = {
    "n_landmarks": 190,
    "n_landmarks_min": 10,
    "n_landmarks_max": 400,
    "rad_cut": 50,
    "rad_cut_min": 0,
    "rad_cut_max": 340,
    "output_dir": "results/python",
    "img_height": 380,
}


class LoadRequest(BaseModel):
    source: str = Field(..., description="Image directory or schema .mat path")


class RunRequest(BaseModel):
    n_landmarks: int = Field(DEFAULTS["n_landmarks"], ge=1, le=5000)
    rad_cut: float = Field(DEFAULTS["rad_cut"], ge=0.0, le=2000.0)
    output_dir: str = Field(DEFAULTS["output_dir"])
    workers: int | None = Field(None, ge=1, le=256)


def _run_estimation(state: AppState, config: PipelineConfig, output_dir: Path) -> None:
    """Body of the background estimation thread.

    Calls the same ``run_pipeline`` / ``write_*_csv`` functions the CLI does; the
    only addition is the progress callback that updates the polled job record.
    """
    job = state.job
    try:
        def progress(stage: str, done: int, total: int) -> None:
            job.stage = stage
            job.done = done
            job.total = total

        result = run_pipeline(config, verbose=False, progress=progress)

        job.stage = "writing"
        # The directory was already created and probed by the route before this
        # thread started, so a failure here is genuinely unexpected.
        output_dir.mkdir(parents=True, exist_ok=True)
        labels_path = output_dir / f"{result.output_name}_labels.csv"
        matrix_path = output_dir / f"{result.output_name}.csv"
        write_labels_csv(labels_path, result.images)
        write_distance_csv(matrix_path, result.distance)

        job.labels_path = str(labels_path)
        job.matrix_path = str(matrix_path)
        job.seconds = dict(result.seconds)
        job.status = "done"
    except BaseException as exc:  # noqa: BLE001 - surfaced to the browser
        job.status = "error"
        job.error = f"{type(exc).__name__}: {exc}"
    finally:
        job.finished = time.monotonic()
        state.release_run()


def create_app(state: AppState | None = None) -> FastAPI:
    """Build the app. ``state`` is injectable so tests get a clean instance."""
    state = STATE if state is None else state
    app = FastAPI(title="diegest", docs_url="/api/docs", redoc_url=None)
    app.state.diegest = state

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((_STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/defaults")
    def defaults() -> dict[str, Any]:
        return DEFAULTS

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return {"dataset": state.info(), "job": state.job.snapshot()}

    @app.post("/api/load")
    def load(request: LoadRequest) -> dict[str, Any]:
        try:
            info = state.load(request.source)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"dataset": info, "job": state.job.snapshot()}

    @app.get("/api/image/{index}")
    def image(index: int) -> Response:
        try:
            png = state.preview_png(index)
        except DatasetNotLoaded as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        # The frame depends only on the image, never on the slider values, so it
        # is safe for the browser to cache for the life of the process.
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/preview/{index}")
    def preview(
        index: int,
        n_landmarks: int = DEFAULTS["n_landmarks"],
        rad_cut: float = DEFAULTS["rad_cut"],
    ) -> dict[str, Any]:
        if not 1 <= n_landmarks <= 5000:
            raise HTTPException(status_code=422, detail="n_landmarks out of range")
        if not 0.0 <= rad_cut <= 2000.0:
            raise HTTPException(status_code=422, detail="rad_cut out of range")
        try:
            return state.preview(index, n_landmarks, rad_cut)
        except DatasetNotLoaded as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            # e.g. an entirely-NaN posterior surface from a degenerate rad_cut.
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/run")
    def start_run(request: RunRequest) -> dict[str, Any]:
        try:
            config = state.build_config(
                request.n_landmarks, request.rad_cut, request.workers
            )
        except DatasetNotLoaded as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        # Create and probe the output directory *before* committing to the run.
        # Doing it after run_pipeline meant an unwritable path was only reported
        # once the whole O(n^2) stage had finished -- minutes of wasted work on a
        # real dataset, for a mistake that is knowable up front.
        output_dir = Path(request.output_dir.strip() or DEFAULTS["output_dir"]).expanduser()
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            probe = output_dir / ".diegest-write-test"
            probe.touch()
            probe.unlink()
        except OSError as exc:
            raise HTTPException(
                status_code=400, detail=f"Cannot write to {output_dir}: {exc}"
            ) from exc

        if not state.try_acquire_run():
            raise HTTPException(
                status_code=409, detail="An estimation is already running."
            )

        job = state.job
        job.status = "running"
        job.stage = "load"
        job.done = 0
        job.total = 0
        job.error = ""
        job.matrix_path = ""
        job.labels_path = ""
        job.seconds = {}
        job.started = time.monotonic()
        job.finished = 0.0
        job.n_landmarks = request.n_landmarks
        job.rad_cut = request.rad_cut
        job.output_dir = str(output_dir)

        thread = threading.Thread(
            target=_run_estimation,
            args=(state, config, output_dir),
            name="diegest-estimation",
            daemon=True,
        )
        thread.start()
        app.state.estimation_thread = thread
        return job.snapshot()

    @app.get("/api/run")
    def run_status() -> dict[str, Any]:
        return state.job.snapshot()

    return app
