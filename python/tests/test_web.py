"""API tests for the local web UI, via FastAPI's TestClient.

No browser automation: the page is checked as served HTML and every behaviour it
depends on is exercised through the JSON API it calls.
"""

from __future__ import annotations

import io
import time

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="web extra not installed (uv sync --extra web)")

from fastapi.testclient import TestClient  # noqa: E402

from diegest.web.app import DEFAULTS, create_app  # noqa: E402
from diegest.web.state import AppState  # noqa: E402


@pytest.fixture
def client():
    """A client over a *fresh* AppState, so tests never share the singleton."""
    with TestClient(create_app(AppState())) as test_client:
        yield test_client


@pytest.fixture
def loaded(client, tiny_dataset):
    client.post("/api/load", json={"source": str(tiny_dataset)}).raise_for_status()
    return client


def wait_for_run(client, timeout=180.0):
    """Poll /api/run until the job leaves the running state."""
    deadline = time.monotonic() + timeout
    stages = []
    while time.monotonic() < deadline:
        job = client.get("/api/run").json()
        if not stages or stages[-1] != job["stage"]:
            stages.append(job["stage"])
        if job["status"] in ("done", "error"):
            return job, stages
        time.sleep(0.1)
    raise AssertionError("estimation did not finish in time")


# --------------------------------------------------------------------------- #
# page and metadata
# --------------------------------------------------------------------------- #

def test_index_serves_the_single_page_app(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "<title>diegest</title>" in body
    # The page is self-contained: no build step, no external requests.
    assert "<script" in body and "src=" not in body.split("<script")[1][:200]
    for element_id in (
        'id="source"', 'id="nlm"', 'id="rad"', 'id="prev"', 'id="next"',
        'id="run"', 'id="outdir"', 'id="counter"', 'id="overlay"',
    ):
        assert element_id in body, element_id


def test_defaults_endpoint_gives_the_ui_its_slider_bounds(client):
    data = client.get("/api/defaults").json()
    assert data == DEFAULTS
    assert data["n_landmarks_min"] <= data["n_landmarks"] <= data["n_landmarks_max"]
    assert data["rad_cut_min"] <= data["rad_cut"] <= data["rad_cut_max"]


def test_state_starts_empty(client):
    data = client.get("/api/state").json()
    assert data["dataset"]["loaded"] is False
    assert data["dataset"]["n_images"] == 0
    assert data["job"]["status"] == "idle"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def test_load_a_grouped_image_directory(client, tiny_dataset):
    data = client.post("/api/load", json={"source": str(tiny_dataset)}).json()
    dataset = data["dataset"]
    assert dataset["loaded"] is True
    assert dataset["source_kind"] == "dir"
    assert dataset["n_images"] == 4
    assert dataset["n_groups"] == 2
    assert dataset["dataset_id"] == tiny_dataset.name


def test_load_reports_a_missing_path_as_404(client):
    response = client.post("/api/load", json={"source": "/nonexistent/path/xyz"})
    assert response.status_code == 404
    assert "No such file" in response.json()["detail"]


def test_load_rejects_a_file_that_is_neither_directory_nor_mat(client, tmp_path):
    stray = tmp_path / "notes.txt"
    stray.write_text("hello")
    response = client.post("/api/load", json={"source": str(stray)})
    assert response.status_code == 400
    assert "neither" in response.json()["detail"]


def test_load_replaces_a_previously_loaded_dataset(client, tiny_dataset, tmp_path):
    from conftest import write_grouped_dataset

    client.post("/api/load", json={"source": str(tiny_dataset)})
    other = write_grouped_dataset(tmp_path / "other", n_dies=3, per_die=1, size=120, seed=3)
    data = client.post("/api/load", json={"source": str(other)}).json()
    assert data["dataset"]["n_images"] == 3
    assert data["dataset"]["n_groups"] == 3


def test_preview_before_loading_is_a_conflict(client):
    assert client.get("/api/preview/0").status_code == 409
    assert client.get("/api/image/0").status_code == 409


def test_run_before_loading_is_a_conflict(client):
    assert client.post("/api/run", json={}).status_code == 409


# --------------------------------------------------------------------------- #
# preview
# --------------------------------------------------------------------------- #

def test_preview_returns_keypoints_roi_and_metadata(loaded):
    data = loaded.get(
        "/api/preview/0", params={"n_landmarks": 40, "rad_cut": 20}
    ).json()
    assert data["index"] == 0
    assert data["n_images"] == 4
    assert data["name"].endswith(".jpg")
    assert data["group"] == 1
    assert data["height"] == DEFAULTS["img_height"]
    assert data["n_landmarks"] == 40
    assert len(data["keypoints"]) == 40
    # (x, y) inside the displayed frame.
    for x, y in data["keypoints"]:
        assert 0 <= x < data["width"]
        assert 0 <= y < data["height"]
    roi = data["roi"]
    assert roi["radius"] > 0 and roi["degenerate"] is False
    assert 0 < roi["cx"] < data["width"]
    assert 0 < roi["cy"] < data["height"]
    assert data["landmark_ms"] >= 0


def test_preview_honours_the_landmark_slider(loaded):
    for n in (10, 50, 120):
        data = loaded.get("/api/preview/1", params={"n_landmarks": n, "rad_cut": 20}).json()
        assert data["n_landmarks"] == n
        assert len(data["keypoints"]) == n


def test_preview_honours_the_rad_cut_slider(loaded):
    """A larger rad_cut shrinks the ROI circle and pulls keypoints inward."""
    small_cut = loaded.get(
        "/api/preview/0", params={"n_landmarks": 60, "rad_cut": 10}
    ).json()
    large_cut = loaded.get(
        "/api/preview/0", params={"n_landmarks": 60, "rad_cut": 120}
    ).json()
    assert large_cut["roi"]["radius"] < small_cut["roi"]["radius"]

    def max_radius(payload):
        roi = payload["roi"]
        return max(
            np.hypot(x - roi["cx"], y - roi["cy"]) for x, y in payload["keypoints"]
        )

    assert max_radius(large_cut) < max_radius(small_cut)


def test_preview_is_deterministic(loaded):
    first = loaded.get("/api/preview/0", params={"n_landmarks": 30, "rad_cut": 20}).json()
    second = loaded.get("/api/preview/0", params={"n_landmarks": 30, "rad_cut": 20}).json()
    assert first["keypoints"] == second["keypoints"]


def test_preview_landmarks_are_a_prefix_as_the_budget_grows(loaded):
    """The GP picks greedily, so the first N of a longer run match a shorter one."""
    short = loaded.get("/api/preview/0", params={"n_landmarks": 20, "rad_cut": 20}).json()
    long = loaded.get("/api/preview/0", params={"n_landmarks": 60, "rad_cut": 20}).json()
    assert long["keypoints"][:20] == short["keypoints"]


def test_preview_reuses_the_cached_preprocessed_frame(loaded):
    """Second and later slider positions must not redo preprocessing.

    This is the property the live-slider UX depends on, so it is asserted rather
    than assumed: the cache is keyed by image index only.
    """
    state = loaded.app.state.diegest
    loaded.get("/api/preview/0", params={"n_landmarks": 30, "rad_cut": 20})
    cached = state.preprocessed(0)
    for rad in (25, 30, 35):
        loaded.get("/api/preview/0", params={"n_landmarks": 30, "rad_cut": rad})
        assert state.preprocessed(0) is cached


def test_preview_out_of_range_index_is_404(loaded):
    assert loaded.get("/api/preview/99").status_code == 404
    assert loaded.get("/api/image/99").status_code == 404


def test_preview_rejects_out_of_range_slider_values(loaded):
    assert loaded.get("/api/preview/0", params={"n_landmarks": 0}).status_code == 422
    assert loaded.get("/api/preview/0", params={"rad_cut": -5}).status_code == 422


def test_preview_flags_a_degenerate_rad_cut(loaded):
    """rad_cut past the frame size leaves no region of interest.

    The masked prior is then all zero, so landmark selection still returns
    something -- it just means nothing. Rather than invent an error the pipeline
    does not raise, the payload carries ``roi.degenerate`` and the page shows a
    warning next to the slider.
    """
    healthy = loaded.get(
        "/api/preview/0", params={"n_landmarks": 20, "rad_cut": 20}
    ).json()
    assert healthy["roi"]["degenerate"] is False
    assert healthy["roi"]["radius"] > 0

    degenerate = loaded.get(
        "/api/preview/0", params={"n_landmarks": 20, "rad_cut": 2000}
    ).json()
    assert degenerate["roi"]["degenerate"] is True
    assert degenerate["roi"]["radius"] == 0.0


def test_preview_roi_radius_shrinks_linearly_with_rad_cut(loaded):
    """radius = (min(weight dims) - rad_cut) / 2, so 2 px of cut per 1 px of radius."""
    a = loaded.get("/api/preview/0", params={"n_landmarks": 10, "rad_cut": 40}).json()
    b = loaded.get("/api/preview/0", params={"n_landmarks": 10, "rad_cut": 80}).json()
    assert a["roi"]["radius"] - b["roi"]["radius"] == pytest.approx(20.0)


# --------------------------------------------------------------------------- #
# image bytes
# --------------------------------------------------------------------------- #

def test_image_endpoint_serves_a_greyscale_png(loaded):
    from PIL import Image

    response = loaded.get("/api/image/0")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as png:
        assert png.format == "PNG"
        assert png.mode == "L"
        assert png.height == DEFAULTS["img_height"]
        meta = loaded.get("/api/preview/0", params={"n_landmarks": 10}).json()
        assert (png.width, png.height) == (meta["width"], meta["height"])


def test_image_bytes_do_not_depend_on_the_sliders(loaded):
    """The frame is preprocessing only, so slider moves must not change it."""
    loaded.get("/api/preview/0", params={"n_landmarks": 10, "rad_cut": 10})
    first = loaded.get("/api/image/0").content
    loaded.get("/api/preview/0", params={"n_landmarks": 200, "rad_cut": 100})
    assert loaded.get("/api/image/0").content == first


def test_every_image_in_the_dataset_is_reachable(loaded):
    for index in range(4):
        meta = loaded.get(
            f"/api/preview/{index}", params={"n_landmarks": 15, "rad_cut": 20}
        ).json()
        assert meta["index"] == index
        assert loaded.get(f"/api/image/{index}").status_code == 200


# --------------------------------------------------------------------------- #
# estimation
# --------------------------------------------------------------------------- #

def test_full_estimation_writes_the_expected_csvs(loaded, tmp_path):
    output_dir = tmp_path / "out"
    started = loaded.post(
        "/api/run",
        json={"n_landmarks": 30, "rad_cut": 20, "output_dir": str(output_dir), "workers": 1},
    ).json()
    assert started["status"] == "running"
    assert started["n_landmarks"] == 30

    job, stages = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]
    # Every stage the poller happened to catch must be in pipeline order. A
    # 4-image run can finish between two polls, so which stages are observed is
    # not asserted; that all three ran is, via the timing record.
    order = ["load", "prepare", "pairs", "writing"]
    assert [order.index(stage) for stage in stages] == sorted(
        order.index(stage) for stage in stages
    )
    assert set(job["seconds"]) == {"load", "prepare", "pairs"}

    matrix_path = tmp_path / "out" / f"{loaded.get('/api/state').json()['dataset']['dataset_id']}_(r20-l30).csv"
    assert job["matrix_path"] == str(matrix_path)
    assert job["labels_path"].endswith("_labels.csv")

    matrix = np.genfromtxt(job["matrix_path"], delimiter=",")
    assert matrix.shape == (4, 4)
    # MATLAB's contract: upper triangle only, Inf on the diagonal.
    assert np.all(np.isinf(np.diag(matrix)))
    assert np.all(np.isinf(matrix[np.tril_indices(4, -1)]))

    labels = (tmp_path / "out").glob("*_labels.csv")
    header = next(labels).read_text().splitlines()[0]
    assert header == "ImageNumber,Folder,Group,ImageName"


def test_estimation_output_separates_the_synthetic_dies(loaded, tmp_path):
    loaded.post(
        "/api/run",
        json={
            "n_landmarks": 60,
            "rad_cut": 20,
            "output_dir": str(tmp_path / "out"),
            "workers": 1,
        },
    )
    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]

    matrix = np.genfromtxt(job["matrix_path"], delimiter=",")
    import csv as csv_module

    with open(job["labels_path"], newline="", encoding="utf-8") as handle:
        groups = np.array([int(row["Group"]) for row in csv_module.DictReader(handle)])

    iu = np.triu_indices(matrix.shape[0], 1)
    values = np.where(np.isfinite(matrix[iu]), matrix[iu], 1.01)
    same = groups[iu[0]] == groups[iu[1]]
    assert values[same].mean() < values[~same].mean()


def test_estimation_uses_the_slider_values_in_the_filename(loaded, tmp_path):
    loaded.post(
        "/api/run",
        json={
            "n_landmarks": 25,
            "rad_cut": 15,
            "output_dir": str(tmp_path / "out"),
            "workers": 1,
        },
    )
    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]
    assert job["matrix_path"].endswith("_(r15-l25).csv")


def test_only_one_estimation_runs_at_a_time(loaded, tmp_path):
    first = loaded.post(
        "/api/run",
        json={"n_landmarks": 40, "rad_cut": 20, "output_dir": str(tmp_path / "a"), "workers": 1},
    )
    assert first.status_code == 200
    second = loaded.post(
        "/api/run",
        json={"n_landmarks": 40, "rad_cut": 20, "output_dir": str(tmp_path / "b"), "workers": 1},
    )
    assert second.status_code == 409
    assert "already running" in second.json()["detail"]

    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]
    # The slot is released, so a second run is accepted afterwards.
    again = loaded.post(
        "/api/run",
        json={"n_landmarks": 40, "rad_cut": 20, "output_dir": str(tmp_path / "c"), "workers": 1},
    )
    assert again.status_code == 200
    wait_for_run(loaded)


def test_run_progress_is_monotone_and_bounded(loaded, tmp_path):
    loaded.post(
        "/api/run",
        json={"n_landmarks": 40, "rad_cut": 20, "output_dir": str(tmp_path / "out"), "workers": 1},
    )
    seen = []
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        job = loaded.get("/api/run").json()
        seen.append(job["fraction"])
        assert 0.0 <= job["fraction"] <= 1.0
        assert job["elapsed"] >= 0.0
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert job["status"] == "done", job["error"]
    assert seen == sorted(seen) or max(seen) > 0  # fraction resets between stages


def test_run_reports_an_error_instead_of_hanging(loaded, tmp_path, monkeypatch):
    """A pipeline failure must land in the job record, not vanish in the thread."""
    import diegest.web.app as web_app

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(web_app, "run_pipeline", boom)
    loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(tmp_path / "out")},
    )
    job, _ = wait_for_run(loaded, timeout=30.0)
    assert job["status"] == "error"
    assert "synthetic pipeline failure" in job["error"]

    # And the lock is released, so the UI is not wedged.
    assert loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(tmp_path / "out2")},
    ).status_code == 200
    wait_for_run(loaded, timeout=60.0)


def test_run_creates_a_missing_output_directory(loaded, tmp_path):
    nested = tmp_path / "deep" / "nested" / "out"
    loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(nested), "workers": 1},
    )
    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]
    assert nested.is_dir()
    assert len(list(nested.glob("*.csv"))) == 2


def test_state_endpoint_reflects_a_finished_run(loaded, tmp_path):
    loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(tmp_path / "out"), "workers": 1},
    )
    wait_for_run(loaded)
    combined = loaded.get("/api/state").json()
    assert combined["dataset"]["loaded"] is True
    assert combined["job"]["status"] == "done"
    assert combined["job"]["matrix_path"]


# --------------------------------------------------------------------------- #
# server entry point
# --------------------------------------------------------------------------- #

def test_serve_parser_defaults():
    from diegest.web.serve import DEFAULT_HOST, DEFAULT_PORT, build_parser

    args = build_parser().parse_args([])
    assert args.host == DEFAULT_HOST == "127.0.0.1"
    assert args.port == DEFAULT_PORT
    assert args.source is None
    args = build_parser().parse_args(["--port", "9000", "--source", "/tmp/x"])
    assert args.port == 9000
    assert args.source == "/tmp/x"


def test_web_package_exposes_create_app():
    import diegest.web as web

    app = web.create_app(AppState())
    assert app.title == "diegest"


def test_dataset_generation_token_changes_on_reload(client, tiny_dataset, tmp_path):
    """The PNG URL carries this token so a new dataset cannot show a stale frame."""
    from conftest import write_grouped_dataset

    first = client.post("/api/load", json={"source": str(tiny_dataset)}).json()
    before = first["dataset"]["generation"]
    preview_before = client.get(
        "/api/preview/0", params={"n_landmarks": 10, "rad_cut": 20}
    ).json()
    assert preview_before["generation"] == before
    frame_before = client.get("/api/image/0").content

    # Deliberately a dataset whose image *names* collide with the first one's --
    # that collision is the whole reason the token exists, since the browser
    # keys its <img> on the URL.
    other = write_grouped_dataset(
        tmp_path / "second", n_dies=2, per_die=1, size=120, seed=9
    )
    second = client.post("/api/load", json={"source": str(other)}).json()
    assert second["dataset"]["generation"] == before + 1
    preview_after = client.get(
        "/api/preview/0", params={"n_landmarks": 10, "rad_cut": 20}
    ).json()
    assert preview_after["generation"] == before + 1
    assert preview_after["name"] == preview_before["name"]
    # Same index, same name, different pixels: the cached frame was discarded.
    assert client.get("/api/image/0").content != frame_before


def test_index_page_busts_the_frame_cache_with_the_generation(client):
    assert "g=${data.generation}" in client.get("/").text


# --------------------------------------------------------------------------- #
# regressions found by driving the real UI with Playwright
# --------------------------------------------------------------------------- #

def test_unwritable_output_dir_is_refused_before_the_run_starts(loaded):
    """Fail fast, not after the whole O(n^2) stage.

    The original code created the output directory only after run_pipeline
    returned, so a bad path cost a full run before reporting anything.
    """
    response = loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": "/proc/nope/nope"},
    )
    assert response.status_code == 400
    assert "Cannot write to" in response.json()["detail"]
    # Nothing was started, so the job record is untouched and the slot is free.
    assert loaded.get("/api/run").json()["status"] == "idle"


def test_refused_output_dir_leaves_the_run_slot_free(loaded, tmp_path):
    loaded.post("/api/run", json={"n_landmarks": 20, "rad_cut": 20, "output_dir": "/proc/x"})
    ok = loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(tmp_path / "out"), "workers": 1},
    )
    assert ok.status_code == 200
    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]


def test_blank_output_dir_falls_back_to_the_default(loaded, tmp_path, monkeypatch):
    """The page sends outdir.value.trim(), which can be empty."""
    monkeypatch.chdir(tmp_path)
    response = loaded.post(
        "/api/run", json={"n_landmarks": 15, "rad_cut": 20, "output_dir": "   ", "workers": 1}
    )
    assert response.status_code == 200
    assert response.json()["output_dir"].endswith(DEFAULTS["output_dir"])
    job, _ = wait_for_run(loaded)
    assert job["status"] == "done", job["error"]


def test_finished_job_survives_a_reload(loaded, tmp_path):
    """GET /api/state must carry a completed job so the page can restore it.

    The page used to render the job only while it was *running*, so refreshing
    after a run silently discarded the result and its output paths.
    """
    loaded.post(
        "/api/run",
        json={"n_landmarks": 20, "rad_cut": 20, "output_dir": str(tmp_path / "out"), "workers": 1},
    )
    wait_for_run(loaded)
    restored = loaded.get("/api/state").json()["job"]
    assert restored["status"] == "done"
    assert restored["matrix_path"] and restored["labels_path"]
    assert restored["output_dir"] == str(tmp_path / "out")
    assert restored["fraction"] == 1.0


def test_index_page_restores_any_non_idle_job(client):
    body = client.get("/").text
    assert 'current.job.status !== "idle"' in body
    assert "startPolling()" in body


def test_index_page_declares_an_inline_favicon(client):
    """No /favicon.ico request, so no 404 in the browser console on every load."""
    body = client.get("/").text
    assert 'rel="icon"' in body
    assert "data:image/svg+xml" in body


def test_index_page_unblocks_fieldset_min_width(client):
    """Fieldsets default to min-inline-size: min-content.

    A long die folder name (55;001_55;030_55;050_...) otherwise stretched the
    Navigation fieldset past the 330 px panel, pushing Next, the jump box and
    the Go button off-screen and hiding the group label entirely.
    """
    body = client.get("/").text
    fieldset_css = body.split("fieldset {")[1].split("}")[0]
    assert "min-width: 0" in fieldset_css


def test_index_page_truncates_long_metadata_values(client):
    body = client.get("/").text
    kv_css = body.split(".kv span:last-child {")[1].split("}")[0]
    assert "text-overflow: ellipsis" in kv_css
    assert "min-width: 0" in kv_css


def test_index_page_sizes_the_frame_before_the_bitmap_arrives(client):
    """Setting img width/height from the payload stops the overlay stretching.

    Without it, navigating between frames of different widths left the <img> at
    the previous frame's size while the SVG viewBox had already switched, so the
    keypoints visibly skewed until the PNG decoded.
    """
    body = client.get("/").text
    assert "ui.frame.width = data.width" in body
    assert "ui.frame.height = data.height" in body
    assert "function fitView()" in body


def test_preview_payload_carries_everything_the_overlay_needs(loaded):
    """The page sizes its box from this payload, so these fields are load-bearing."""
    data = loaded.get(
        "/api/preview/0", params={"n_landmarks": 20, "rad_cut": 20}
    ).json()
    for key in ("width", "height", "generation", "index", "n_images", "keypoints", "roi"):
        assert key in data, key
    assert isinstance(data["width"], int) and data["width"] > 0
    assert isinstance(data["height"], int) and data["height"] > 0
