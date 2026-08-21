"""Server-side state for the interactive preview and the estimation run.

This is a single-user local tool, so state is a module-level singleton guarded by
a lock rather than anything session-scoped.

The design point worth knowing: preprocessing (crop, resize, TV, CLAHE, TV) is
independent of ``n_landmarks`` and ``rad_cut``, whereas landmark selection is
not. So the preprocessed image is cached per image index and reused across every
slider move, and only :func:`diegest.landmarks.get_landmarks` re-runs. That is
what makes a slider drag feel live: preprocessing a coin costs tens of
milliseconds and decoding the source JPEG or MAT entry more, but landmarking 300
keypoints is ~120 ms. MATLAB's App Designer version recomputed landmarks for
*every* image in the dataset on each parameter change, which is why it had a
"Calculate Keypoints" button and a progress dialog instead of sliders.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..dataset import CoinImage, load_images
from ..landmarks import LandmarkKernels, get_landmarks, laplace_weights
from ..pipeline import PipelineConfig, PreprocessParams
from ..preprocess import preprocess_image

__all__ = ["AppState", "DatasetNotLoaded", "EstimationBusy", "STATE"]

# Enough to keep browsing responsive without holding a whole dataset of
# preprocessed float32 frames (each is ~380 x 400 x 4 bytes, so ~600 kB).
PREPROCESS_CACHE_SIZE = 64


class DatasetNotLoaded(RuntimeError):
    """Raised when a preview or run is requested before a dataset is loaded."""


class EstimationBusy(RuntimeError):
    """Raised when an estimation is requested while one is already running."""


@dataclass
class EstimationJob:
    """Progress record for the background estimation, polled by the browser."""

    status: str = "idle"          # idle | running | done | error
    stage: str = ""               # load | prepare | pairs | writing
    done: int = 0
    total: int = 0
    started: float = 0.0
    finished: float = 0.0
    n_landmarks: int = 0
    rad_cut: float = 0.0
    output_dir: str = ""
    matrix_path: str = ""
    labels_path: str = ""
    error: str = ""
    seconds: dict[str, float] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        elapsed = (self.finished or now) - self.started if self.started else 0.0
        rate = self.done / elapsed if elapsed > 0 and self.done else 0.0
        remaining = (self.total - self.done) / rate if rate > 0 else None
        return {
            "status": self.status,
            "stage": self.stage,
            "done": self.done,
            "total": self.total,
            "fraction": (self.done / self.total) if self.total else 0.0,
            "elapsed": round(elapsed, 1),
            "eta": None if remaining is None else round(remaining, 1),
            "n_landmarks": self.n_landmarks,
            "rad_cut": self.rad_cut,
            "output_dir": self.output_dir,
            "matrix_path": self.matrix_path,
            "labels_path": self.labels_path,
            "error": self.error,
            "seconds": {k: round(v, 2) for k, v in self.seconds.items()},
        }


class AppState:
    """Loaded dataset, preprocessed-image cache, and the estimation job record."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._run_lock = threading.Lock()
        self.source: str = ""
        self.source_kind: str = ""        # "mat" | "dir"
        self.dataset_id: str = ""
        self.images: list[CoinImage] = []
        # Bumped on every load. The browser appends it to the PNG URL so that
        # loading a different dataset does not show the previous one's cached
        # frame at the same index.
        self.generation: int = 0
        self._cache: dict[int, np.ndarray] = {}
        self._cache_order: list[int] = []
        self._kernels: LandmarkKernels | None = None
        self._params = PreprocessParams()
        self.job = EstimationJob()

    # -- dataset ---------------------------------------------------------- #

    def load(self, source: str) -> dict[str, Any]:
        """Load a schema MAT file or a grouped image directory.

        The path is resolved and classified here rather than in the route so the
        error messages stay in one place.
        """
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"No such file or directory: {path}")

        if path.is_dir():
            kind = "dir"
            images = load_images(image_dir=str(path))
        elif path.suffix.lower() == ".mat":
            kind = "mat"
            images = load_images(data_mat=str(path))
        else:
            raise ValueError(
                f"{path} is neither a directory of images nor a .mat dataset file"
            )

        with self._lock:
            self.source = str(path)
            self.source_kind = kind
            self.dataset_id = path.stem if kind == "mat" else path.name
            self.images = images
            self.generation += 1
            self._cache.clear()
            self._cache_order.clear()
        return self.info()

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": bool(self.images),
                "source": self.source,
                "source_kind": self.source_kind,
                "dataset_id": self.dataset_id,
                "n_images": len(self.images),
                "n_groups": len({i.group for i in self.images}) if self.images else 0,
                "generation": self.generation,
            }

    def image_meta(self, index: int) -> dict[str, Any]:
        image = self._image(index)
        with self._lock:
            n = len(self.images)
        return {
            "index": index,
            "n_images": n,
            "name": image.name,
            "folder": image.folder,
            "group": image.group,
        }

    def _image(self, index: int) -> CoinImage:
        with self._lock:
            if not self.images:
                raise DatasetNotLoaded("Load a dataset first.")
            if not 0 <= index < len(self.images):
                raise IndexError(
                    f"Image index {index} out of range (0..{len(self.images) - 1})"
                )
            return self.images[index]

    # -- preview ---------------------------------------------------------- #

    def preprocessed(self, index: int) -> np.ndarray:
        """The cached preprocessing chain output for one image."""
        image = self._image(index)
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache_order.remove(index)
                self._cache_order.append(index)
                return cached

        # Computed outside the lock: it is the slow part and is idempotent, so a
        # duplicate computation under concurrent requests is harmless.
        prepared = preprocess_image(image.im, self._params)

        with self._lock:
            self._cache[index] = prepared
            self._cache_order.append(index)
            while len(self._cache_order) > PREPROCESS_CACHE_SIZE:
                evicted = self._cache_order.pop(0)
                self._cache.pop(evicted, None)
        return prepared

    def preview(self, index: int, n_landmarks: int, rad_cut: float) -> dict[str, Any]:
        """Preprocessed image plus keypoints for the given slider values.

        The returned ``keypoints`` are ``(x, y)`` pairs in the *displayed* image's
        pixel coordinates, which is the Laplacian-weight coordinate frame the
        MATLAB app plotted into as well (see the one-pixel-offset note in the
        top-level README). ``roi`` describes the ``rad_cut`` disc so the browser
        can draw exactly what the mask excludes.
        """
        prepared = self.preprocessed(index)
        if self._kernels is None:
            self._kernels = LandmarkKernels(self._params.length_scale, self._params.c)

        t0 = time.monotonic()
        landmarks = get_landmarks(prepared, n_landmarks, self._kernels, rad_cut)
        elapsed = time.monotonic() - t0

        weight_rows, weight_cols = laplace_weights(prepared).shape
        radius = (min(weight_rows, weight_cols) - rad_cut) / 2.0

        meta = self.image_meta(index)
        meta.update(
            {
                "generation": self.generation,
                "width": int(prepared.shape[1]),
                "height": int(prepared.shape[0]),
                "n_landmarks": int(landmarks.shape[0]),
                "rad_cut": rad_cut,
                # (col, row) -> (x, y) for the browser.
                "keypoints": [[int(c), int(r)] for r, c in landmarks],
                "roi": {
                    # get_KWtrace builds its mask on the Laplacian-weight array,
                    # whose 1-based centre is (cols/2, rows/2).
                    "cx": weight_cols / 2.0,
                    "cy": weight_rows / 2.0,
                    "radius": max(radius, 0.0),
                    "degenerate": radius <= 0.0,
                },
                "landmark_ms": round(elapsed * 1000.0, 1),
            }
        )
        return meta

    def preview_png(self, index: int) -> bytes:
        """The preprocessed image encoded as an 8-bit greyscale PNG."""
        import io

        from PIL import Image

        prepared = self.preprocessed(index)
        eight_bit = np.rint(np.clip(prepared, 0.0, 1.0) * 255.0).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(eight_bit, mode="L").save(buffer, format="PNG", optimize=False)
        return buffer.getvalue()

    # -- estimation ------------------------------------------------------- #

    def build_config(
        self, n_landmarks: int, rad_cut: float, workers: int | None = None
    ) -> PipelineConfig:
        """A PipelineConfig for the loaded dataset -- the same object the CLI builds."""
        with self._lock:
            if not self.images:
                raise DatasetNotLoaded("Load a dataset first.")
            source, kind, dataset_id = self.source, self.source_kind, self.dataset_id
        return PipelineConfig(
            data_mat=source if kind == "mat" else None,
            image_dir=source if kind == "dir" else None,
            dataset_id=dataset_id,
            n_landmarks=n_landmarks,
            rad_cut=rad_cut,
            workers=workers,
        )

    def try_acquire_run(self) -> bool:
        """Non-blocking claim on the single estimation slot."""
        return self._run_lock.acquire(blocking=False)

    def release_run(self) -> None:
        try:
            self._run_lock.release()
        except RuntimeError:
            pass


STATE = AppState()
