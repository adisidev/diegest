"""Dataset loading.

Ports ``matlab/data/load_image_dataset.m`` (schema MAT files, v7.3 = HDF5) and
``matlab/pipeline/helper_functions/read_grouped_images.m`` (a directory tree of
JPEGs, one subfolder per die).

The schema is documented in ``data/README.md``. HDF5 stores MATLAB arrays with
the dimensions reversed, so every pixel array is transposed on read; MATLAB char
arrays arrive as ``uint16`` code-point vectors.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["CoinImage", "load_image_dataset", "read_grouped_images", "load_images"]

_ACCEPTED_SUFFIXES = {".jpg"}

# MATLAB rgb2gray coefficients (R2021b, ITU-R BT.601 derived), matching
# scripts/export_grouped_images.py.
_RGB2GRAY = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])


@dataclass
class CoinImage:
    """One dataset entry, mirroring the MATLAB ``images`` struct array element."""

    im: np.ndarray  # float64 in [0, 1], shape (rows, cols)
    name: str
    folder: str
    group: int
    sha256: str = ""


def _h5_string(handle, ref) -> str:
    raw = np.asarray(handle[ref]).ravel()
    return "".join(chr(int(c)) for c in raw)


def load_image_dataset(mat_path: str | Path) -> list[CoinImage]:
    """MATLAB ``load_image_dataset(mat_path)``.

    Returns the images in stored order with pixels converted to ``double(...) / 255``,
    exactly as the MATLAB loader does.
    """
    import h5py

    mat_path = Path(mat_path)
    with h5py.File(mat_path, "r") as handle:
        required = (
            "image_data",
            "filenames",
            "folders",
            "group_labels",
            "dataset_metadata",
            "sha256",
        )
        missing = [name for name in required if name not in handle]
        if missing:
            raise ValueError(
                f"{mat_path} is not a diegest image dataset; missing {', '.join(missing)}"
            )

        image_refs = np.asarray(handle["image_data"]).ravel()
        name_refs = np.asarray(handle["filenames"]).ravel()
        folder_refs = np.asarray(handle["folders"]).ravel()
        sha_refs = np.asarray(handle["sha256"]).ravel()
        groups = np.asarray(handle["group_labels"]).ravel()

        n = image_refs.size
        if not (name_refs.size == folder_refs.size == sha_refs.size == groups.size == n):
            raise ValueError("Image and metadata arrays must have equal lengths.")

        images: list[CoinImage] = []
        for i in range(n):
            pixels = np.asarray(handle[image_refs[i]])
            if pixels.dtype != np.uint8 or pixels.ndim != 2:
                raise ValueError(f"image_data[{i}] is not 2-D uint8.")
            # HDF5 stores MATLAB arrays transposed.
            pixels = pixels.T
            images.append(
                CoinImage(
                    im=pixels.astype(np.float64) / 255.0,
                    name=_h5_string(handle, name_refs[i]),
                    folder=_h5_string(handle, folder_refs[i]),
                    group=int(groups[i]),
                    sha256=_h5_string(handle, sha_refs[i]),
                )
            )
    return images


def _to_grayscale(path: Path) -> np.ndarray:
    """MATLAB ``imread`` followed by ``rgb2gray`` when the source is colour."""
    from PIL import Image

    with Image.open(path) as handle:
        if handle.mode == "P":
            handle = handle.convert("RGB")
        if handle.mode in ("RGB", "RGBA", "CMYK", "YCbCr"):
            if handle.mode != "RGB":
                handle = handle.convert("RGB")
            rgb = np.asarray(handle, dtype=np.float64)
            gray = np.floor(np.einsum("ijk,k->ij", rgb, _RGB2GRAY) + 0.5)
            return np.clip(gray, 0, 255).astype(np.uint8)
        if handle.mode == "L":
            return np.asarray(handle, dtype=np.uint8)
        raise ValueError(f"Unsupported image mode {handle.mode}: {path}")


def read_grouped_images(root: str | Path) -> list[CoinImage]:
    """MATLAB ``read_grouped_images(readDirectory)``.

    MATLAB's ``dir(fullfile(root, '**/*.jpg'))`` walks directories in sorted
    order, so we sort by relative path. ``group`` is the 1-based index of the
    relative folder among the sorted unique folders, matching MATLAB's
    ``unique({images.folder})``.
    """
    root = Path(root).resolve()
    paths = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _ACCEPTED_SUFFIXES),
        key=lambda p: str(p.relative_to(root)),
    )
    if not paths:
        raise ValueError(f"No .jpg images found under {root}")

    entries = []
    for path in paths:
        folder = str(path.parent.relative_to(root))
        if folder == ".":
            folder = ""
        entries.append((path, folder))

    folder_order = sorted({folder for _, folder in entries})
    label_of = {folder: i + 1 for i, folder in enumerate(folder_order)}

    return [
        CoinImage(
            im=_to_grayscale(path).astype(np.float64) / 255.0,
            name=path.name,
            folder=folder,
            group=label_of[folder],
        )
        for path, folder in entries
    ]


def load_images(
    data_mat: str | Path | None = None, image_dir: str | Path | None = None
) -> list[CoinImage]:
    """Dispatch on which source was configured, like the top of ``main.m``."""
    if data_mat:
        return load_image_dataset(data_mat)
    if image_dir:
        return read_grouped_images(image_dir)
    raise ValueError("Set either a dataset MAT file or a grouped image directory.")


def normalise_name(name: str) -> str:
    """Unicode-normalise a filename for cross-platform comparison."""
    return unicodedata.normalize("NFC", name)
