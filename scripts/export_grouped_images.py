#!/usr/bin/env python3
"""Export recursively grouped images to the diegest MAT schema without MATLAB.

Python counterpart of matlab/data/export_grouped_images.m producing the same
v7.3 (HDF5) schema readable by matlab/data/load_image_dataset.m:

    image_data       n-by-1 cell of 2-D grayscale uint8 arrays (source resolution)
    filenames        n-by-1 cell of char (source basenames)
    folders          n-by-1 cell of char (relative group folder, '.' for root)
    group_labels     n-by-1 double, 1-based index into sorted unique folders
    sha256           n-by-1 cell of char (SHA-256 of the original source file)
    dataset_metadata scalar struct (schema, counts, paths, conversion, exporter)

Differences from the MATLAB exporter are recorded in dataset_metadata: images
are decoded with Pillow rather than MATLAB imread, and RGB conversion applies
the same ITU-R BT.601 coefficients used by MATLAB rgb2gray with round-half-up.
JPEG decoding is expected to agree with MATLAB (both use libjpeg-turbo), but
bitwise parity with a MATLAB-produced file is not asserted.

Byte-identical duplicate files (same SHA-256) are skipped with a warning,
keeping the first occurrence in sorted order.

Usage:
    python export_grouped_images.py SOURCE_DIR OUTPUT_MAT DATASET_ID

Requires: numpy<2, pillow, hdf5storage (writes MATLAB v7.3 files).
"""

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

import hdf5storage

ACCEPTED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# MATLAB rgb2gray coefficients (R2021b, ITU-R BT.601 derived).
RGB2GRAY = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])


def to_grayscale_uint8(path):
    with Image.open(path) as im:
        if im.mode == "P":
            im = im.convert("RGB")
        if im.mode in ("RGB", "RGBA", "CMYK", "YCbCr"):
            if im.mode != "RGB":
                im = im.convert("RGB")
            rgb = np.asarray(im, dtype=np.float64)
            # einsum instead of @: Accelerate BLAS raises spurious FP warnings
            gray = np.floor(np.einsum("ijk,k->ij", rgb, RGB2GRAY) + 0.5)
            return np.clip(gray, 0, 255).astype(np.uint8)
        if im.mode == "L":
            return np.asarray(im, dtype=np.uint8)
        if im.mode in ("I", "I;16", "F"):
            arr = np.asarray(im, dtype=np.float64)
            peak = 65535.0 if im.mode.startswith("I") else 1.0
            return np.clip(np.floor(arr / peak * 255.0 + 0.5), 0, 255).astype(np.uint8)
        raise ValueError(f"Unsupported image mode {im.mode}: {path}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cellstr(values):
    out = np.empty((len(values), 1), dtype=object)
    for i, value in enumerate(values):
        out[i, 0] = str(value)
    return out


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    source_dir = Path(sys.argv[1]).resolve()
    output_mat = Path(sys.argv[2])
    dataset_id = sys.argv[3]
    if not source_dir.is_dir():
        sys.exit(f"Source directory does not exist: {source_dir}")

    paths = [
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in ACCEPTED
    ]
    if not paths:
        sys.exit(f"No supported images found under {source_dir}")
    relative = [str(p.relative_to(source_dir)) for p in paths]
    order = sorted(range(len(paths)), key=lambda i: (relative[i].lower(), relative[i]))
    paths = [paths[i] for i in order]
    relative = [relative[i] for i in order]

    seen = {}
    kept_paths, kept_relative = [], []
    for path, rel in zip(paths, relative):
        digest = file_sha256(path)
        if digest in seen:
            print(f"  skipping {rel}: byte-identical to {seen[digest]}", flush=True)
            continue
        seen[digest] = rel
        kept_paths.append((path, digest))
        kept_relative.append(rel)
    paths, relative = kept_paths, kept_relative

    n = len(paths)
    image_data = np.empty((n, 1), dtype=object)
    filenames, folders, hashes = [], [], []
    for i, (path, digest) in enumerate(paths):
        image_data[i, 0] = to_grayscale_uint8(path)
        filenames.append(path.name)
        parent = str(path.parent.relative_to(source_dir))
        folders.append(parent if parent else ".")
        hashes.append(digest)
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n} images", flush=True)

    group_names = sorted(set(folders))
    label_of = {name: k + 1 for k, name in enumerate(group_names)}
    group_labels = np.array([[float(label_of[f])] for f in folders])

    dataset_metadata = {
        "schema_name": "diegest.image-dataset",
        "schema_version": "1.0.0",
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "image_count": float(n),
        "group_count": float(len(group_names)),
        "group_names": cellstr(group_names),
        "relative_paths": cellstr(relative),
        "grayscale_conversion": (
            "Python Pillow decode; MATLAB rgb2gray BT.601 coefficients; "
            "round half up"
        ),
        "pixel_storage": "grayscale uint8 at source resolution",
        "exporter": "scripts/export_grouped_images.py",
    }

    output_mat.parent.mkdir(parents=True, exist_ok=True)
    hdf5storage.savemat(
        str(output_mat),
        {
            "image_data": image_data,
            "filenames": cellstr(filenames),
            "folders": cellstr(folders),
            "group_labels": group_labels,
            "dataset_metadata": dataset_metadata,
            "sha256": cellstr(hashes),
        },
        format="7.3",
        truncate_existing=True,
        store_python_metadata=False,
        matlab_compatible=True,
        compress=True,
    )
    print(f"Exported {n} images in {len(group_names)} groups to {output_mat}")


if __name__ == "__main__":
    main()
