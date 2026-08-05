# Datasets

`data/mat/` contains six die-labeled grayscale image datasets of Neronian
denarii, stored via Git LFS as MATLAB v7.3 MAT files in the diegest dataset
schema:

| File | Coin face | Images | Dies |
| --- | --- | ---: | ---: |
| `nero_obverse.mat` | Obverse | 1,606 | 303 |
| `nero_reverse_ric53.mat` | Reverse, RIC I² 53 | 586 | 171 |
| `nero_reverse_ric55.mat` | Reverse, RIC I² 55 | 130 | 35 |
| `nero_reverse_ric57.mat` | Reverse, RIC I² 57 | 112 | 20 |
| `nero_reverse_ric60.mat` | Reverse, RIC I² 60 | 532 | 167 |
| `nero_reverse_ric62.mat` | Reverse, RIC I² 62 | 243 | 55 |

Obverses form a single set because the mint routinely combined obverse dies
with reverse dies of several types; reverse dies are type-specific and are
grouped by *RIC* I² number.

Die labels follow the grouped-folder convention: images that share a relative
source folder share a die. A group folder named after several coin identifiers
holds the coins struck from one die; a `single_<id>` folder holds a die
represented by a single surviving coin image.

## Schema

Each MAT file (v7.3, HDF5-based, readable by MATLAB and `h5py`/`hdf5storage`)
contains:

| Variable | Meaning |
| --- | --- |
| `image_data` | n×1 cell of 2-D grayscale `uint8` arrays at source resolution |
| `filenames` | n×1 source basenames |
| `folders` | n×1 relative group folder per image |
| `group_labels` | n×1 positive numeric die labels (sorted folder order) |
| `sha256` | n×1 SHA-256 of each original source photograph |
| `dataset_metadata` | Dataset ID, schema version, counts, relative paths, conversion details |

Load a dataset into the pipeline's image struct with
`matlab/data/load_image_dataset.m`; validate structure and counts with
`matlab/data/validate_image_dataset.m`. New datasets in the same schema can be
produced with `matlab/data/export_grouped_images.m` (MATLAB) or
`scripts/export_grouped_images.py` (Python, no MATLAB required). RGB source
images are converted with MATLAB `rgb2gray` (ITU-R BT.601 luminance); pixels
are otherwise unmodified.

## Image rights

The grayscale arrays are numerical representations of coin photographs and can
be rendered back into images. They are provided for research and replication
purposes. Rights to the underlying photographs remain with their respective
holders; the software license does not extend to the image content. If you
redistribute derived versions of these data, preserve this notice.
