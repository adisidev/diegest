# MAT image dataset schema

`export_grouped_images` recursively reads grouped source folders without changing
them. Supported extensions are JPG/JPEG, PNG, TIFF, and BMP, case-insensitively.
Files are sorted by case-folded relative path with the original relative path as
a tie-breaker. Relative parent folders define numeric groups in sorted order.
Byte-identical duplicate files are skipped with a warning, keeping the first
occurrence in sorted order.

The v7.3 MAT file contains:

| Variable | Meaning |
| --- | --- |
| `image_data` | Cell column of 2-D grayscale `uint8` arrays at source resolution |
| `filenames` | Sorted source basenames |
| `folders` | Relative group folder for every image (`.` for the root) |
| `group_labels` | Positive numeric labels corresponding to sorted folders |
| `sha256` | SHA-256 of each original source file |
| `dataset_metadata` | Dataset ID, schema/version, counts, paths, conversion, timestamp |

RGB conversion uses MATLAB `rgb2gray`, indexed images use `ind2gray`, and integer
conversion uses `im2uint8`.
`load_image_dataset` validates the schema and only then converts pixels to
`double` in `[0,1]` while constructing the struct expected by the dissimilarity
pipeline. Stored pixels and metadata remain unchanged.

From the repository root in MATLAB:

```matlab
addpath('matlab/pipeline/helper_functions', 'matlab/data')
export_grouped_images('path/to/grouped/source', ...
    'data/mat/my_coins.mat', 'my_coins')
validate_image_dataset('data/mat/my_coins.mat')
```

`scripts/export_grouped_images.py` produces the same schema from Python for
machines without MATLAB.

A grayscale MAT representation is reconstructable image content. Distribution
permissions and source-image copyright still apply even though color is removed.
