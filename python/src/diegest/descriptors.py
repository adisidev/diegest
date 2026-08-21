"""SIFT descriptors at the fixed GP keypoints.

Port of ``matlab/pipeline/helper_functions/calculate_descriptors.m``, which calls

    fci = [landmarks(2,:); landmarks(1,:); nhd_sz_vec; est_or_vec]
    [f, d] = vl_sift(im, 'frames', fci)

i.e. VLFeat is used purely as a local-gradient descriptor at our own keypoints,
never as a detector. Each frame is ``(x, y, sigma, theta)`` with ``x`` the column
index, ``y`` the row index, ``sigma = nhd_size = 3`` and ``theta = 0``.

VLFeat -> OpenCV conventions
----------------------------
There is no VLFeat binding here, so ``cv2.SIFT.compute`` runs on explicitly
constructed ``cv2.KeyPoint`` objects. The conventions that had to be reconciled:

* **Orientation.** The MATLAB comment claims a zero fourth row makes VLFeat
  "estimate the orientation as well", but ``vl_sift`` only recomputes
  orientations when the ``'Orientations'`` option is passed, which it is not.
  The reported runs therefore used *upright* SIFT with ``theta = 0``, and we set
  ``KeyPoint.angle = 0``. (OpenCV internally uses ``360 - angle``, which is the
  same thing at 0; the two libraries also measure angle in opposite senses, so
  any non-zero value would have needed flipping.)
* **Scale.** VLFeat's descriptor spatial bin width is ``magnif * sigma`` with
  ``magnif = 3``, so ``sigma = 3`` gives 9-pixel bins. OpenCV's bin width is
  ``SIFT_DESCR_SCL_FCTR * size / 2 = 3 * size / 2``, so ``KeyPoint.size = 2 * sigma``
  reproduces the same support region.
* **Pyramid level.** VLFeat picks the Gaussian-scale-space level nearest the
  frame's ``sigma``, so the gradients are measured on an image smoothed to
  ``sigma ~ 3``. OpenCV's ``compute`` selects the level from ``KeyPoint.octave``
  (packed as ``octave | layer << 8``); layer 3 of octave 0 has
  ``1.6 * 2^(3/3) = 3.2``, the closest match. Layer 0 would only be smoothed to
  1.6 and gave measurably worse parity, so we default to layer 3.
* **Coordinates.** VLFeat's MEX subtracts 1 from the MATLAB frame coordinates to
  get 0-based pixel positions. MATLAB passes 1-based indices into the Laplacian
  weight array, so the 0-based pixel position equals the 0-based index into that
  array -- which is what :func:`diegest.landmarks.get_landmarks` returns. See the
  note in that module about the resulting one-pixel offset.
* **Descriptor scaling.** Both libraries L2-normalise, clamp components at 0.2,
  renormalise, then scale by 512 and saturate to 0-255. VLFeat returns ``uint8``,
  OpenCV ``float32`` holding the same integers, so descriptor distances are
  directly comparable. The 4x4x8 bin *ordering* differs, but only descriptors
  produced by the same implementation are ever compared.
* **Input depth.** ``vl_sift`` takes a single-precision image; OpenCV's SIFT only
  accepts ``CV_8U``, so the preprocessed float image is quantised to 8 bits
  (``round(clip(im, 0, 1) * 255)``). Descriptors are contrast-normalised, so the
  scale change is immaterial; the 256-level quantisation is a genuine (small)
  difference from the MATLAB run and is listed in the README.
"""

from __future__ import annotations

import numpy as np

__all__ = ["SiftParams", "compute_descriptors"]

_VLFEAT_MAGNIF = 3.0
_OPENCV_DESCR_SCL_FCTR = 3.0


class SiftParams:
    """Descriptor-stage settings (``nhd_size`` in ``main.m`` plus OpenCV mapping)."""

    __slots__ = ("nhd_size", "layer", "angle")

    def __init__(self, nhd_size: float = 3.0, layer: int = 3, angle: float = 0.0) -> None:
        self.nhd_size = nhd_size
        self.layer = layer
        self.angle = angle

    @property
    def keypoint_size(self) -> float:
        """OpenCV keypoint diameter giving VLFeat's ``magnif * sigma`` bin width."""
        return 2.0 * _VLFEAT_MAGNIF / _OPENCV_DESCR_SCL_FCTR * self.nhd_size

    @property
    def octave_field(self) -> int:
        """OpenCV's packed ``octave | layer << 8`` (octave 0, chosen layer)."""
        return (self.layer << 8) & 0xFFFFFFFF


def compute_descriptors(
    im: np.ndarray, landmarks: np.ndarray, params: SiftParams | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``vl_sift(im, 'frames', fci)`` for one image.

    Parameters
    ----------
    im:
        The preprocessed float32 image.
    landmarks:
        ``(n, 2)`` array of 0-based ``(row, col)`` keypoint positions.

    Returns
    -------
    frames:
        ``(n, 2)`` float array of ``(x, y)`` keypoint coordinates, the analogue of
        the first two rows of VLFeat's ``f``. Only ``x`` and ``y`` are ever used
        downstream (``prematches_for_descriptors`` slices ``1:2``).
    descriptors:
        ``(n, 128)`` float32 array with values in 0-255.
    """
    import cv2

    if params is None:
        params = SiftParams()

    sift = cv2.SIFT_create()
    size = params.keypoint_size
    octave = params.octave_field
    keypoints = [
        cv2.KeyPoint(
            x=float(col),
            y=float(row),
            size=size,
            angle=float(params.angle),
            response=0.0,
            octave=octave,
            class_id=-1,
        )
        for row, col in landmarks
    ]

    image = np.ascontiguousarray(
        np.rint(np.clip(np.asarray(im, dtype=np.float64), 0.0, 1.0) * 255.0),
        dtype=np.uint8,
    )
    returned, descriptors = sift.compute(image, keypoints)

    if descriptors is None or len(returned) != len(keypoints):
        # OpenCV silently drops keypoints whose descriptor support falls outside
        # the image. Rebuild a full-length array so landmark indices stay aligned
        # with the MATLAB frame ordering; dropped rows get a zero descriptor,
        # which simply never wins a ratio test.
        frames = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float64)
        full = np.zeros((len(keypoints), 128), dtype=np.float32)
        if descriptors is not None:
            lookup = {(round(kp.pt[0], 4), round(kp.pt[1], 4)): i for i, kp in enumerate(keypoints)}
            for j, kp in enumerate(returned):
                i = lookup.get((round(kp.pt[0], 4), round(kp.pt[1], 4)))
                if i is not None:
                    full[i] = descriptors[j]
        return frames, full

    frames = np.array([[kp.pt[0], kp.pt[1]] for kp in returned], dtype=np.float64)
    return frames, np.asarray(descriptors, dtype=np.float32)
