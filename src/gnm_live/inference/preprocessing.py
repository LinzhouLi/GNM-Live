"""ROI and observation convention of the GNM v4 single-person video fitter."""

from functools import cache

import cv2
import numpy as np
import torch

from gnm_live.cuda.bindings import launch
from gnm_live.geometry.landmarks import neck_and_back_masks

EXPAND = 1.2
GLR_SIDE = 448
GMR_SIDE = 252
TARGET_SCALE = 25_000.0


def camera_matrix(width, height, *, gmr):
    # The GMR direct path uses a 60 degree diagonal FOV. The online fitting
    # tracker initializes f from the long side and optimizes it on frame 0.
    f = np.hypot(width, height) * (np.sqrt(3) / 2) if gmr else max(width, height)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float32)


def box_transform(box, side):
    """Square with aspect-fit followed by 20% expansion, including out-of-frame area."""
    lo, hi = box[:2], box[2:]
    span = hi - lo
    edge = float(span.max())
    if not np.isfinite(edge) or edge < 1:
        raise ValueError("Invalid face rectangle")
    corner = lo + span * 0.5 - np.float32(edge * 0.5)
    center = corner + np.float32(edge * 0.5)
    outer = np.float32(edge * EXPAND)
    origin = center - outer * 0.5
    scale = np.float32(side / outer)
    shift = -origin * scale
    return np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], np.float32)


def extract_crop(bgr, box, *, gmr=False):
    """Independent OpenCV reference for both networks."""
    side = GMR_SIDE if gmr else GLR_SIDE
    transform = box_transform(box, side)
    scale = float(transform[0, 0]) * 2
    matrix = transform
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        matrix = transform @ np.diag([1 / scale, 1 / scale, 1.0])
    crop = cv2.warpAffine(
        bgr,
        matrix,
        (side, side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), transform


def _square_roi(box, side):
    span = box[2:] - box[:2]
    edge = span.amax().clamp_min(1.0)
    center = (box[:2] + span * 0.5 - edge * 0.5) + edge * 0.5
    outer = edge * EXPAND
    return torch.cat((center - outer * 0.5, (side / outer).reshape(1)))


def glr_roi(box):
    return _square_roi(box, GLR_SIDE)


def crop_gpu(bgr, roi):
    rgb = bgr.new_empty((1, GLR_SIDE, GLR_SIDE, 3))
    launch("roi", "crop", bgr, bgr.shape[1], bgr.shape[0], roi, rgb)
    return rgb


@cache
def _box_mask(device):
    """Keep the mask alive across CUDA graph replays on this device."""
    neck, _ = neck_and_back_masks()
    return torch.tensor(~neck, dtype=torch.uint8, device=device)


def gmr_crop_gpu(bgr, box, camera):
    """Sample the GLR box with RGB zero padding and transform the GMR intrinsics on device.

    Keep the original model's 60 degree diagonal calibration separate from
    the estimated focal length used by the GN backend.
    """
    roi = _square_roi(box, GMR_SIDE)
    rgb = bgr.new_empty((1, GMR_SIDE, GMR_SIDE, 3))
    launch("roi", "crop_gmr", bgr, bgr.shape[1], bgr.shape[0], roi, rgb)
    # The affine transform is defined in float32. Match the OpenCV reference's
    # double precision product with K before converting back for the network.
    scale = roi[2]
    shift = -roi[:2] * scale
    top = camera[:2].double() * scale.double()
    top[:, 2].add_(shift)
    return rgb, torch.cat((top.float(), camera[2:]), dim=0).unsqueeze(0)


def fused_observations(xy, variance, roi, width, height):
    """Recover input pixels, confidence and the next head box in a single CUDA block."""
    if xy.shape != (1, 729, 2) or variance.shape != (1, 729, 1) or roi.shape != (3,):
        raise ValueError("Expected the full GLR-Large outputs and one crop transform")
    if any(x.dtype != torch.float32 for x in (xy, variance, roi)):
        raise TypeError("GLR observations must be FP32")
    pixels, weights, box, raw, sigmas = [
        xy.new_empty(shape) for shape in ((729, 2), (729,), (4,), (729, 2), (729,))
    ]
    launch(
        "observations",
        "observations_masked",
        xy,
        variance,
        roi,
        _box_mask(xy.device),
        width,
        height,
        TARGET_SCALE,
        pixels,
        weights,
        box,
        raw,
        sigmas,
    )
    return pixels, weights, box, raw, sigmas
