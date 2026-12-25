"""Indexed offline observations and filters for independent detections."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Measurements:
    """CPU arrays indexed by [frame, view], with one GMR seed per time point.

    Cameras use the same packed convention as geometry.Observations. Retain
    missing views in the original index space, even when fitting a subset.
    """

    frame_ids: np.ndarray
    camera_ids: np.ndarray
    cameras: np.ndarray
    status: np.ndarray
    confidence: np.ndarray
    pixels: np.ndarray
    weights: np.ndarray
    identity: np.ndarray
    seed: np.ndarray


def epipolar_inliers(cameras, pixels, weights):
    """Vote using median symmetric point-to-epipolar-line distance in pixels."""
    # Sample the same landmark IDs across cameras. Never use zero-filled points.
    xy = pixels[:, ::6]
    present = weights[:, ::6] > 0
    a, b = np.triu_indices(len(cameras), 1)
    r = cameras[:, :9].reshape(-1, 3, 3).astype(float)
    t = cameras[:, 9:12].astype(float)
    inv = np.broadcast_to(np.eye(3), r.shape).copy()
    inv[:, [0, 1], [0, 1]] = 1 / cameras[:, 12:14]
    inv[:, :2, 2] = -cameras[:, 14:] / cameras[:, 12:14]
    rotation = r[b] @ r[a].transpose(0, 2, 1)
    offset = t[b] - (rotation @ t[a, :, None]).squeeze(-1)
    skew = np.cross(offset[:, None], np.eye(3)).transpose(0, 2, 1)
    fundamental = inv[b].transpose(0, 2, 1) @ skew @ rotation @ inv[a]
    points = np.concatenate((xy, np.ones((*xy.shape[:2], 1))), -1)
    line_b = points[a] @ fundamental.transpose(0, 2, 1)
    line_a = points[b] @ fundamental
    distance = np.abs((points[b] * line_b).sum(-1))
    normal = np.minimum(
        np.linalg.norm(line_a[..., :2], axis=-1), np.linalg.norm(line_b[..., :2], axis=-1)
    )
    error = np.where(
        present[a] & present[b] & (normal > 1e-10), distance / normal.clip(min=1e-10), np.inf
    )
    # A foreign view can contain an excellent face detection, yet disagree
    # with most of the other cameras at this time.
    support = np.median(error, axis=1) <= 10.0
    votes = np.bincount(np.r_[a[support], b[support]], minlength=len(cameras))
    return votes >= len(cameras) // 2


def visible_box(box, width, height):
    """Require at least 75% of both dimensions of the predicted head crop."""
    lo = np.maximum(box[:2], 0)
    hi = np.minimum(box[2:], (width, height))
    extent = box[2:] - box[:2]
    return bool(np.all((extent > 0) & (hi - lo >= 0.75 * extent)))
