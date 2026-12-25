"""Storage for training. Pixel coordinates use signed sixteenths of a pixel."""

import numpy as np
import torch

from gnm_live.geometry.landmarks import neck_and_back_masks
from gnm_live.layout import LANDMARKS, MAX_GEOMETRY_BATCH

SCALE = 16
MISSING = np.iinfo(np.int16).min


def encode_xy(xy, valid):
    raw = np.rint(xy * SCALE)
    # A projection far outside a withheld camera can exceed the storage
    # range. Preserve the rest of the sequence and mark just that point missing.
    valid = valid & (np.abs(raw) <= 32767).all(-1)
    return np.where(valid[..., None], raw, MISSING).astype(np.int16)


def decode_xy(values):
    xy = values.astype(np.float32) / SCALE
    xy[values == MISSING] = np.nan
    return xy


def project(points, cameras):
    """Project [T,L,3] in metres to all V calibrated views, including withheld ones."""
    rotation = cameras[:, :9].reshape(-1, 3, 3)
    local = points[:, None] @ rotation.transpose(0, 2, 1) + cameras[None, :, None, 9:12]
    depth = local[..., 2:]
    xy = local[..., :2] / np.maximum(depth, 1e-7)
    xy = xy * cameras[None, :, None, 12:14] + cameras[None, :, None, 14:]
    valid = (depth[..., 0] > 0).all(-1) & np.isfinite(xy).all(axis=(-2, -1))
    return xy, valid


@torch.no_grad()
def training_arrays(head, result, measurements, boxes):
    actions = result["dynamic"]
    mask = result["frame_view_mask"]
    shape = head.canonical(torch.as_tensor(result["identity"], device="cuda"))
    landmarks = np.full((*mask.shape, LANDMARKS, 2), MISSING, np.int16)
    bbox = np.full((*mask.shape, 4), np.nan, np.float32)
    projection_valid = np.zeros_like(mask)
    neck, _ = neck_and_back_masks()
    selected = np.flatnonzero(result["frame_reliable"])
    for start in range(0, len(selected), MAX_GEOMETRY_BATCH):
        rows = selected[start : start + MAX_GEOMETRY_BATCH]
        motion = torch.as_tensor(actions[rows], device="cuda")
        world = head.forward(shape, motion).vertices[:, head.landmarks]
        xy, valid = project(world.cpu().numpy(), result["cameras"])
        landmarks[rows] = encode_xy(xy, valid[..., None])
        face = xy[:, :, ~neck]
        bounds = np.concatenate((face.min(2), face.max(2)), axis=-1)
        bbox[rows] = np.where(valid[..., None], bounds, np.nan)
        projection_valid[rows] = valid
    # Measurements are sparse on Ava256. Store accepted pairs in mask order.
    glr = encode_xy(measurements.pixels[mask], measurements.weights[mask] > 0)
    return dict(
        landmarks_q=landmarks,
        bbox=bbox,
        projection_valid=projection_valid,
        glr_q=glr,
        glr_bbox=boxes,
        units_per_pixel=SCALE,
        missing_value=MISSING,
        landmark_vertex_ids=head.original.cpu().numpy(),
    )


def monocular_export(result, measurements):
    """Add the single-camera training fields and return JSON-compatible diagnostics."""
    result["glr_weights"] = measurements.weights[result["frame_view_mask"]].astype(np.float16)
    cam = result["cameras"][0]
    result["K"] = np.array(
        [[cam[12], 0, cam[14]], [0, cam[13], cam[15]], [0, 0, 1]], dtype=np.float32
    )
    return dict(
        initial_frame_id=int(result["initial_frame_id"]),
        initial_focal_px=result["initial_focal_px"],
        focal_px=result["focal_px"],
        calibration_status=result["calibration_status"],
        keyframe_ids=result["keyframe_ids"].tolist(),
        first_pass_reliable=int(result["first_pass_reliable"].sum()),
        tracking_passes=2,
    )
