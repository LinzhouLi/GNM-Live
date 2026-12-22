"""Merge scalar reductions in the fixed-identity dynamic fit, retaining all terms."""

import ctypes as ct
from typing import NamedTuple

import torch

from gnm_live.cuda.bindings import library
from gnm_live.fitting.device_loop import check, stream
from gnm_live.layout import EXPRESSION, HEAD_ROTATION, LANDMARKS

ANATOMY = 8
CONTACTS = ANATOMY + 2
GROUPS = CONTACTS + 7


class Motion(NamedTuple):
    rotation: torch.Tensor
    translation: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    velocity_gradient: torch.Tensor
    acceleration_gradient: torch.Tensor


class _Groups(ct.Structure):
    _fields_ = [
        ("value", ct.c_void_p * GROUPS),
        ("count", ct.c_int * GROUPS),
        ("start", ct.c_int * CONTACTS),
        ("scale", ct.c_float * CONTACTS),
    ]


def combine_cost(workspace, action, residual, contacts, scales, motion, linearize):
    """Compute one total and, when needed, both weighted vectors for J^T r."""
    if len(contacts) != CONTACTS or len(scales) != CONTACTS:
        raise ValueError("Expected eight anatomy and two inner wall terms")
    width = 2 * LANDMARKS
    if (
        not action.is_cuda
        or action.shape != (1, 398)
        or residual.shape != (1, len(workspace.observations.cameras) * width)
    ):
        raise ValueError("Expected a single action and 729 xy residuals per camera")
    if (
        motion.rotation.numel(),
        motion.translation.numel(),
        motion.velocity.numel(),
        motion.acceleration.numel(),
    ) != (36, 3, 383, 383):
        raise ValueError("Invalid motion dimensions")
    groups = _Groups()
    parts = (
        *contacts,
        residual[:, :width],
        action[:, EXPRESSION],
        action[:, HEAD_ROTATION],
        motion.rotation,
        motion.translation,
        motion.velocity,
        motion.acceleration,
    )
    lengths = [0, 0]
    for i, t in enumerate(parts):
        if not t.is_contiguous() or t.dtype != torch.float32 or t.device != action.device:
            raise ValueError("Expected contiguous FP32 costs on one device")
        groups.value[i] = t.data_ptr()
        groups.count[i] = t.numel()
        if i < CONTACTS:
            k = int(i >= ANATOMY)
            groups.start[i] = lengths[k]
            groups.scale[i] = scales[i]
            lengths[k] += t.numel()
    summed = action.new_empty(GROUPS)
    total = action.new_empty(())
    rows, wall = [action.new_empty(1, n) if linearize else None for n in lengths]

    def ptr(t):
        return ct.c_void_p(t.data_ptr()) if t is not None else ct.c_void_p()

    check(
        library("cost").residual_cost(
            stream(),
            ct.byref(groups),
            ptr(workspace.orientation_weight),
            ptr(motion.velocity_gradient),
            ptr(motion.acceleration_gradient),
            ct.c_float(workspace.expression_weight),
            ct.c_float(workspace.pose_weight),
            ptr(workspace.shift_weight),
            ptr(workspace.identity_cost),
            ptr(rows),
            ptr(wall),
            ptr(summed),
            ptr(total),
        ),
        "dynamic cost reduction",
    )
    # The fused block has room for one view. The normal equations already
    # include every row, so include the other views in both LM costs as well.
    if residual.shape[1] > width:
        total.add_(residual[:, width:].square().sum())
    return total, rows, wall
