"""Apply the view transform only after computing the shared world geometry."""

import torch

from gnm_live.cuda.bindings import launch
from gnm_live.layout import FITTING_VERTICES, FULL_VERTICES, LANDMARKS


def project(head, geometry, observation, scale, fit_focal=False):
    frames, views = observation.pixels.shape[:2]
    if len(geometry.vertices) != frames or scale.shape != observation.weights.shape:
        raise ValueError("Observation and geometry batch mismatch")
    if fit_focal and views != 1:
        raise ValueError("Multi-view cameras must be calibrated and fixed")
    vertex_count = geometry.vertices.shape[1]
    if vertex_count not in (FULL_VERTICES, FITTING_VERTICES) or scale.dtype != torch.float32:
        raise ValueError("Unsupported topology or weight storage")
    indices = head.original if vertex_count == FULL_VERTICES else head.landmarks
    jacobian = geometry.jacobian
    columns = jacobian.shape[-1] if jacobian is not None else 0
    output = geometry.vertices.new_empty(observation.pixels.shape)
    residual = output.new_empty(output.shape)
    rows = (
        output.new_empty(frames, 2 * views * LANDMARKS, columns + 2 * int(fit_focal))
        if columns
        else None
    )
    launch(
        "geometry",
        "project",
        frames,
        views,
        LANDMARKS,
        geometry.vertices.shape[1],
        columns,
        fit_focal,
        geometry.vertices,
        jacobian,
        indices,
        observation.cameras,
        observation.pixels,
        scale,
        output,
        residual,
        rows,
    )
    return output, residual.flatten(1), rows
