"""Per-view diagnostics for one instant, shared by live and offline fitting."""

from typing import NamedTuple

import torch
from torch import Tensor

MIN_VALID_POINTS = 90
LOST_ERROR_RATIO = 0.045


class ViewErrors(NamedTuple):
    mean_px: Tensor
    ratio: Tensor
    support: Tensor
    inlier: Tensor

    @classmethod
    def unpack(cls, values):
        """Restore mask and count dtypes after the single packed GPU transfer."""
        mean, ratio, support, inlier = values.chunk(len(cls._fields))
        return cls(mean, ratio, support.long(), inlier.bool())


def view_errors(projected, obs):
    """Measure only visible landmarks. Never pool support across cameras."""
    if len(obs.weights) != 1:
        raise ValueError("Expected one time point for per-view diagnostics")
    valid = obs.weights[0] > 0
    pixels = obs.pixels[0]
    error = (projected[0] - pixels).norm(dim=-1)
    support = valid.sum(-1)
    mean = torch.where(valid, error, 0).sum(-1) / support.clamp_min(1)
    high = torch.where(valid[..., None], pixels, -torch.inf).amax(-2)
    low = torch.where(valid[..., None], pixels, torch.inf).amin(-2)
    diagonal = (high - low).norm(dim=-1)
    # Preserve the live one-pixel floor and offline strict box test.
    ratio = mean / diagonal.clamp_min(1.0)
    inlier = (support > 0) & (mean < LOST_ERROR_RATIO * diagonal)
    return ViewErrors(mean, ratio, support, inlier)
