"""Batched landmark measurements in the fixed tracking camera."""

from dataclasses import dataclass

import torch
from torch import Tensor

from gnm_live.layout import LANDMARKS


@dataclass(frozen=True)
class Observations:
    pixels: Tensor  # [time, view, landmark, xy] in original undistorted pixels
    weights: Tensor  # [time, view, landmark], already processed by the GLR frontend
    cameras: Tensor  # [view, 16] = row-major world-to-view R, t in m, fx fy cx cy

    def __post_init__(self):
        if (
            self.pixels.ndim != 4
            or self.pixels.shape[1:] != (len(self.cameras), LANDMARKS, 2)
            or (
                self.weights.shape != self.pixels.shape[:-1]
                or self.cameras.shape != (len(self.cameras), 16)
            )
        ):
            raise ValueError("Unexpected observation dimensions")
        for value in (self.pixels, self.weights, self.cameras):
            if not value.is_cuda or value.dtype != torch.float32 or not value.is_contiguous():
                raise ValueError("The native projection requires contiguous CUDA FP32 inputs")

    def scale(self):
        # Official landmark weight 2, mean over valid x and y coordinates.
        return (self.weights / (self.weights > 0).sum().clamp_min(1)).sqrt()


def pinhole(intrinsics: Tensor) -> Tensor:
    return (
        torch.cat(
            [
                torch.eye(3, device=intrinsics.device).flatten(),
                intrinsics.new_zeros(3),
                intrinsics.diagonal()[:2],
                intrinsics[:2, 2],
            ]
        )
        .float()[None]
        .contiguous()
    )
