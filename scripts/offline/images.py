"""Shared camera convention and image validity checks for offline sources."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    name: str
    k: np.ndarray
    rt: np.ndarray  # World to camera, translation in metres.

    @property
    def center(self):
        return -self.rt[:, :3].T @ self.rt[:, 3]

    def packed(self):
        return np.r_[self.rt[:, :3].ravel(), self.rt[:, 3], self.k.diagonal()[:2], self.k[:2, 2]]


def near_black(image):
    # Tolerate compression noise and isolated bright sensor pixels.
    sample = image[::8, ::8]
    return np.count_nonzero(sample > 20) < sample.size * 0.005
