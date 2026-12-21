"""GNM Live. Keep the CUDA runtime out of build and asset preparation commands."""

from typing import TYPE_CHECKING

__all__ = [
    "HeadTracker",
    "TrackerConfig",
    "TrackingResult",
    "CameraIntrinsics",
    "HeadPose",
]

if TYPE_CHECKING:
    from .api import (
        CameraIntrinsics,
        HeadPose,
        HeadTracker,
        TrackerConfig,
        TrackingResult,
    )


def __getattr__(name: str):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
