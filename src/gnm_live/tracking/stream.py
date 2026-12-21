"""Shared lifecycle for the viewer, Python API and video CLI."""

import math

import numpy as np

from gnm_live.inference.pipeline import GMR_MODES
from gnm_live.pipeline import Pipeline, Reconstruction, TrackingLost
from gnm_live.tracking.state import MAX_HISTORY_GAP


class Stream:
    """One ordered series of frames, possibly containing several calibrations.

    Reset only invalidates this trajectory. Heavy model buffers and graph captures
    remain owned by the pipeline, so reacquisition does not load a second ViT.
    """

    def __init__(self, pipeline: Pipeline, mode: str):
        if mode not in GMR_MODES:
            raise ValueError(f"Unknown GMR mode {mode}")
        self.pipeline = pipeline
        self.mode = mode
        self.reset()

    def set_mode(self, mode: str) -> None:
        """Change only the expression seed policy. Keep calibration and history."""
        if mode not in GMR_MODES:
            raise ValueError(f"Unknown GMR mode {mode}")
        self.mode = self.pipeline.frontend.gmr_mode = mode

    def reset(self) -> None:
        """Request new calibration at the next detectable frame."""
        self.last_timestamp = None
        self.restart = True

    def bind(self, width: int, height: int) -> None:
        """Rebind input graphs before capture if the resolution is known."""
        self.pipeline.start_session(width, height, self.mode)
        self.restart = False
        self.last_timestamp = None

    def step(self, bgr: np.ndarray, timestamp: float) -> Reconstruction:
        """Return accepted GPU state. Drop motion history after a camera outage."""
        if not math.isfinite(timestamp):
            raise ValueError("Expected a finite timestamp in seconds")
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or bgr.size == 0:
            raise ValueError("Expected a nonempty H x W x 3 uint8 BGR image")
        pipe = self.pipeline
        height, width = bgr.shape[:2]
        gap = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if self.last_timestamp is not None and gap <= 0:
            raise ValueError("Frame timestamps must increase. Reset before seeking.")
        if self.restart or (width, height) != (pipe.width, pipe.height) or gap > MAX_HISTORY_GAP:
            self.bind(width, height)
        self.last_timestamp = timestamp
        try:
            return pipe.step(bgr, timestamp)
        except TrackingLost:
            self.reset()
            raise
