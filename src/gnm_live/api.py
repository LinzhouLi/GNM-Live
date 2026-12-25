"""Small single-stream Python interface, independent of capture and rendering."""

import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .inference.faceboxes import FaceNotFound
from .inference.preprocessing import GLR_SIDE
from .layout import EXPRESSION, ROTATION, TRANSLATION
from .pipeline import Pipeline, TrackingLost
from .runtime import configure
from .tracking.state import Settings
from .tracking.stream import Stream
from .tuning import DEFAULTS, validated


@dataclass(frozen=True)
class TrackerConfig:
    """Session policy. Larger smoothing gives more weight to motion-aligned history."""

    gmr_mode: Literal["first", "every"] = "every"
    keyframe_capacity: int = 9
    pose_separation_deg: float = 10.0
    neck_smoothing: float = DEFAULTS["smoothing"]
    other_smoothing: float = DEFAULTS["smooth_other"]

    def __post_init__(self):
        from .layout import MAX_GEOMETRY_BATCH

        if self.gmr_mode not in ("first", "every"):
            raise ValueError("gmr_mode must be 'first' or 'every'")
        if (
            type(self.keyframe_capacity) is not int
            or not 2 <= self.keyframe_capacity <= MAX_GEOMETRY_BATCH
        ):
            raise ValueError(f"Expected 2..{MAX_GEOMETRY_BATCH} keyframes")
        if not 0 < self.pose_separation_deg <= 180:
            raise ValueError("Pose separation must be in (0, 180] degrees")
        validated(self.controls())

    def controls(self) -> dict[str, float]:
        """Return a fresh snapshot suitable for the graph-resident tunables."""
        return dict(DEFAULTS, smoothing=self.neck_smoothing, smooth_other=self.other_smoothing)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Fitted pinhole parameters in pixels, ordered fx, fy, cx, cy."""

    values: Tensor
    width: int
    height: int

    @property
    def fov_y_deg(self) -> float:
        """Vertical field of view. Reading the scalar synchronizes CUDA."""
        return math.degrees(2 * math.atan2(self.height, 2 * float(self.values[1])))


@dataclass(frozen=True)
class HeadPose:
    """Posed head pivot and root rotation in camera space (+x right, +y down, +z forward)."""

    position_m: Tensor
    root_rotation: Tensor
    joint_rotvecs: Tensor
    root_translation_m: Tensor


@dataclass(frozen=True)
class TrackingResult:
    """One accepted frame. GPU tensors remain valid across later calls and resets."""

    index: int
    timestamp: float
    vertices: Tensor
    identity: Tensor
    expression: Tensor
    pose: HeadPose
    camera: CameraIntrinsics
    landmarks: Tensor
    observations: Tensor
    projected: Tensor
    weights: Tensor
    tracking_box: Tensor
    glr_crop: Tensor
    identity_version: int
    keyframes: tuple[int, ...]
    is_keyframe: bool
    identity_updated: bool
    error_px: float


class HeadTracker:
    """Own one CUDA pipeline. Use sequentially on one thread and CUDA stream.

    Pass BGR images and increasing timestamps in seconds. A missing face returns
    None. The next valid detection begins a new calibration after signal loss.
    """

    def __init__(self, config: TrackerConfig | None = None):
        config = config or TrackerConfig()
        self.config = config
        self._stream: Stream | None = None
        self._values = config.controls()
        self._closed = False

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare(self, width: int, height: int) -> None:
        """Load weights and capture graphs before starting a real-time source."""
        if self._closed:
            raise RuntimeError("This tracker has been closed")
        if min(width, height) <= 0:
            raise ValueError("Expected positive image dimensions")
        if self._stream is None:
            configure()
            cfg = self.config
            settings = Settings(
                capacity=cfg.keyframe_capacity,
                pose_separation_deg=cfg.pose_separation_deg,
            )
            pipe = Pipeline(width, height, gmr_mode=cfg.gmr_mode, settings=settings)
            pipe.tuning.apply(self._values)
            self._stream = Stream(pipe, cfg.gmr_mode)
        self._stream.bind(width, height)

    @property
    def triangles(self) -> Tensor:
        """Full triangle indices on the GPU. Available after prepare or track."""
        if self._stream is None:
            raise RuntimeError("Prepare the tracker first")
        return self._stream.pipeline.head.triangles.clone()

    def set_controls(self, **values: float) -> None:
        """Update a validated subset of fitting controls between frames."""
        updated = validated({**self._values, **values})
        if self._stream is not None:
            self._stream.pipeline.tuning.apply(updated)
        self._values = updated

    def reset(self) -> None:
        """Recalibrate identity and focal length on the next valid frame."""
        if self._stream is not None:
            self._stream.reset()

    @torch.inference_mode(False)
    @torch.no_grad()
    def track(self, bgr: np.ndarray, timestamp: float | None = None) -> TrackingResult | None:
        """Fit one BGR image without queuing. Use capture timestamps for offline video."""
        if self._stream is None:
            if bgr.ndim != 3 or bgr.shape[-1] != 3 or bgr.dtype != np.uint8:
                raise ValueError("Expected an H x W x 3 uint8 BGR image")
            self.prepare(bgr.shape[1], bgr.shape[0])
        stream = self._stream
        pipe = stream.pipeline
        try:
            out = stream.step(bgr, time.perf_counter() if timestamp is None else timestamp)
        except (FaceNotFound, TrackingLost):
            return None
        fit, pred = out.fit, out.prediction
        action = fit.dynamic[0].clone()
        pose = HeadPose(
            fit.head_position,
            fit.root_rotation.clone(),
            action[ROTATION].reshape(-1, 3),
            action[TRANSLATION],
        )
        camera = CameraIntrinsics(pipe.cameras[0, 12:16].clone(), pipe.width, pipe.height)
        roi = pipe.frontend.roi
        crop = torch.cat((roi[:2], roi[:2] + GLR_SIDE / roi[2]))
        return TrackingResult(
            fit.index,
            fit.timestamp,
            out.vertices,
            fit.canonical.identity.clone(),
            action[EXPRESSION],
            pose,
            camera,
            pred.pixels,
            out.fitted_pixels.clone(),
            fit.projected.reshape(-1, 2).clone(),
            pred.weights,
            pred.next_box,
            crop,
            fit.version,
            fit.keyframes,
            fit.keyframe,
            fit.identity_update,
            fit.error_px,
        )

    def close(self) -> None:
        """Release owned references. Any returned tensors stay with the caller."""
        if self._stream is not None:
            torch.cuda.synchronize()
            self._stream = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
