"""Single-image frontend. No sequence cache, no same-frame ROI iteration."""

from dataclasses import dataclass

import numpy as np
import torch

from gnm_live.cuda.graphs import Graph
from gnm_live.inference.faceboxes import FaceDetector
from gnm_live.inference.preprocessing import (
    GLR_SIDE,
    camera_matrix,
    crop_gpu,
    fused_observations,
    glr_roi,
    gmr_crop_gpu,
)
from gnm_live.inference.weights import load_model
from gnm_live.layout import ANGLES, TRANSLATION

GMR_MODES = ("first", "every")


@dataclass(frozen=True)
class Prediction:
    pixels: torch.Tensor
    weights: torch.Tensor
    next_box: torch.Tensor
    points: torch.Tensor
    sigmas: torch.Tensor
    # Registration alone owns GMR identity and translation. During tracking
    # only expression seeds GN. Retain raw rotations for the recording format.
    registration: tuple[torch.Tensor, torch.Tensor] | None = None
    motion: torch.Tensor | None = None


def landmark_confidence(variance, weights):
    """Fraction of the full GLR set inside the image with low crop-space noise.

    Variance is in squared GLR pixels before scaling back to the camera.
    Relative fitting weights alone cannot distinguish a uniformly poor crop.
    """
    variance = variance.reshape(-1)
    reliable = (variance >= 0) & (variance <= (0.02 * GLR_SIDE) ** 2)
    return (reliable & (weights > 0)).float().mean()


def rotation_vector(rotations):
    """SO(3) log, including the near-half-turn GMR root in camera space."""
    skew = rotations - rotations.transpose(-2, -1)
    w = torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1) * 0.5
    sin = w.norm(dim=-1, keepdim=True)
    cos = (rotations.diagonal(dim1=-1, dim2=-2).sum(-1, keepdim=True) - 1) * 0.5
    angle = torch.atan2(sin, cos)
    regular = w * torch.where(sin > 1e-7, angle / sin.clamp_min(1e-7), 1.0)
    # At pi the skew part vanishes. Pick the most reliable row of
    # (R + R^T)/2 - cos(theta) I = (1 - cos(theta)) axis axis^T.
    symmetric = (rotations + rotations.mT) * 0.5
    diagonal = symmetric.diagonal(dim1=-2, dim2=-1)
    diagonal.sub_(cos)
    row = diagonal.argmax(dim=-1, keepdim=True).unsqueeze(-1)
    axis = symmetric.gather(-2, row.expand(*row.shape[:-1], 3)).squeeze(-2)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    axis = torch.where((w * axis).sum(-1, keepdim=True) < 0, -axis, axis)
    return torch.where(cos < -0.9999, angle * axis, regular)


class Frontend:
    def __init__(self, width, height, *, gmr_mode="first"):
        if gmr_mode not in GMR_MODES:
            raise ValueError(f"Unknown GMR mode {gmr_mode}")
        self.gmr_mode = gmr_mode
        self.detector = FaceDetector()
        # A session owns exactly one instance and one captured graph per ViT.
        import warnings

        from gnm_live.inference.cublas_lt import ProfileUnavailable

        try:
            self.glr = load_model("glr_large")
            self.gmr = load_model("gmr")
            self.precision = "accelerated"
        except ProfileUnavailable:
            warnings.warn(
                "Using PyTorch mixed precision for both ViTs. Run gnm-live tune to accelerate.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.glr = load_model("glr_large", accelerated=False)
            self.gmr = load_model("gmr", accelerated=False)
            self.precision = "mixed"
        self.configure_input(width, height)

    @torch.no_grad()
    def configure_input(self, width, height):
        """Rebind size-dependent graphs between sessions, keeping both model instances."""
        self.width, self.height = width, height
        self.host = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        self.host_array = self.host.numpy()
        self.input = torch.zeros_like(self.host, device="cuda")
        self.box = torch.tensor([0.0, 0.0, float(width), float(height)], device="cuda")
        self.crop_graph = Graph(self._crop)
        self.roi, self.image = self.crop_graph()
        self.network = Graph(lambda: self.glr(self.image))
        self.coordinates, self.variance = self.network()
        self.post = Graph(self._observations)
        self.gmr_camera = torch.as_tensor(camera_matrix(width, height, gmr=True), device="cuda")
        self.seed = Graph(self._seed)
        self.reset()

    def _observations(self):
        out = fused_observations(
            self.coordinates, self.variance, self.roi, self.width, self.height
        )
        return out, landmark_confidence(self.variance, out[1])

    def reset(self):
        self.confidence = None
        self.glr_calls = self.gmr_calls = self.detections = 0
        self.skipped_gmr = 0

    def _seed(self):
        image, camera = gmr_crop_gpu(self.input, self.box, self.gmr_camera)
        identity, expression, rotation, translation = self.gmr(image, camera)
        axes = rotation_vector(rotation).reshape(1, ANGLES)
        return identity[0], torch.cat((expression, axes, translation), dim=1)

    def _crop(self):
        region = glr_roi(self.box)
        return region, crop_gpu(self.input, region)

    def predict(self, bgr: np.ndarray, min_confidence: float, *, run_gmr=True) -> Prediction | None:
        """Use the last box for GLR and the newly measured box for optional GMR."""
        if bgr.shape != self.host_array.shape or bgr.dtype != np.uint8:
            raise ValueError("The stream must provide BGR uint8 at constant resolution")
        if not self.glr_calls:
            self.box.copy_(self.detector(bgr))
            self.detections += 1
        # The caller fences the previous use before writing this pinned buffer.
        if not np.shares_memory(self.host_array, bgr):
            np.copyto(self.host_array, bgr)
        self.input.copy_(self.host, non_blocking=True)
        self.crop_graph()
        self.network()
        self.glr_calls += 1
        out, confidence = self.post()
        self.confidence = float(confidence)
        if not self.confidence or self.confidence < min_confidence:
            # Do not propagate an unreliable ROI, seed GMR or update the fit.
            return None
        self.box.copy_(out[2])
        # Keyframes and published results must never alias capture storage.
        snapshot = tuple(x.clone() for x in out)
        registration = motion = None
        if run_gmr and (self.glr_calls == 1 or self.gmr_mode == "every"):
            identity, dynamic = self.seed()
            self.gmr_calls += 1
            if self.glr_calls == 1:
                registration = (identity.clone(), dynamic.clone())
            else:
                motion = dynamic[:, : TRANSLATION.start].clone()
        else:
            self.skipped_gmr += 1
        return Prediction(*snapshot, registration=registration, motion=motion)
