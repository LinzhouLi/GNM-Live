"""Shared offline policy: track, refine on diverse frames, then retrack."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from gnm_live.fitting.frame import FrameSolver
from gnm_live.fitting.registration import align_root
from gnm_live.fitting.solver import JointWorkspace
from gnm_live.geometry.head_model import Canonical, Head
from gnm_live.geometry.observations import Observations
from gnm_live.layout import DYNAMIC, MAX_GEOMETRY_BATCH

from .measurements import Measurements


def keyframes(features, scores, limit):
    """Farthest-point sampling after removing world translation."""
    remaining = scores > 0
    points = features - features.mean(axis=1, keepdims=True)
    selected = []
    distance = np.full(len(points), np.inf)
    score = scores
    for _ in range(min(limit, int(remaining.sum()))):
        index = np.argmax(np.where(remaining, score, -1))
        selected.append(index)
        remaining[index] = False
        distance = np.minimum(distance, np.sum((points - points[index]) ** 2, axis=(1, 2)))
        score = distance
    return np.array(selected, dtype=int)


@dataclass
class TrackingPass:
    dynamic: np.ndarray
    mask: np.ndarray
    errors: np.ndarray
    restarted: np.ndarray


@dataclass
class Refinement:
    shape: Canonical
    keys: np.ndarray
    costs: tuple[float, float] | tuple[()] = ()
    realign: bool = False
    metadata: dict = field(default_factory=dict)


class SequenceFitter(ABC):
    """Both passes operate on the same frame IDs and active camera subset."""

    def __init__(self, measurements: Measurements, min_views, *, head=None, frame_step=None):
        if not 1 <= min_views <= len(measurements.cameras):
            raise ValueError("Invalid minimum number of views")
        self.data = measurements
        self.min_views = min_views
        self.frame_step = frame_step
        self.usable = measurements.status == "ok"
        self.candidate = self.usable.sum(1) >= min_views
        if not self.candidate.any():
            raise ValueError("No frame with enough consistent camera observations")
        self.active = np.flatnonzero(self.usable.any(0))
        self.head = Head() if head is None else head
        self.device = self.head.landmarks.device

    @abstractmethod
    def initialize(self):
        """Set the identity prior. Return shape and an optional (row, action) seed."""

    @abstractmethod
    def refine(self, shape, first: TrackingPass, limit: int) -> Refinement:
        """Choose keyframes and decide which shared parameters to update."""

    @torch.no_grad()
    def fit(self, limit=32):
        if not 1 <= limit <= 64:
            raise ValueError("Expected 1 to 64 keyframes")
        self.loop = None
        self.cameras = torch.as_tensor(self.data.cameras[self.active], device=self.device)
        shape, anchor = self.initialize()
        first = self.track(shape, anchor=anchor)
        if not first.mask.any():
            raise ValueError("No reliable frame in the first tracking pass")
        update = self.refine(shape, first, limit)
        # No camera or motion history may leak across passes. Keep the graph.
        self.loop.reset()
        final = self.track(update.shape, first, realign=update.realign)
        return self.result(update, first, final)

    def joint_fit(self, shape, first, keys, *, fit_focal=False):
        obs = self.observe(keys, first.mask)
        actions = torch.as_tensor(first.dynamic[keys], device=self.device)
        joint = JointWorkspace(
            self.objective, shape, actions, obs, fit_focal=fit_focal, block_size=8
        )
        return joint.fit(shape, actions, obs)

    def observe(self, rows, mask):
        index = np.ix_(rows, self.active)
        pixels = self.data.pixels[index]
        weights = self.data.weights[index] * mask[index][..., None]
        return Observations(
            torch.as_tensor(pixels, device=self.device),
            torch.as_tensor(weights, device=self.device),
            self.cameras,
        )

    def solve(self, shape, initial, obs):
        if self.loop is None:
            self.loop = FrameSolver(self.objective, shape, initial, obs, steps=8)
        # Sparse samples use a warm start without the live temporal prior.
        for _ in range(3):
            result, errors = self.loop.frame(shape, initial, obs)
            if result is None or not np.isfinite(result.cost):
                return None
            good = errors.inlier.numpy()
            retained = int(good.sum())
            if retained < self.min_views:
                return None
            if retained == int(errors.support.count_nonzero()):
                return result.dynamic, errors.mean_px.numpy(), good
            # Never publish a fit that still depends on a rejected camera.
            obs.weights[:, ~torch.as_tensor(good, device=self.device)] = 0
            initial = result.dynamic
        return None

    def _align(self, shape, seed, obs):
        try:
            return align_root(self.head, shape, seed, obs)
        except cv2.error:
            return None

    def track(self, shape, first=None, *, anchor=None, realign=False):
        """Warm-start from this frame's previous pass, registration or contiguous history."""
        data = self.data
        usable = self.usable
        dynamic = np.full((len(data.frame_ids), DYNAMIC), np.nan, np.float32)
        errors = np.full(usable.shape, np.nan, np.float32)
        mask = np.zeros_like(usable)
        restarted = np.zeros(len(dynamic), dtype=bool)
        previous = None
        for i, candidate in enumerate(self.candidate):
            if not candidate:
                previous = None
                continue
            obs = self.observe([i], usable)
            initial = previous
            if first is not None and first.mask[i].any():
                initial = torch.as_tensor(first.dynamic[i : i + 1], device=self.device)
                if realign:
                    initial = self._align(shape, initial, obs)
            elif anchor is not None and i == anchor[0]:
                initial = anchor[1]
            elif self.frame_step is not None and i:
                if data.frame_ids[i] - data.frame_ids[i - 1] != self.frame_step:
                    initial = None

            solution = self.solve(shape, initial, obs) if initial is not None else None
            if solution is None:
                restarted[i] = True
                if initial is not None:
                    # A rejected trial can have masked views in its private copy.
                    obs = self.observe([i], usable)
                seed = torch.as_tensor(data.seed[i : i + 1], device=self.device)
                aligned = self._align(shape, seed, obs)
                if aligned is not None:
                    solution = self.solve(shape, aligned, obs)
            if solution is None:
                previous = None
                continue
            previous, error, good = solution
            dynamic[i] = previous[0].cpu().numpy()
            mask[i, self.active[good]] = True
            errors[i, self.active[good]] = error[good]
        return TrackingPass(dynamic, mask, errors, restarted)

    def select_keys(self, shape, first, limit, scores):
        reliable = np.flatnonzero(scores)
        indices = self.head.landmarks[::12]
        features = np.zeros((len(scores), len(indices), 3), np.float32)
        for start in range(0, len(reliable), MAX_GEOMETRY_BATCH):
            rows = reliable[start : start + MAX_GEOMETRY_BATCH]
            actions = torch.as_tensor(first.dynamic[rows], device=self.device)
            geometry = self.head.forward(shape, actions)
            features[rows] = geometry.vertices[:, indices].cpu().numpy()
        return keyframes(features, scores, limit)

    def result(self, update, first, final):
        data = self.data
        status = data.status.copy()
        status[self.usable & ~self.candidate[:, None]] = "few_views"
        status[self.usable & self.candidate[:, None] & ~final.mask] = "reprojection"
        # Expand back to the source view order, including wholly missing cameras.
        cameras = data.cameras.copy()
        cameras[self.active] = self.cameras.cpu().numpy()
        return dict(
            frame_ids=data.frame_ids,
            camera_ids=data.camera_ids,
            cameras=cameras,
            identity=update.shape.identity.cpu().numpy(),
            identity_cost=np.asarray(update.costs),
            dynamic=final.dynamic,
            frame_reliable=final.mask.any(1),
            frame_view_mask=final.mask,
            view_status=status,
            confidence=data.confidence,
            error_px=final.errors,
            keyframe_ids=data.frame_ids[update.keys],
            restarted=first.restarted | final.restarted,
            **update.metadata,
        )
