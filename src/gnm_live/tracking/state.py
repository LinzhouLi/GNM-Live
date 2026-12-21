"""Causal face tracker. The output owns the identity used to fit that frame."""

from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from gnm_live.geometry.head_model import Canonical
from gnm_live.layout import EXPRESSION, TRANSLATION

from .initialize import align_root
from .keyframes import MAX_KEYFRAME_ERROR_RATIO, Keyframes

MIN_VALID_POINTS = 90
LOST_ERROR_RATIO = 0.045
MAX_HISTORY_GAP = 0.15


@dataclass(frozen=True)
class Settings:
    tracking_steps: int = 4
    register_steps: int = 12
    keyframe_interval: int = 10
    capacity: int = 9
    refinement_steps: int = 3
    pose_separation_deg: float = 10.0


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp: float
    version: int
    canonical: Canonical
    dynamic: Tensor
    projected: Tensor
    error_px: float
    status: str
    accepted: int
    rejected: int
    keyframe: bool
    identity_update: bool
    refinement_ms: float
    identity_delta: float
    refinement_trials: int
    keyframes: tuple[int, ...]
    root_rotation: Tensor
    initial_cost: float = 0.0
    final_cost: float = 0.0

    @property
    def head_position(self) -> Tensor:
        """Posed head joint in world metres (camera metres for monocular live)."""
        # Same parent-to-child pivot transform as skeletonKernel. The translation
        # parameter alone is an offset of the neck, not a point on the head.
        neck, head = self.canonical.joints[:2]
        return neck + self.dynamic[0, TRANSLATION] + self.root_rotation @ (head - neck)


class Tracker:
    def __init__(self, solver, settings: Settings | None = None):
        settings = settings or Settings()
        if settings.keyframe_interval < 1 or settings.refinement_steps < 0:
            raise ValueError("Invalid keyframe interval or iteration budget")
        self.solver = solver
        self.settings = settings
        self.version = 0
        self.reset()

    def reset(self):
        self.canonical = None
        self.previous = None
        self.last_time = None
        self.lost = True
        self.history = []
        self.keyframes = Keyframes(
            self.settings.capacity,
            self.settings.refinement_steps,
            self.settings.pose_separation_deg,
        )

    def mark_missing(self):
        """Invalidate only the motion boundary. Short gaps retain the accepted face."""
        self.lost = True
        self.history.clear()
        self.keyframes.remaining = 0
        return None

    def tracking_initial(self, motion: Tensor | None) -> Tensor:
        """Choose the starting point for GN without changing the temporal prior."""
        if motion is None:
            return self.previous
        if motion.shape != (1, TRANSLATION.start):
            raise ValueError("Expected GMR expression and four joint rotations")
        # Keep raw GMR rotations for diagnostics only. All pose variables
        # start at the previous accepted fit and remain free in GN.
        return torch.cat((motion[:, EXPRESSION], self.previous[:, EXPRESSION.stop :]), dim=1)

    @torch.no_grad()
    def step(self, index, timestamp, obs, seed, *, motion=None):
        """Register once, then initialize pose from the last accepted state."""
        if self.last_time is not None and not 0 < timestamp - self.last_time <= MAX_HISTORY_GAP:
            return self.mark_missing()
        if self.lost:
            valid = obs.weights > 0
            if int(valid.sum(-1).max()) < MIN_VALID_POINTS:
                return self.mark_missing()
            identity, initial = seed
            canonical = self.solver.head.canonical(identity)
            initial = align_root(self.solver.head, canonical, initial, obs)
            result = self.solver.register(
                canonical, initial, obs, steps=self.settings.register_steps
            )
            mean, ratio = self.measure(result.projected, obs, valid).tolist()
            status = "initial"
        else:
            self.solver.check_camera(obs)
            result, mean, ratio = self.solver.streaming.frame(
                self.canonical, self.tracking_initial(motion), obs, self.history
            )
            if result is None:
                return self.mark_missing()
            status = "tracking"
        return self._publish(index, timestamp, obs, result, mean, ratio, status)

    @staticmethod
    def measure(projected, obs, valid):
        """Return mean pixel error and its ratio to the observed box diagonal."""
        error = (projected - obs.pixels).norm(dim=-1)
        visible = valid[..., None]
        high = torch.where(visible, obs.pixels, -torch.inf).amax(-2)
        low = torch.where(visible, obs.pixels, torch.inf).amin(-2)
        scale = torch.where(valid.any(-1), (high - low).norm(dim=-1), 0).amax().clamp_min(1.0)
        mean = (error * valid).sum() / valid.sum()
        return torch.stack((mean, mean / scale))

    def _publish(self, index, timestamp, obs, result, mean_px, ratio, status):
        """Advance the trajectory and amortized identity updates in timestamp order."""
        settings = self.settings
        if not ratio < LOST_ERROR_RATIO:
            return self.mark_missing()
        if self.canonical is None:
            self.version += 1
        self.canonical = result.canonical
        self.lost = False
        self.previous = result.dynamic
        self.last_time = timestamp
        self.history = (self.history + [(result.dynamic, result.rotations)])[-2:]
        frame_shape = self.canonical
        frame_version = self.version
        inserted = updated = False
        if (
            settings.refinement_steps
            and ratio < MAX_KEYFRAME_ERROR_RATIO
            and (not self.keyframes.frames or index % settings.keyframe_interval == 0)
        ):
            inserted = self.keyframes.offer(index, obs, result, timestamp)
        refinement_start = perf_counter()
        refinement_trials = 0
        if self.keyframes.remaining and not inserted:
            proposal = self.keyframes.refine(self.solver, self.canonical)
            refinement_trials += 1
            if proposal is not None:
                # Publish between frames, never pair the current pose with a new face.
                self.version += 1
                self.canonical = proposal
                self.history.clear()
                updated = True
        refinement_ms = (perf_counter() - refinement_start) * 1000 if refinement_trials else 0.0
        identity_delta = (
            float((frame_shape.identity - self.canonical.identity).norm()) if updated else 0.0
        )
        return Frame(
            index,
            timestamp,
            frame_version,
            frame_shape,
            result.dynamic,
            result.projected,
            mean_px,
            status,
            result.accepted,
            result.rejected,
            inserted,
            updated,
            refinement_ms,
            identity_delta,
            refinement_trials,
            tuple(item.frame for item in self.keyframes.frames),
            result.rotations[0, 0],
            result.initial_cost,
            result.cost,
        )
