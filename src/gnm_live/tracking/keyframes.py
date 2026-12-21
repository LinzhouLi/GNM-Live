"""Bounded online pose coverage."""

from dataclasses import dataclass
from math import cos, radians

import torch
from torch import Tensor

from gnm_live.fitting.solver import INITIAL_DAMPING
from gnm_live.geometry.observations import Observations
from gnm_live.layout import MAX_GEOMETRY_BATCH

MAX_KEYFRAME_ERROR_RATIO = 0.0034  # fraction of visible landmark box diagonal


@dataclass
class Keyframe:
    frame: int
    observations: Observations
    dynamic: Tensor
    direction: Tensor
    timestamp: float = 0.0


class Keyframes:
    """The same snapshot is used for every LM trial. Publish only successful steps."""

    def __init__(self, capacity=9, refinement_steps=3, pose_separation_deg=10.0):
        if not 2 <= capacity <= MAX_GEOMETRY_BATCH:
            raise ValueError("Invalid keyframe capacity")
        if not 0 < pose_separation_deg <= 180:
            raise ValueError("Invalid pose separation")
        self.cos_limit = cos(radians(pose_separation_deg))
        self.directions: list[Tensor] = []
        self.proposal = None
        self.capacity = capacity
        self.refinement_steps = refinement_steps
        self.frames: list[Keyframe] = []
        self.remaining = 0
        self.damping = INITIAL_DAMPING

    def offer(self, frame, observations, result, timestamp):
        # World-space head direction ignores roll, elapsed time, expression and distance.
        # Keep the original sampling direction even if the joint solution moves a little.
        if self.remaining or len(self.frames) >= self.capacity:
            return False
        direction = result.rotations[0, 1, :, 2].clone()
        if (
            self.directions
            and float((torch.stack(self.directions) @ direction).max()) > self.cos_limit
        ):
            return False
        self.directions.append(direction)
        self.frames.append(Keyframe(frame, observations, result.dynamic, direction, timestamp))
        if len(self.frames) > 1:
            self.remaining = self.refinement_steps
            self.damping = INITIAL_DAMPING
            self.proposal = None
        return True

    def refine(self, solver, canonical):
        observation = Observations(
            torch.cat([item.observations.pixels for item in self.frames]),
            torch.cat([item.observations.weights for item in self.frames]),
            self.frames[0].observations.cameras,
        )
        initial = torch.cat([item.dynamic for item in self.frames])
        trial = solver.refine(
            self.proposal if self.proposal is not None else canonical,
            initial,
            observation,
            damping=self.damping,
        )
        self.damping = trial.damping
        self.remaining -= 1
        # Accumulate the three microsteps privately. Publish at most once per new view.
        if trial.accepted:
            self.proposal = trial.canonical
            for index, item in enumerate(self.frames):
                item.dynamic = trial.dynamic[index : index + 1].clone()
        if self.remaining:
            return None
        update, self.proposal = self.proposal, None
        return update
