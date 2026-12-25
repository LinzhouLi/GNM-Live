"""Shape-specialized CUDA graphs with a host LM controller.

All steps are speculative until the full nonlinear objective accepts them.
The workspace owns its inputs. A result must survive reuse by the next frame.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from gnm_live.fitting.blocks import BlockObjective
from gnm_live.fitting.calibration import reduce_focal
from gnm_live.fitting.linear_system import solve
from gnm_live.geometry.head_model import Canonical
from gnm_live.geometry.observations import Observations
from gnm_live.layout import FOCAL, IDENTITY, MAX_GEOMETRY_BATCH

INITIAL_DAMPING = 0.03
MIN_DAMPING = 1.0e-6
MAX_DAMPING = 1.0e8
RELATIVE_TOLERANCE = 1.0e-4


@dataclass
class Result:
    dynamic: Tensor
    canonical: Canonical
    cameras: Tensor
    rotations: Tensor
    projected: Tensor
    initial_cost: float
    cost: float
    accepted: int
    rejected: int
    damping: float


class FitBuffers:
    """Fixed-address tensors shared by the full and reduced CUDA graphs."""

    def __init__(self, objective, canonical, dynamic, observations):
        self.objective = objective
        self.canonical = Canonical(
            *(value.clone() for value in (canonical.identity, canonical.neutral, canonical.joints))
        )
        self.actions = dynamic.clone().contiguous()
        self.observations = Observations(
            observations.pixels.clone(),
            observations.weights.clone(),
            observations.cameras.clone(),
        )
        self.damping = dynamic.new_tensor(INITIAL_DAMPING)


class JointWorkspace(FitBuffers):
    """Joint Schur solve for one fixed number of keyframes. The host accepts LM steps."""

    def __init__(
        self,
        objective,
        canonical,
        dynamic,
        observations,
        *,
        fit_focal=False,
        block_size=MAX_GEOMETRY_BATCH,
    ):
        from gnm_live.cuda.graphs import Graph

        if not 1 <= block_size <= MAX_GEOMETRY_BATCH:
            raise ValueError("Invalid geometry block size")
        if fit_focal and len(observations.cameras) != 1:
            raise ValueError("Shared focal calibration requires a single camera")
        self.fit_focal = fit_focal
        if fit_focal:
            self.direction = dynamic.new_ones(2)
        # Split only the Jacobian evaluation. One Schur solve and one gain
        # test must still cover all views and keyframes together.
        if len(dynamic) > block_size:
            objective = BlockObjective(objective, block_size)
        super().__init__(objective, canonical, dynamic, observations)
        self.attempt = Graph(self._attempt)

    def _attempt(self):
        obs = self.observations
        scale = obs.scale()
        system = self.objective.evaluate(
            self.canonical, self.actions, obs, scale, fit_focal=self.fit_focal
        )
        if self.fit_focal:
            system = reduce_focal(system, self.direction)
        change, shared, prediction, valid = solve(system, self.damping)
        trial = self.actions + change
        shape = self.objective.head.canonical(self.canonical.identity + shared[:IDENTITY])
        valid = valid & trial.isfinite().all() & shape.identity.isfinite().all()
        if self.fit_focal:
            cameras = obs.cameras.clone()
            fy = cameras[0, FOCAL.stop - 1] + shared[-1]
            cameras[0, FOCAL] = self.direction * fy
            obs = Observations(obs.pixels, obs.weights, cameras)
            valid = valid & (fy > 0) & fy.isfinite()
        candidate = self.objective.evaluate(
            shape, trial, obs, scale, fit_focal=self.fit_focal, linearize=False
        )
        summary = torch.stack((system.value, candidate.value, prediction, valid))
        return summary, trial, shape, obs.cameras, system, candidate

    def fit(
        self,
        canonical,
        dynamic,
        observations,
        max_steps=12,
        max_attempts=None,
        damping=INITIAL_DAMPING,
    ):
        if max_attempts is None:
            max_attempts = max_steps + 6
        self.canonical.identity.copy_(canonical.identity)
        self.canonical.neutral.copy_(canonical.neutral)
        self.canonical.joints.copy_(canonical.joints)
        self.actions.copy_(dynamic)
        self.observations.pixels.copy_(observations.pixels)
        self.observations.weights.copy_(observations.weights)
        self.observations.cameras.copy_(observations.cameras)
        accepted = rejected = 0
        multiplier = 2.0
        initial = None
        for _ in range(max_attempts):
            self.damping.fill_(damping)
            summary, trial, shape, cameras, system, candidate = self.attempt()
            before, after, prediction, valid = summary.tolist()
            if initial is None:
                initial = before
            gain = (before - after) / prediction if valid and prediction > 0 else -1.0
            if gain > 0 and after < before:
                self.actions.copy_(trial)
                self.canonical.identity.copy_(shape.identity)
                self.canonical.neutral.copy_(shape.neutral)
                self.canonical.joints.copy_(shape.joints)
                if self.fit_focal:
                    self.observations.cameras.copy_(cameras)
                current = candidate
                cost = after
                damping = max(MIN_DAMPING, damping * max(1 / 3, 1 - (2 * gain - 1) ** 3))
                accepted += 1
                multiplier = 2.0
            else:
                current = system
                cost = before
                damping = min(MAX_DAMPING, damping * multiplier)
                rejected += 1
                multiplier *= 2
            if accepted >= max_steps or (
                accepted and 0 <= prediction < before * RELATIVE_TOLERANCE
            ):
                break
        updated = canonical
        if accepted:
            updated = Canonical(
                self.canonical.identity.clone(),
                self.canonical.neutral.clone(),
                self.canonical.joints.clone(),
            )
        return Result(
            self.actions.clone(),
            updated,
            self.observations.cameras.clone(),
            current.rotations.clone(),
            current.pixels.clone(),
            initial,
            cost,
            accepted,
            rejected,
            damping,
        )
