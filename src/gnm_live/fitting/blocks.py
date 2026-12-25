"""Bound Jacobian memory without splitting the identity optimization."""

from math import sqrt

import torch

from gnm_live.fitting.objective import Linearization
from gnm_live.geometry.observations import Observations


class BlockObjective:
    """Assemble one global LM system from small, frame-local linearizations.

    The Schur solver still eliminates every action against the same identity.
    Both the proposed step and the acceptance test cover the entire keyframe set.
    """

    def __init__(self, objective, block_size=8):
        self.objective = objective
        self.head = objective.head
        self.block_size = block_size

    def evaluate(self, canonical, actions, observations, scale, *, linearize=True, fit_focal=False):
        n = len(actions)
        if n <= self.block_size:
            return self.objective.evaluate(
                canonical, actions, observations, scale, linearize=linearize, fit_focal=fit_focal
            )
        parts = []
        for start in range(0, n, self.block_size):
            rows = slice(start, start + self.block_size)
            block = Observations(
                observations.pixels[rows], observations.weights[rows], observations.cameras
            )
            # Objective normalizes priors and contacts by its local frame count.
            # Weight these by m/n, counting the identity prior exactly once.
            # Undo that factor for the globally normalized image residuals.
            fraction = len(actions[rows]) / n
            part = self.objective.evaluate(
                canonical,
                actions[rows],
                block,
                scale[rows] / sqrt(fraction),
                linearize=linearize,
                fit_focal=fit_focal,
            )
            part.value.mul_(fraction)
            if linearize:
                part.hessian.mul_(fraction)
                part.gradient.mul_(fraction)
            parts.append(part)
        return Linearization(
            torch.stack([part.value for part in parts]).sum(),
            torch.cat([part.hessian for part in parts]) if linearize else None,
            torch.cat([part.gradient for part in parts]) if linearize else None,
            torch.cat([part.rotations for part in parts]),
            torch.cat([part.pixels for part in parts]),
        )
