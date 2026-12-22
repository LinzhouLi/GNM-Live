"""One pixel focal length shared by a single camera across all selected frames."""

from dataclasses import replace

import torch

from gnm_live.fitting.linear_system import solve
from gnm_live.fitting.solver import JointWorkspace
from gnm_live.geometry.observations import Observations
from gnm_live.layout import DYNAMIC, FOCAL, IDENTITY


def reduce_focal(system, direction):
    """J_f = ratio * J_fx + J_fy. Contract before LM damping and Schur elimination."""
    full = system.hessian
    assert full.ndim == 3 and full.shape[1:] == (DYNAMIC + IDENTITY + 2,) * 2
    reduced = full[:, :-1, :-1].contiguous()
    cross = full[:, :-2, -2:] @ direction
    reduced[:, -1, :-1] = cross
    reduced[:, :-1, -1] = cross
    reduced[:, -1, -1] = ((full[:, -2:, -2:] @ direction) * direction).sum(-1)
    gradient = system.gradient[:, :-1].clone()
    gradient[:, -1] = system.gradient[:, -2:] @ direction
    return replace(system, hessian=reduced, gradient=gradient)


class FocalWorkspace(JointWorkspace):
    """One shared scalar fy in pixels. Every trial, including rejected ones, obeys fx/fy."""

    fit_focal = True

    def __init__(self, objective, shape, actions, obs):
        # The single shared pixel focal length has unit derivative in x and y.
        self.direction = actions.new_tensor([1.0, 1.0])
        super().__init__(objective, shape, actions, obs)

    def _attempt(self):
        obs = self.observations
        scale = obs.scale()
        full = self.objective.evaluate(self.canonical, self.actions, obs, scale, fit_focal=True)
        system = reduce_focal(full, self.direction)
        change, shared, prediction, valid = solve(system, self.damping)
        assert shared.numel() == IDENTITY + 1
        trial = self.actions + change
        shape = self.objective.head.canonical(self.canonical.identity + shared[:IDENTITY])
        cameras = obs.cameras.clone()
        fy = obs.cameras[0, FOCAL][1] + shared[-1]
        cameras[0, FOCAL] = self.direction * fy
        proposed = Observations(obs.pixels, obs.weights, cameras)
        candidate = self.objective.evaluate(
            shape, trial, proposed, scale, fit_focal=True, linearize=False
        )
        valid = valid & trial.isfinite().all() & shape.identity.isfinite().all()
        valid = valid & (fy > 0) & fy.isfinite()
        summary = torch.stack((system.value, candidate.value, prediction, valid))
        return summary, trial, shape, cameras, system, candidate
