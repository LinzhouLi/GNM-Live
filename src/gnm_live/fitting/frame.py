"""Fixed-identity pose and expression solver for one or more views."""

import torch

from gnm_live.cuda.graphs import Graph
from gnm_live.fitting.device_loop import DeviceLoop, check, stream
from gnm_live.fitting.normal_equations import NormalWorkspace
from gnm_live.fitting.quality import MIN_VALID_POINTS, ViewErrors, view_errors
from gnm_live.fitting.solver import Result


class FrameSolver(DeviceLoop):
    """One sync boundary per non-keyframe, including validity and quality checks."""

    def __init__(self, objective, canonical, initial, observations, *, steps):
        workspace = NormalWorkspace(objective, canonical, initial, observations)
        super().__init__(workspace, steps)
        self.presence = self.pixels.new_tensor([[0, 0], [1, 0], [1, 1]])
        self.status.zero_()
        self.reset()
        self.measurement = Graph(self._measure)

    def reset(self):
        """Invalidate the cached shape, camera and prior projection between passes."""
        self.previous_shape = None
        self.pixels.zero_()

    def _measure(self):
        obs = self.workspace.observations
        errors = view_errors(self.pixels, obs)
        return torch.cat((self.status, *errors))

    def frame(self, canonical, initial, observations, history=()):
        """Pass live history for temporal priors, or omit it for sparse offline frames."""
        w = self.workspace
        # Reuse fixed identity until the caller publishes another one.
        if canonical is not self.previous_shape:
            w.canonical.identity.copy_(canonical.identity)
            w.canonical.neutral.copy_(canonical.neutral)
            w.canonical.joints.copy_(canonical.joints)
            w.observations.cameras.copy_(observations.cameras)
            self.previous_shape = canonical
        w.actions.copy_(initial)
        w.observations.pixels.copy_(observations.pixels)
        w.observations.weights.copy_(observations.weights)
        actions, orientations, mask = w.history
        for i, (action, orientation) in enumerate(reversed(history)):
            actions[-i - 1].copy_(action[0])
            orientations[-i - 1].copy_(orientation[0])
        mask.copy_(self.presence[len(history)])
        # The conditional loop replaces self.pixels with the new accepted projection.
        w.previous_projection.copy_(self.pixels)
        w.prepare()
        check(self.dll.launch_loop(stream(), self.graph), "launch")
        metrics = self.measurement()
        action = w.actions.clone()
        rotations = self.rotation.clone()
        projected = self.pixels.clone()
        # One transfer, including per-view quality for offline camera rejection.
        host = metrics.cpu()
        status = self.status.numel()
        damping, _, accepted, rejected, initial, cost = host[:status].tolist()
        errors = ViewErrors.unpack(host[status:])
        if errors.support.max().item() < MIN_VALID_POINTS:
            return None, errors
        result = Result(
            action,
            canonical,
            observations.cameras,
            rotations,
            projected,
            initial,
            cost,
            int(accepted),
            int(rejected),
            damping,
        )
        return result, errors
