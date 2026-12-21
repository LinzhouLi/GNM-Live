"""Coordinate calibration, streaming LM and delayed identity publication."""

import torch

from gnm_live.cuda.graphs import Graph
from gnm_live.fitting.calibration import FocalWorkspace
from gnm_live.fitting.device_loop import DeviceLoop, check, stream
from gnm_live.fitting.solver import INITIAL_DAMPING, JointWorkspace, Result
from gnm_live.tracking.state import MIN_VALID_POINTS, Tracker


class CapturedSolver:
    """Capture only the graph shapes that a live input can request."""

    def __init__(self, head, objective):
        self.head = head
        self.objective = objective
        self.locked_camera = None
        self.keyframe_workspaces = {}

    def warmup(self, identity, action, observation, settings):
        """Preallocate all keyframe batch sizes before starting the camera."""
        from gnm_live.fitting.normal_equations import NormalWorkspace
        from gnm_live.geometry.observations import Observations

        shape = self.head.canonical(identity)
        for count in range(2, settings.capacity + 1):
            batch = Observations(
                observation.pixels.repeat(count, 1, 1, 1),
                observation.weights.repeat(count, 1, 1),
                observation.cameras,
            )
            self.keyframe_workspaces[count] = JointWorkspace(
                self.objective, shape, action.repeat(count, 1), batch
            )
        self.registration = FocalWorkspace(self.objective, shape, action, observation)
        workspace = NormalWorkspace(self.objective, shape, action, observation)
        self.streaming = StreamingLoop(workspace, settings.tracking_steps)

    def refine(self, canonical, dynamic, observations, damping):
        """Perform one amortized LM trial on the current pose pool."""
        self.check_camera(observations)
        batch = self.keyframe_workspaces[len(dynamic)]
        return batch.fit(canonical, dynamic, observations, 1, 1, damping)

    def register(self, canonical, dynamic, observations, steps):
        """Publish exactly one calibration per session, before the first tracking step."""
        if self.locked_camera is not None:
            raise RuntimeError("Start a new session before calibrating again")
        result = self.registration.fit(
            canonical, dynamic, observations, steps, steps + 6, INITIAL_DAMPING
        )
        observations.cameras.copy_(result.cameras)
        self.locked_camera = result.cameras.clone()
        self.camera_ref = observations.cameras
        self.camera_version = self.camera_ref._version
        self.streaming.reset()
        self.streaming.pixels.copy_(result.projected)
        return result

    def check_camera(self, observations):
        if (
            observations.cameras is not self.camera_ref
            or self.camera_ref._version != self.camera_version
        ):
            raise RuntimeError("Unexpected intrinsics change after calibration")


class StreamingLoop(DeviceLoop):
    """One sync boundary per non-keyframe, including validity and quality checks."""

    def __init__(self, workspace, steps):
        super().__init__(workspace, steps)
        self.presence = self.pixels.new_tensor([[0, 0], [1, 0], [1, 1]])
        self.status.zero_()
        self.pixels.zero_()
        self.measurement = Graph(self._measure)
        self.reset()

    def reset(self):
        self.previous_shape = None

    def _measure(self):
        obs = self.workspace.observations
        valid = obs.weights > 0
        measured = Tracker.measure(self.pixels, obs, valid)
        count = valid.sum(-1).max().reshape(1)
        return torch.cat((self.status, measured.double(), count.double()))

    def frame(self, canonical, initial, observations, history):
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
        damping, _, accepted, rejected, initial, cost, error, ratio, count = metrics.tolist()
        # Low-confidence solves are speculative. Never publish an invalid frame.
        if count < MIN_VALID_POINTS:
            return None, error, ratio
        return (
            Result(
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
            ),
            error,
            ratio,
        )
