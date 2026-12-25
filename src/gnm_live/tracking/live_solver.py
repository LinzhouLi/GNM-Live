"""Live-only workspace cache, camera lock and incremental identity updates."""

from gnm_live.fitting.frame import FrameSolver
from gnm_live.fitting.registration import Registration
from gnm_live.fitting.solver import JointWorkspace
from gnm_live.geometry.observations import Observations


class CapturedSolver:
    """Capture only the graph shapes that a live input can request."""

    def __init__(self, head, objective):
        self.head = head
        self.objective = objective
        self.locked_camera = None
        self.keyframe_workspaces = {}

    def warmup(self, identity, action, observation, settings):
        """Preallocate all keyframe batch sizes before starting the camera."""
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
        self.registration = Registration(self.objective)
        self.registration.prepare(shape, action, observation)
        self.streaming = FrameSolver(
            self.objective, shape, action, observation, steps=settings.tracking_steps
        )

    def refine(self, canonical, dynamic, observations, damping):
        """Perform one amortized LM trial on the current pose pool."""
        self.check_camera(observations)
        batch = self.keyframe_workspaces[len(dynamic)]
        return batch.fit(canonical, dynamic, observations, 1, 1, damping)

    def register(self, identity, seed, observations, steps):
        """Publish exactly one calibration per session, before the first tracking step."""
        if self.locked_camera is not None:
            raise RuntimeError("Start a new session before calibrating again")
        result = self.registration.fit(identity, seed, observations, steps=steps)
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
