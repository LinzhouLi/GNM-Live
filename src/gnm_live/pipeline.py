"""A fresh causal tracking session per input. Buffers and graphs can be reused."""

from dataclasses import dataclass

import cv2
import torch

from gnm_live.fitting.oral_contacts import HeadObjective, WallContacts
from gnm_live.fitting.tracking_solver import CapturedSolver
from gnm_live.geometry.head_model import Head
from gnm_live.geometry.observations import Observations, pinhole
from gnm_live.inference.pipeline import Frontend, Prediction
from gnm_live.inference.preprocessing import camera_matrix
from gnm_live.layout import DYNAMIC, FULL_VERTICES, IDENTITY, LANDMARKS
from gnm_live.tracking.state import Frame, Settings, Tracker


@dataclass(frozen=True)
class Reconstruction:
    fit: Frame
    vertices: torch.Tensor
    prediction: Prediction
    fitted_pixels: torch.Tensor


class TrackingLost(RuntimeError):
    """Motion history or measurements are insufficient for a valid fit."""


def configure():
    """Use reproducible FP32 math and bound CPU contention during live tracking."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    torch.set_num_threads(2)


LIVE_SETTINGS = Settings()


class Pipeline:
    """Input: one BGR uint8 frame. Output: current GPU mesh and its fitted parameters.

    A pipeline is owned by one caller. Calls are sequential; the caller must
    finish the previous pinned upload before reusing the input buffer.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        width,
        height,
        *,
        gmr_mode="every",
        settings=LIVE_SETTINGS,
    ):
        from gnm_live.geometry.surface import Surface
        from gnm_live.tracking.filtering import LandmarkFilter
        from gnm_live.tracking.tuning import Tuning

        self.width, self.height = width, height
        self.settings = settings
        self.frontend = Frontend(width, height, gmr_mode=gmr_mode)
        self.head = Head()
        self.wall = WallContacts(self.head)
        identity = torch.zeros(IDENTITY, device="cuda")
        objective = HeadObjective(self.head, identity, self.wall)
        self.solver = CapturedSolver(self.head, objective)
        self.tuning = objective.tuning = Tuning(objective)
        self.landmark_filter = LandmarkFilter(self.head, self.tuning)
        self.surface = Surface(self.head)
        self.reset()
        # Capture only with synthetic data; never peek at an upcoming frame.
        warm = Observations(
            torch.zeros(1, 1, LANDMARKS, 2, device="cuda"),
            torch.ones(1, 1, LANDMARKS, device="cuda"),
            self.cameras,
        )
        action = torch.zeros(1, DYNAMIC, device="cuda")
        action[0, -1] = 0.55
        self.solver.warmup(identity, action, warm, self.settings)
        torch.cuda.synchronize()

    @torch.inference_mode(False)
    @torch.no_grad()
    def reset(self):
        self.frontend.reset()
        self.landmark_filter.reset()
        cv2.setRNGSeed(0)
        self.tracker = Tracker(self.solver, self.settings)
        self.solver.locked_camera = None
        self.surface.reset()
        initial = camera_matrix(self.width, self.height, gmr=False)
        self.cameras = pinhole(torch.as_tensor(initial, device="cuda"))
        self.index = 0

    @torch.no_grad()
    def start_session(self, width, height, gmr_mode):
        """Reconfigure a stopped pipeline without duplicating model weights."""
        from gnm_live.inference.pipeline import GMR_MODES

        if gmr_mode not in GMR_MODES or min(width, height) <= 0:
            raise ValueError("Invalid session settings")
        if (width, height) != (self.width, self.height):
            torch.cuda.synchronize()
            self.frontend.configure_input(width, height)
            self.width, self.height = width, height
        self.frontend.gmr_mode = gmr_mode
        self.reset()

    def fit(self, prediction: Prediction, timestamp: float) -> Reconstruction:
        """Filter fit observations without feeding them back into network crops."""
        seed = prediction.registration
        wants_motion = self.index > 0 and self.frontend.gmr_mode == "every"
        if (prediction.motion is not None) != wants_motion:
            raise ValueError("Motion initialization does not match the active GMR mode")
        dt = 0 if self.tracker.last_time is None else timestamp - self.tracker.last_time
        pixels = self.landmark_filter(prediction, dt)
        observation = Observations(pixels[None, None], prediction.weights[None, None], self.cameras)
        if self.index == 0:
            if seed is None:
                raise ValueError("The first frame needs a GMR seed")
            # The center's storage is captured by every keyframe workspace.
            self.solver.objective.center.copy_(seed[0])
        elif seed is not None:
            raise ValueError("Only the first frame may initialize identity")
        fit = self.tracker.step(
            self.index,
            timestamp,
            observation,
            seed,
            motion=prediction.motion,
        )
        if fit is None:
            raise TrackingLost(f"Tracking lost at fit index {self.index}.")
        vertices = self.surface.mesh(fit)
        if vertices.shape != (FULL_VERTICES, 3):
            raise RuntimeError("Expected the full GNM surface")
        self.index += 1
        return Reconstruction(fit, vertices, prediction, pixels)

    @torch.inference_mode(False)
    @torch.no_grad()
    def step(self, bgr, timestamp: float) -> Reconstruction:
        """Run the single forward pass followed by one causal fit."""
        prediction = self.frontend.predict(bgr, self.tuning.values["confidence"])
        if prediction is None:
            raise TrackingLost("Insufficient reliable GLR landmarks")
        return self.fit(prediction, timestamp)

    def validate(self, count):
        calls = self.frontend
        assert self.index == count == calls.glr_calls
        assert calls.detections == 1
        assert calls.gmr_calls == count - calls.skipped_gmr
        assert torch.equal(self.solver.locked_camera, self.cameras)
        assert self.cameras[0, 12] == self.cameras[0, 13]
