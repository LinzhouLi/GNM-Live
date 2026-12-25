"""Monocular policy: estimate and refine one focal length for the clip."""

import cv2
import numpy as np
import torch

from gnm_live.fitting.objective import HeadObjective
from gnm_live.fitting.quality import MIN_VALID_POINTS, view_errors
from gnm_live.fitting.registration import Registration
from gnm_live.layout import FOCAL

from .sequence import Refinement, SequenceFitter


class MonocularFitter(SequenceFitter):
    def __init__(self, measurements, *, head=None, frame_step=1):
        if len(measurements.cameras) != 1 or frame_step < 1:
            raise ValueError("Expected a single camera and positive frame step")
        super().__init__(measurements, 1, head=head, frame_step=frame_step)

    def initialize(self):
        data = self.data
        usable = self.usable
        support = (data.weights[:, 0] > 0).sum(axis=1)
        candidates = np.flatnonzero(usable[:, 0] & (support >= MIN_VALID_POINTS))
        quality = data.confidence[candidates, 0] * support[candidates]
        registration = None
        for i in candidates[np.argsort(-quality, kind="stable")]:
            obs = self.observe([i], usable)
            identity = torch.as_tensor(data.identity[i], device=self.device)
            seed = torch.as_tensor(data.seed[i : i + 1], device=self.device)
            if registration is None:
                self.objective = HeadObjective(self.head, identity)
                registration = Registration(self.objective)
            try:
                result = registration.fit(identity, seed, obs)
            except cv2.error:
                continue
            if np.isfinite(result.cost) and view_errors(result.projected, obs).inlier.item():
                self.cameras = result.cameras
                self.initial_frame_id = data.frame_ids[i]
                return result.canonical, (i, result.dynamic)
        raise ValueError("No reliable GNM registration in this clip")

    def refine(self, shape, first, limit):
        initial = float(self.cameras[0, FOCAL.start])
        scores = np.where(
            first.mask[:, 0], self.data.confidence[:, 0] / (1.0 + first.errors[:, 0]), 0.0
        )
        keys = self.select_keys(shape, first, limit, scores)
        update = Refinement(shape, keys)
        status = self._update_camera(first, update)

        focal = float(self.cameras[0, FOCAL.start])
        # Re-estimate depth when the original pose is inconsistent with the new camera.
        update.realign = abs(focal / initial - 1) > 0.1
        update.metadata = dict(
            initial_frame_id=self.initial_frame_id,
            initial_focal_px=initial,
            focal_px=focal,
            calibration_status=status,
            first_pass_reliable=first.mask[:, 0],
            first_pass_error_px=first.errors[:, 0],
        )
        return update

    def _update_camera(self, first, update):
        if len(update.keys) < 2:
            return "single_frame"
        result = self.joint_fit(update.shape, first, update.keys, fit_focal=True)
        costs = (result.initial_cost, result.cost)
        if not np.isfinite(costs).all():
            return "nonfinite"
        update.costs = costs
        if not result.accepted:
            return "no_improvement"
        self.cameras = result.cameras
        first.dynamic[update.keys] = result.dynamic.cpu().numpy()
        update.shape = result.canonical
        return "refined"
