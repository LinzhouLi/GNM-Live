"""Offline monocular registration, one shared calibration update and two tracking passes."""

import cv2
import numpy as np
import torch

from gnm_live.fitting.calibration import FocalWorkspace
from gnm_live.fitting.oral_contacts import HeadObjective, WallContacts
from gnm_live.fitting.solver import INITIAL_DAMPING
from gnm_live.layout import FOCAL
from gnm_live.multiview.fit import Fitter, view_errors
from gnm_live.multiview.joint import BlockObjective
from gnm_live.tracking.initialize import align_root
from gnm_live.tracking.state import MIN_VALID_POINTS
from gnm_live.tracking.tuning import Tuning


class MonocularFitter(Fitter):
    def __init__(self, measurements, *, head=None, frame_step=1):
        if len(measurements.cameras) != 1 or frame_step < 1:
            raise ValueError("Expected a single camera and positive frame step")
        super().__init__(measurements, 1, head=head)
        self.frame_step = frame_step

    def register(self):
        data = self.data
        usable = data.status == "ok"
        support = (data.weights[:, 0] > 0).sum(axis=1)
        candidates = np.flatnonzero(usable[:, 0] & (support >= MIN_VALID_POINTS))
        quality = data.confidence[candidates, 0] * support[candidates]
        for i in candidates[np.argsort(-quality, kind="stable")]:
            obs = self.observe([i], usable)
            identity = torch.as_tensor(data.identity[i], device="cuda")
            shape = self.head.canonical(identity)
            seed = torch.as_tensor(data.seed[i : i + 1], device="cuda")
            try:
                seed = align_root(self.head, shape, seed, obs)
            except cv2.error:
                continue
            self.objective = HeadObjective(self.head, identity, WallContacts(self.head))
            self.objective.tuning = Tuning(self.objective)
            workspace = FocalWorkspace(self.objective, shape, seed, obs)
            result = workspace.fit(shape, seed, obs, 12, 18, INITIAL_DAMPING)
            _, good = view_errors(result.projected, obs)
            if np.isfinite(result.cost) and good[0]:
                self.cameras = result.cameras
                return i, result
        raise ValueError("No reliable GNM registration in this clip")

    def refine_camera(self, shape, first, limit):
        # Seed the farthest-point sampler with the best supported, low-error frame.
        scores = np.where(
            first.mask[:, 0], self.data.confidence[:, 0] / (1.0 + first.errors[:, 0]), 0.0
        )
        keys = self.select_keys(shape, first, limit, scores)
        if len(keys) < 2:
            self.joint_cost = ()
            return shape, keys, "single_frame"
        obs = self.observe(keys, first.mask)
        actions = torch.as_tensor(first.dynamic[keys], device="cuda")
        workspace = FocalWorkspace(BlockObjective(self.objective), shape, actions, obs)
        result = workspace.fit(shape, actions, obs, 12, 18, INITIAL_DAMPING)
        self.joint_cost = (result.initial_cost, result.cost)
        if not np.isfinite(self.joint_cost).all():
            self.joint_cost = ()
            return shape, keys, "nonfinite"
        if not result.accepted:
            return shape, keys, "no_improvement"
        self.cameras = result.cameras
        first.dynamic[keys] = result.dynamic.cpu().numpy()
        return result.canonical, keys, "refined"

    @torch.no_grad()
    def fit(self, limit=32):
        if not 1 <= limit <= 64:
            raise ValueError("Expected 1 to 64 keyframes")
        self.loop = None
        index, registration = self.register()
        initial_focal = float(self.cameras[0, FOCAL.start])
        first = self.track(
            registration.canonical, frame_step=self.frame_step, anchor=(index, registration.dynamic)
        )
        if not first.mask.any():
            raise ValueError("No reliable frame in the first tracking pass")
        shape, keys, status = self.refine_camera(registration.canonical, first, limit)
        final_focal = float(self.cameras[0, FOCAL.start])
        self.loop.reset()
        final = self.track(
            shape,
            first,
            frame_step=self.frame_step,
            realign=abs(final_focal / initial_focal - 1) > 0.1,
        )
        result = self.result(shape, first, final, keys)
        result.update(
            cameras=self.cameras.cpu().numpy(),
            initial_frame_id=self.data.frame_ids[index],
            initial_focal_px=initial_focal,
            focal_px=final_focal,
            calibration_status=status,
            first_pass_reliable=first.mask[:, 0],
            first_pass_error_px=first.errors[:, 0],
        )
        return result
