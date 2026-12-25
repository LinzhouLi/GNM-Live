"""PnP alignment and shared single-view GMR registration."""

import cv2
import numpy as np
import torch

from gnm_live.fitting.solver import JointWorkspace
from gnm_live.layout import EXPRESSION, TRANSLATION

ROOT_ANGLE = slice(EXPRESSION.stop, EXPRESSION.stop + 3)


def align_root(head, canonical, seed, obs):
    # Pick the best supported view, then lift the correction back to world space.
    view = int((obs.weights[0] > 0).sum(-1).argmax())
    camera = obs.cameras[view].cpu().numpy().astype(np.float64)
    rotation, translation = camera[:9].reshape(3, 3), camera[9:12]
    fx, fy, cx, cy = camera[12:]
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    valid = obs.weights[0, view] > 0
    points = obs.pixels[0, view, valid].cpu().numpy().astype(np.float64)
    vertices = (
        head.forward(canonical, seed)
        .vertices[0, head.landmarks[valid]]
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    if len(points) < 6:
        return seed
    success, angle, offset, inliers = cv2.solvePnPRansac(
        vertices,
        points,
        intrinsics,
        None,
        iterationsCount=80,
        reprojectionError=5.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 6:
        return seed
    indices = inliers.flatten()
    angle, offset = cv2.solvePnPRefineLM(
        vertices[indices], points[indices], intrinsics, None, angle, offset
    )
    correction = rotation.T @ cv2.Rodrigues(angle)[0]
    shift = rotation.T @ (offset.flatten() - translation)
    result = seed[0].cpu().numpy().copy()
    center = canonical.joints[0].cpu().numpy()
    result[ROOT_ANGLE] = cv2.Rodrigues(correction @ cv2.Rodrigues(result[ROOT_ANGLE])[0])[
        0
    ].flatten()
    result[TRANSLATION] = correction @ (center + result[TRANSLATION]) + shift - center
    return torch.as_tensor(result[None], device=seed.device)


class Registration:
    """Capture once per camera layout, then reuse for new GMR candidates."""

    def __init__(self, objective):
        self.objective = objective
        self.workspace = None

    def prepare(self, shape, action, obs):
        self.workspace = JointWorkspace(self.objective, shape, action, obs, fit_focal=True)

    def fit(self, identity, seed, obs, *, steps=12):
        head = self.objective.head
        shape = head.canonical(identity)
        initial = align_root(head, shape, seed, obs)
        # Preserve the prior address shared by all captured joint workspaces.
        self.objective.center.copy_(identity)
        if self.workspace is None:
            self.prepare(shape, initial, obs)
        return self.workspace.fit(shape, initial, obs, max_steps=steps)
