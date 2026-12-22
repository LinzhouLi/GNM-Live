"""Offline fit. All views at a given instant constrain one world-space action."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from gnm_live.fitting.normal_equations import NormalWorkspace
from gnm_live.fitting.oral_contacts import HeadObjective, WallContacts
from gnm_live.fitting.solver import INITIAL_DAMPING, JointWorkspace
from gnm_live.fitting.tracking_solver import StreamingLoop
from gnm_live.geometry.head_model import Head
from gnm_live.geometry.observations import Observations
from gnm_live.layout import DYNAMIC, MAX_GEOMETRY_BATCH
from gnm_live.multiview.joint import BlockObjective
from gnm_live.tracking.initialize import align_root
from gnm_live.tracking.state import LOST_ERROR_RATIO
from gnm_live.tracking.tuning import Tuning


def keyframes(features, counts, limit):
    """Farthest-point sampling after removing world translation."""
    remaining = counts > 0
    points = features - features.mean(axis=1, keepdims=True)
    selected = []
    distance = np.full(len(points), np.inf)
    score = counts
    for _ in range(min(limit, int(remaining.sum()))):
        index = np.argmax(np.where(remaining, score, -1))
        selected.append(index)
        remaining[index] = False
        distance = np.minimum(distance, np.sum((points - points[index]) ** 2, axis=(1, 2)))
        score = distance
    return np.array(selected, dtype=int)


def view_errors(projected, obs):
    """Unweighted mean pixel error and a scale-independent test for each view."""
    valid = obs.weights > 0
    error = (projected - obs.pixels).norm(dim=-1)
    mean = torch.where(valid, error, 0).sum(-1) / valid.sum(-1).clamp_min(1)
    hi = torch.where(valid[..., None], obs.pixels, -torch.inf).amax(-2)
    lo = torch.where(valid[..., None], obs.pixels, torch.inf).amin(-2)
    diagonal = (hi - lo).norm(dim=-1)
    ok = valid.any(-1) & (mean < LOST_ERROR_RATIO * diagonal)
    return mean[0].cpu().numpy(), ok[0].cpu().numpy()


@dataclass
class Pass:
    dynamic: np.ndarray
    mask: np.ndarray
    errors: np.ndarray
    restarted: np.ndarray


class Fitter:
    def __init__(self, measurements, min_views, *, head=None):
        self.data = measurements
        self.min_views = min_views
        self.active = np.flatnonzero((measurements.status == "ok").any(0))
        self.cameras = torch.as_tensor(measurements.cameras[self.active], device="cuda")
        self.head = Head() if head is None else head
        self.loop = None

    def observe(self, rows, mask):
        index = np.ix_(rows, self.active)
        pixels = self.data.pixels[index]
        weights = self.data.weights[index] * mask[index][..., None]
        return Observations(
            torch.as_tensor(pixels, device="cuda"),
            torch.as_tensor(weights, device="cuda"),
            self.cameras,
        )

    def solve(self, shape, initial, obs):
        if self.loop is None:
            workspace = NormalWorkspace(self.objective, shape, initial, obs)
            self.loop = StreamingLoop(workspace, steps=8)
        # Use the previous fit as initialization only. No monocular temporal
        # prior across sparse samples or gaps in the timeline.
        for _ in range(3):
            result, _, _ = self.loop.frame(shape, initial, obs, [])
            if result is None or not np.isfinite(result.cost):
                return None
            error, good = view_errors(result.projected, obs)
            if good.sum() < self.min_views:
                return None
            if good.sum() == int(obs.weights.gt(0).any(-1).sum()):
                return result.dynamic, error, good
            # Never publish a fit that still depends on a rejected camera.
            obs.weights[:, ~torch.as_tensor(good, device="cuda")] = 0
            initial = result.dynamic
        return None

    def track(self, shape, first=None, *, frame_step=None, anchor=None, realign=False):
        data = self.data
        usable = data.status == "ok"
        dynamic = np.full((len(data.frame_ids), DYNAMIC), np.nan, np.float32)
        errors = np.full(usable.shape, np.nan, np.float32)
        mask = np.zeros_like(usable)
        restarted = np.zeros(len(dynamic), dtype=bool)
        previous = None
        for i, row in enumerate(usable):
            if row.sum() < self.min_views:
                previous = None
                continue
            obs = self.observe([i], usable)
            if (
                frame_step is not None
                and i
                and data.frame_ids[i] - data.frame_ids[i - 1] != frame_step
            ):
                previous = None
            initial = previous
            if anchor is not None and i == anchor[0]:
                initial = anchor[1]
            if first is not None and first.mask[i].any():
                initial = torch.as_tensor(first.dynamic[i : i + 1], device="cuda")
                if realign:
                    # Re-estimate depth in the new camera after a large focal update.
                    try:
                        initial = align_root(self.head, shape, initial, obs)
                    except cv2.error:
                        initial = None
            solution = self.solve(shape, initial, obs) if initial is not None else None
            if solution is None:
                restarted[i] = True
                obs = self.observe([i], usable)
                seed = torch.as_tensor(data.seed[i : i + 1], device="cuda")
                try:
                    aligned = align_root(self.head, shape, seed, obs)
                except cv2.error:
                    previous = None
                    continue
                solution = self.solve(shape, aligned, obs)
            if solution is None:
                previous = None
                continue
            previous, error, good = solution
            dynamic[i] = previous[0].cpu().numpy()
            mask[i, self.active[good]] = True
            errors[i, self.active[good]] = error[good]
        return Pass(dynamic, mask, errors, restarted)

    def select_keys(self, shape, first, limit, counts):
        reliable = np.flatnonzero(counts)
        indices = self.head.landmarks[::12]
        features = np.zeros((len(counts), len(indices), 3), np.float32)
        for start in range(0, len(reliable), MAX_GEOMETRY_BATCH):
            rows = reliable[start : start + MAX_GEOMETRY_BATCH]
            actions = torch.as_tensor(first.dynamic[rows], device="cuda")
            geometry = self.head.forward(shape, actions)
            features[rows] = geometry.vertices[:, indices].cpu().numpy()
        return keyframes(features, counts, limit)

    def refine(self, shape, first, limit):
        keys = self.select_keys(shape, first, limit, first.mask.sum(1))
        obs = self.observe(keys, first.mask)
        actions = torch.as_tensor(first.dynamic[keys], device="cuda")
        joint = JointWorkspace(BlockObjective(self.objective), shape, actions, obs)
        updated = joint.fit(shape, actions, obs, 12, 18, INITIAL_DAMPING)
        if not np.isfinite(updated.cost):
            raise ValueError("Nonfinite joint identity cost")
        self.joint_cost = (updated.initial_cost, updated.cost)
        return updated.canonical, keys

    @torch.no_grad()
    def fit(self, limit=32):
        if not 1 <= limit <= 64:
            raise ValueError("Expected 1 to 64 keyframes")
        self.loop = None
        data = self.data
        usable = data.status == "ok"
        candidate = usable.sum(1) >= self.min_views
        if not candidate.any():
            raise ValueError("No frame with enough consistent camera observations")
        anchor = torch.as_tensor(np.median(data.identity[candidate], axis=0), device="cuda")
        self.objective = HeadObjective(self.head, anchor, WallContacts(self.head))
        self.objective.tuning = Tuning(self.objective)
        shape = self.head.canonical(anchor)
        first = self.track(shape)
        if not first.mask.any():
            raise ValueError("No reliable initialization. Check camera units and input quality")
        shape, keys = self.refine(shape, first, limit)
        final = self.track(shape, first)
        return self.result(shape, first, final, keys)

    def result(self, shape, first, final, keys):
        data = self.data
        usable = data.status == "ok"
        candidate = usable.sum(1) >= self.min_views
        status = data.status.copy()
        status[usable & ~candidate[:, None]] = "few_views"
        status[usable & candidate[:, None] & ~final.mask] = "reprojection"
        return dict(
            frame_ids=data.frame_ids,
            camera_ids=data.camera_ids,
            cameras=data.cameras,
            identity=shape.identity.cpu().numpy(),
            identity_cost=np.asarray(self.joint_cost),
            dynamic=final.dynamic,
            frame_reliable=final.mask.any(1),
            frame_view_mask=final.mask,
            view_status=status,
            confidence=data.confidence,
            error_px=final.errors,
            keyframe_ids=data.frame_ids[keys],
            restarted=first.restarted | final.restarted,
        )
