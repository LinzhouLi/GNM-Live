"""Motion-compensated landmark filtering in input pixel coordinates."""

import torch

from gnm_live.tracking.regions import REGIONS, region_masks


def transport(raw, weights, previous, previous_weights, filtered, anchors, targets, strength):
    """Align last frame's raw anchors to this one by a weighted 2D similarity."""
    common = (weights > 0) & (previous_weights > 0)
    w = torch.minimum(weights, previous_weights) * anchors * common
    w = w / w.sum().clamp_min(1e-12)
    p = (previous * w[:, None]).sum(0)
    q = (raw * w[:, None]).sum(0)
    u, v = previous - p, raw - q
    radius2 = (w * u.square().sum(1)).sum()
    perp = torch.stack((-u[:, 1], u[:, 0]), 1)
    a = (w[:, None] * v * u).sum() / radius2.clamp_min(1e-6)
    b = (w[:, None] * v * perp).sum() / radius2.clamp_min(1e-6)
    x = filtered - p
    predicted = q + a * x + b * torch.stack((-x[:, 1], x[:, 0]), 1)
    delta = predicted - raw
    # Let rapid local motion through. Never carry an invalid observation over.
    radius = (w * v.square().sum(1)).sum().sqrt()
    valid = common & targets & (radius2 > 4) & ((anchors & common).sum() >= 16)
    fraction = strength / (1 + delta.square().sum(1) / (0.08 * radius).clamp_min(1).square())
    return torch.where(valid[:, None], raw + fraction[:, None] * delta, raw)


class LandmarkFilter:
    """Filter observations for fitting. GLR cropping and anchor alignment stay raw."""

    def __init__(self, head, tuning):
        from gnm_live.cuda.graphs import Graph

        xyz = head.full.base[head.original]
        self.neck_back = torch.tensor(region_masks()["smoothing"], device=xyz.device)
        self.anchors = (xyz[:, 2] > 0.025) & (xyz[:, 1] > 0.285) & ~self.neck_back
        self.raw = xyz.new_zeros(len(xyz), 2)
        self.weights = xyz.new_zeros(len(xyz))
        self.previous = torch.zeros_like(self.raw)
        self.old_weights = torch.zeros_like(self.weights)
        self.filtered = torch.zeros_like(self.raw)
        self.tuning = tuning
        self.graph = Graph(self._filter)
        self.reset()

    def _filter(self):
        strength = torch.where(
            self.neck_back, self.tuning["smoothing"], self.tuning["smooth_other"]
        )
        result = transport(
            self.raw,
            self.weights,
            self.previous,
            self.old_weights,
            self.filtered,
            self.anchors,
            strength > 0,
            strength,
        )
        self.previous.copy_(self.raw)
        self.old_weights.copy_(self.weights)
        self.filtered.copy_(result)
        return result

    def reset(self):
        self.old_weights.zero_()

    def __call__(self, prediction, dt):
        if not any(self.tuning.values[key] > 0 for key in REGIONS):
            self.reset()
            return prediction.pixels
        if not 0 < dt < 0.10:
            self.reset()
        self.raw.copy_(prediction.pixels)
        self.weights.copy_(prediction.weights)
        return self.graph().clone()
