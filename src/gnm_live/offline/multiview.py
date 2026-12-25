"""Calibrated cameras observe one world-space action per instant."""

import numpy as np
import torch

from gnm_live.fitting.objective import HeadObjective

from .sequence import Refinement, SequenceFitter


class MultiviewFitter(SequenceFitter):
    def initialize(self):
        median = np.median(self.data.identity[self.candidate], axis=0)
        identity = torch.as_tensor(median, device=self.device)
        self.objective = HeadObjective(self.head, identity)
        return self.head.canonical(identity), None

    def refine(self, shape, first, limit):
        keys = self.select_keys(shape, first, limit, first.mask.sum(1))
        updated = self.joint_fit(shape, first, keys)
        if not np.isfinite(updated.cost):
            raise ValueError("Nonfinite joint identity cost")
        return Refinement(updated.canonical, keys, (updated.initial_cost, updated.cost))
