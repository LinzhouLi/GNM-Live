"""Full-resolution, per-frame output. Copies isolate graph scratch from clients."""

import torch

from gnm_live.cuda.graphs import Graph
from gnm_live.layout import DYNAMIC, IDENTITY


class Surface:
    """Preallocate one immutable-shape workspace."""

    def __init__(self, head):
        self.head = head
        self.identity = torch.zeros((IDENTITY,), device="cuda")
        self.dynamic = torch.zeros((1, DYNAMIC), device="cuda")
        self.dynamic[0, -1] = 0.6
        self.make_shape = Graph(lambda: head.canonical(self.identity, full=True))
        self.shape = self.make_shape()
        self.pose = Graph(lambda: head.forward(self.shape, self.dynamic).vertices[0])
        self.reset()

    def reset(self):
        self.version = None

    def mesh(self, frame):
        # The version belongs to the returned pose. A just-accepted refinement
        # is committed for the next frame only.
        if self.version != frame.version:
            self.identity.copy_(frame.canonical.identity)
            self.make_shape()
            self.version = frame.version
        self.dynamic.copy_(frame.dynamic)
        return self.pose().clone()
