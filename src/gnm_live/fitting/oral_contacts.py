"""Anatomical mouth-wall contacts used in GNM fitting.

The outer skin and eye constraints are unchanged. An additional 406 interior
queries are tested only against the tongue tip and middle. Their Jacobian
has exactly the 32 tongue-expression columns. There is no virtual surface.
"""

import copy
from dataclasses import fields, replace

import numpy as np
import torch

from gnm_live.geometry.contacts import Anatomy
from gnm_live.geometry.head_model import Topology
from gnm_live.layout import FULL_VERTICES, GNM_HEAD, MODEL

TONGUE = slice(350, 382)
TONGUE_TERMS = tuple(f"tongue_{region}_intersection" for region in ("tip", "middle", "back"))
FRONT = TONGUE_TERMS[:2]
HEAD_JOINT = 1


def inner_vertices():
    with np.load(MODEL / GNM_HEAD) as source:
        groups = source["vertex_group_names"].tolist()
        return np.flatnonzero(source["vertex_groups"][groups.index("mouth_sock")] > 1e-4)


class WallContacts(Anatomy):
    """Use only Anatomy._hull, with its own vertex map and no eye or lip rows."""

    def __init__(self, head, mouth=None):
        self.head = copy.copy(head)
        device = head.indices.device
        inner = torch.as_tensor(
            inner_vertices() if mouth is None else mouth.inner,
            dtype=torch.long,
            device=device,
        )
        external = head.indices[head.contact_indices[TONGUE_TERMS[0] + "_q"]]
        assert len(inner) == 406 and len(external) == 400
        assert not torch.isin(inner, external).any()
        indices = {}
        for name in TONGUE_TERMS:
            assert torch.equal(head.indices[head.contact_indices[name + "_q"]], external)
            assert abs(head.offsets[name + "_pad"] - 0.002) < 1.0e-8
            for suffix in ("_tri", "_v"):
                k = name + suffix
                indices[k] = head.indices[head.contact_indices[k]]
            indices[name + "_q"] = inner
        ids = torch.cat([a.flatten() for a in indices.values()]).unique()
        remap = ids.new_full((FULL_VERTICES,), -1)
        remap[ids] = torch.arange(len(ids), device=device)
        self.head.indices = ids
        self.head.compact = Topology(
            **{f.name: getattr(head.full, f.name).index_select(0, ids) for f in fields(Topology)}
        )
        self.head.contact_indices = {k: remap[index] for k, index in indices.items()}
        self.head.hulls = TONGUE_TERMS
        self.inner_count = len(inner)
        self.outer_count = len(external)

        mesh = self.head.compact
        self.basis = mesh.expression_basis[:, :, TONGUE].contiguous()
        # Every vertex moved by a tongue expression has a single rigid head weight.
        # The inner wall has no such weights. R_head @ basis is exact on this block.
        moved = self.basis.ne(0).any(dim=(1, 2))
        head_weight = (mesh.weights * (mesh.bones == HEAD_JOINT)).sum(1)
        if not torch.all(head_weight[moved] == 1):
            raise ValueError("Non-rigid tongue vertices require full skinning derivatives")
        for name in FRONT:
            if moved[self.head.contact_indices[name + "_q"]].any():
                raise ValueError("The wall cannot move under a tongue expression")

    def geometry(self, canonical, actions, linearize):
        """The wall shape can be cached while identity stays fixed."""
        geom = self.head.forward(canonical, actions)
        if not linearize:
            return geom
        rotation = geom.rotations[:, HEAD_JOINT : HEAD_JOINT + 1]
        jac = torch.matmul(rotation, self.basis[None]).contiguous()
        return replace(geom, jacobian=jac)

    def evaluate(self, geometry):
        for name in FRONT:
            yield self._hull(name, geometry)
