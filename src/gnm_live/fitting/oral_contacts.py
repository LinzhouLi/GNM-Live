"""Anatomical mouth-wall contacts used in the online GNM fit.

The outer skin and eye constraints are unchanged. An additional 406 interior
queries are tested only against the tongue tip and middle. Their Jacobian
has exactly the 32 tongue-expression columns. There is no virtual surface.
"""

import copy
from dataclasses import fields, replace
from math import sqrt

import numpy as np
import torch

from gnm_live.geometry.contacts import Anatomy
from gnm_live.geometry.head_model import Topology
from gnm_live.layout import FULL_VERTICES, GNM_HEAD, MODEL

from .objective import Objective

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

    def geometry(self, identity, actions, *, linearize, joint):
        canonical = self.head.canonical(identity)
        return self.head.forward(canonical, actions, linearize=linearize, joint=joint)

    def evaluate(self, geometry, terms=TONGUE_TERMS):
        for term in terms:
            yield self._hull(term, geometry)


class HeadObjective(Objective):
    """Extend the joint objective with inner-mouth distance and tongue-only derivatives."""

    def __init__(self, head, anchor, wall):
        super().__init__(head, anchor)
        self.wall = wall
        mesh = wall.head.compact
        self.basis = mesh.expression_basis[:, :, TONGUE].contiguous()
        # Every vertex moved by a tongue expression has a single rigid head weight.
        # The inner wall has no such weights. R_head @ basis is exact on this block.
        moved = self.basis.ne(0).any(dim=(1, 2))
        head_weight = (mesh.weights * (mesh.bones == HEAD_JOINT)).sum(1)
        if not torch.all(head_weight[moved] == 1):
            raise ValueError("Non-rigid tongue vertices require full skinning derivatives")
        for name in FRONT:
            if moved[wall.head.contact_indices[name + "_q"]].any():
                raise ValueError("The wall cannot move under a tongue expression")

    def contact_rows(self, identity, actions, linearize):
        # Recompute both surfaces under the current parameters on every trial.
        geom = self.wall.geometry(identity, actions, linearize=False, joint=False)
        if linearize:
            rotation = geom.rotations[:, HEAD_JOINT : HEAD_JOINT + 1]
            jac = torch.matmul(rotation, self.basis[None]).contiguous()
            geom = replace(geom, jacobian=jac)
        return self.wall.evaluate(geom, FRONT)

    def evaluate(self, canonical, actions, observations, scale, *, fit_focal=False, linearize=True):
        result = super().evaluate(
            canonical, actions, observations, scale, fit_focal=fit_focal, linearize=linearize
        )
        rows, residuals = [], []
        for term in self.contact_rows(canonical.identity, actions, linearize):
            factor = sqrt(self.head.loss_weights[term.name] / term.residual.numel())
            factor = factor * self.tuning.contact(term.name, inner=True)
            residual = term.residual * factor
            result.value += residual.square().sum()
            if linearize:
                rows.append(term.jacobian.mul_(factor))
                residuals.append(residual)
        if linearize:
            # Both J^T r and J^T J use the same 32 columns. No wall cross-terms.
            j = torch.cat(rows, dim=1)
            r = torch.cat(residuals, dim=1)
            result.hessian[:, TONGUE, TONGUE].baddbmm_(j.mT, j)
            result.gradient[:, TONGUE] += (j.mT @ r.unsqueeze(-1)).squeeze(-1)
        return result
