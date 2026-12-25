"""Least-squares assembly for shared identity and per-instant action blocks."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from gnm_live.fitting.oral_contacts import TONGUE, WallContacts
from gnm_live.geometry.contacts import Anatomy
from gnm_live.geometry.projection import project
from gnm_live.layout import (
    ANGLES,
    DYNAMIC,
    EXPRESSION,
    EXPRESSIONS,
    HEAD_ROTATION,
    IDENTITY,
)
from gnm_live.tuning import Tuning


@dataclass
class Linearization:
    value: Tensor
    hessian: Tensor | None
    gradient: Tensor | None
    rotations: Tensor
    pixels: Tensor


def rotation_rows(head, geometry):
    # Axis j changes every descendant orientation Q via [axis_j]_x Q.
    axes = geometry.axes.reshape(-1, ANGLES, 3)
    skew = torch.linalg.cross(axes[:, :, None, :], head.identity_matrix[None, None], dim=-1).mT
    derivatives = skew[:, None] @ geometry.rotations[:, :, None]
    return (
        (derivatives * head.ancestors[None, :, :, None, None]).permute(0, 1, 3, 4, 2).flatten(1, 3)
    )


class HeadObjective:
    """Joint keyframe residuals, with a prior centered at the registration identity."""

    def __init__(self, head, initial_identity):
        self.head = head
        self.anatomy = Anatomy(head)
        self.wall = WallContacts(head)
        self.center = initial_identity.detach().clone()
        self.precision = head.identity_prior * (1.0 / IDENTITY)
        self.tuning = Tuning(head, self.precision)

    def evaluate(self, canonical, actions, observations, scale, *, fit_focal=False, linearize=True):
        """Linearize per-frame dynamic and shared identity blocks in that order."""
        head = self.head
        frames = len(actions)
        geometry = head.forward(canonical, actions, linearize=linearize, joint=True)
        pixels, residual, rows = project(head, geometry, observations, scale, fit_focal)
        cost = residual.square().sum()
        hessian = gradient = None
        if linearize:
            hessian = rows.mT @ rows
            gradient = (rows.mT @ residual.unsqueeze(-1)).squeeze(-1)

        contact_rows = []
        contact_values = []
        for term in self.anatomy.evaluate(geometry):
            multiplier = math.sqrt(head.loss_weights[term.name] / term.residual.numel())
            multiplier = multiplier * self.tuning.contact(term.name)
            weighted = term.residual * multiplier
            cost += weighted.square().sum()
            if linearize:
                contact_rows.append(term.jacobian.mul_(multiplier))
                contact_values.append(weighted)
        if linearize:
            contacts = torch.cat(contact_rows, 1)
            width = contacts.size(-1)
            hessian[:, :width, :width].baddbmm_(contacts.mT, contacts)
            gradient[:, :width] += (
                contacts.mT @ torch.cat(contact_values, 1).unsqueeze(-1)
            ).squeeze(-1)

        for block, weight in (
            (EXPRESSION, self.tuning["joint_expression"] / EXPRESSIONS),
            (HEAD_ROTATION, self.tuning["pose"] / 3),
        ):
            cost += actions[:, block].square().sum() * (weight / frames)
            if linearize:
                hessian.diagonal(dim1=1, dim2=2)[:, block] += weight / frames
                gradient[:, block] += actions[:, block] * (weight / frames)
        # Count the identity prior once when forming the shared Schur complement.
        delta = canonical.identity - self.center
        cost += (self.precision * delta.square()).sum()
        if linearize:
            cols = slice(DYNAMIC, DYNAMIC + IDENTITY)
            prior = self.precision / frames
            gradient[:, cols] += delta * prior
            hessian.diagonal(dim1=1, dim2=2)[:, cols] += prior
        result = Linearization(cost, hessian, gradient, geometry.rotations, pixels)
        self._add_wall(result, canonical.identity, actions, linearize)
        return result

    def _add_wall(self, result, identity, actions, linearize):
        wall = self.wall.geometry(self.wall.head.canonical(identity), actions, linearize)
        rows, residuals = [], []
        for term in self.wall.evaluate(wall):
            factor = math.sqrt(self.head.loss_weights[term.name] / term.residual.numel())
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
