"""Fixed-identity, one-frame specialization of the original nonlinear problem.

The observations, identity, wall, motion Gram matrices and past motion are
constant throughout all retries of a frame. Candidate residuals and contact
searches are always recomputed at the trial state.
"""

import ctypes as ct
from dataclasses import replace
from math import sqrt

import torch

from gnm_live.cuda.bindings import launch, library
from gnm_live.cuda.graphs import Graph
from gnm_live.fitting.device_loop import check, stream
from gnm_live.fitting.hulls import grouped_hulls
from gnm_live.fitting.linear_system import MINIMUM_DIAGONAL, RIDGE, triangular
from gnm_live.fitting.objective import Linearization, rotation_rows
from gnm_live.fitting.objective_evaluation import Motion, combine_cost
from gnm_live.fitting.oral_contacts import HEAD_JOINT, TONGUE
from gnm_live.fitting.solver import FitBuffers
from gnm_live.geometry.projection import project
from gnm_live.layout import DYNAMIC, EXPRESSIONS, JOINTS, TRANSLATION


class _Parts(ct.Structure):
    _fields_ = [
        ("rows", ct.c_void_p * 8),
        ("start", ct.c_int * 9),
        ("scale", ct.c_float * 8),
    ]


def pack(jacobians, weights):
    assert len(jacobians) == 8 and all(j.is_contiguous() for j in jacobians)
    pack_info = _Parts()
    for i, (j, weight) in enumerate(zip(jacobians, weights, strict=True)):
        pack_info.rows[i] = j.data_ptr()
        pack_info.start[i + 1] = pack_info.start[i] + j.numel()
        pack_info.scale[i] = weight
    out = jacobians[0].new_empty((1, pack_info.start[8] // DYNAMIC, DYNAMIC))
    check(
        library("assembly").join(
            stream(),
            ct.byref(pack_info),
            ct.c_void_p(out.data_ptr()),
            max(j.numel() for j in jacobians),
        ),
        "pack contact rows",
    )
    return out


def direction(system, damping):
    # A retry starts with the undamped matrix. Only the scratch copy changes.
    matrix = system.hessian.clone()
    penalty = torch.empty_like(system.gradient)
    launch("assembly", "damp", matrix, damping, penalty, MINIMUM_DIAGONAL, RIDGE)
    rhs = -system.gradient[:, :, None]
    # Exactly one RHS. The unbatched path avoids a pointer-array setup for
    # each of the triangular solves and preserves the original arithmetic.
    factor, status = torch.linalg.cholesky_ex(matrix[0])
    change = triangular(factor, triangular(factor, rhs[0]), True).mT
    prediction = (change * (penalty * change + rhs.squeeze(-1))).sum()
    return change, prediction, status == 0


# Use a small fraction of the approximate depth curvature as an upper bound
# on the inter-frame translation penalty in the live monocular tracker.
DEPTH_PRIOR_FRACTION = 0.01
RADIAL_NOISE_PX = 0.5


def translation_precision(pixels, reference, scale, previous, original):
    """Match translation regularization to the available image-scale evidence.

    For a rigid face with roughly common depth Z, after removing image-plane
    motion, d(pixel)/dZ is approximately -(pixel - weighted centre) / Z.
    Use the previous root depth and freeze this estimate throughout LM so that
    both the trial cost and the normal equations use the same scalar weight.
    """
    weights = scale.square()
    mass = weights.sum().clamp_min(1e-9)
    center = (weights[..., None] * pixels).sum(dim=-2, keepdim=True) / mass
    centered = pixels - center
    spread = (weights * centered.square().sum(-1)).sum()
    depth = previous[-1, TRANSLATION][-1]
    curvature = spread / depth.square().clamp_min(0.1**2)

    # Project the residual onto uniform expansion of the face. Pure 2D shifts
    # cancel because the weighted radial directions sum to zero. A subpixel
    # change keeps strong smoothing, while coherent expansion releases it.
    radial = (weights * ((pixels - reference) * centered).sum(-1)).sum()
    radial_px = radial.abs() / (mass * spread).clamp_min(1e-8).sqrt()
    ratio = DEPTH_PRIOR_FRACTION + (RADIAL_NOISE_PX / radial_px.clamp_min(0.01)) ** 4
    return torch.minimum(original, ratio * curvature)


class NormalWorkspace(FitBuffers):
    """One fixed-identity normal system with two constant history frames."""

    def __init__(self, objective, canonical, action, observations):
        super().__init__(objective, canonical, action, observations)
        self.previous_projection = torch.zeros_like(observations.pixels)
        self.system = None
        self.head = objective.head
        self.history = (
            action.new_zeros(2, DYNAMIC),
            action.new_zeros(2, JOINTS, 3, 3),
            action.new_zeros(2),
        )
        # Live regularization uses a device diagonal so edits do not recapture the graph.
        self.expression_weight = self.pose_weight = 0.0
        self.prepare = Graph(self.constants)
        self.prepare()
        (
            self.scale,
            self.identity_cost,
            self.wall,
            self.velocity,
            self.acceleration,
            self.orientation_weight,
            self.shift_weight,
            self.finite,
        ) = self.prepare.result
        self._attempt()

    def constants(self):
        head = self.head
        past, rotations, available = self.history
        coeff = self.canonical.identity
        prior = (self.objective.precision * (coeff - self.objective.center).square()).sum()
        wall = self.objective.wall.head.canonical(coeff)
        tuning = self.objective.tuning
        velocity = head.gram * (tuning["velocity"] * available[0])
        acceleration = head.gram * (tuning["acceleration"] * available[1])
        orientation = head.rotation_weights.repeat_interleave(9) * available[0] / (JOINTS * 9)
        shift = tuning["translation"] * available[0] / 3
        scale = self.observations.scale()
        if len(self.observations.cameras) == 1:
            shift = translation_precision(
                self.observations.pixels, self.previous_projection, scale, past, shift
            )
        return (
            scale,
            prior,
            wall,
            velocity,
            acceleration,
            orientation,
            shift,
            coeff.isfinite().all(),
        )

    def motion(self, state, geom):
        previous, past_rotations, _ = self.history
        dv = state.new_empty(1, EXPRESSIONS)
        da = torch.empty_like(dv)
        dt = state.new_empty(1, 3)
        dr = state.new_empty(1, JOINTS * 9)
        assert geom.rotations.stride()[-3:] == (12, 3, 1)
        check(
            library("assembly").deltas(
                stream(),
                *(
                    ct.c_void_p(t.data_ptr())
                    for t in (
                        previous,
                        state,
                        past_rotations,
                        geom.rotations,
                        dv,
                        da,
                        dt,
                        dr,
                    )
                ),
            ),
            "motion differences",
        )
        return Motion(dr, dt, dv, da, dv @ self.velocity, da @ self.acceleration)

    def add_motion(self, state, geom, motion, hessian, gradient):
        rows = rotation_rows(self.head, geom)
        scaled = rows.mT * self.orientation_weight
        launch(
            "assembly",
            "motion",
            state,
            motion.translation,
            self.shift_weight,
            self.velocity,
            self.acceleration,
            motion.velocity_gradient,
            motion.acceleration_gradient,
            scaled @ rows,
            scaled @ motion.rotation.unsqueeze(-1),
            self.expression_weight,
            self.pose_weight,
            hessian,
            gradient,
        )

    def evaluate(self, action, linearize):
        obj = self.objective
        head = self.head
        geom = head.forward(self.canonical, action, linearize=linearize)
        pixels, residual, jac = project(head, geom, self.observations, self.scale)
        outer = list(obj.anatomy.surface_contacts(geom))
        motion = self.motion(action, geom)
        inside = obj.wall.head.forward(self.wall, action)
        if linearize:
            rotation = inside.rotations[:, HEAD_JOINT : HEAD_JOINT + 1]
            inside = replace(inside, jacobian=torch.matmul(rotation, obj.basis[None]).contiguous())
        skin_hulls, wall = grouped_hulls(obj, geom, inside)
        outer.extend(skin_hulls)
        terms = outer + wall
        for i, term in enumerate(terms):
            factor = obj.tuning.contact(term.name, inner=i >= len(outer))
            term.residual.mul_(factor)
            if linearize:
                term.jacobian.mul_(factor)
        factors = [sqrt(head.loss_weights[t.name] / t.residual.numel()) for t in terms]
        value, contact, inner = combine_cost(
            self,
            action,
            residual,
            [t.residual for t in terms],
            factors,
            motion,
            linearize,
        )
        regularizer = obj.tuning.diagonal * action
        value += (action * regularizer).sum()
        hessian = gradient = None
        if linearize:
            hessian = jac.mT @ jac
            gradient = (jac.mT @ residual.unsqueeze(-1)).squeeze(-1)
            j = pack([t.jacobian for t in outer], factors[: len(outer)])
            hessian.baddbmm_(j.mT, j)
            gradient += (j.mT @ contact.unsqueeze(-1)).squeeze(-1)
            self.add_motion(action, geom, motion, hessian, gradient)
            gradient += regularizer
            hessian.diagonal(dim1=1, dim2=2).add_(obj.tuning.diagonal)

            # The extra wall has only the 32 tongue columns. No shape,
            # lip or rigid-motion cross products are introduced here.
            wall_j = torch.cat(
                [
                    term.jacobian.mul_(scale)
                    for term, scale in zip(wall, factors[len(outer) :], strict=True)
                ],
                1,
            )
            hessian[:, TONGUE, TONGUE].baddbmm_(wall_j.mT, wall_j)
            gradient[:, TONGUE] += (wall_j.mT @ inner.unsqueeze(-1)).squeeze(-1)
        return Linearization(value, hessian, gradient, geom.rotations, pixels)

    def _attempt(self):
        system = self.system if self.system is not None else self.evaluate(self.actions, True)
        delta, prediction, valid = direction(system, self.damping)
        trial = self.actions + delta
        candidate = self.evaluate(trial, False)
        valid = valid & trial.isfinite().all() & self.finite
        summary = torch.stack((system.value, candidate.value, prediction, valid))
        return (
            summary,
            trial,
            self.canonical,
            self.observations.cameras,
            system,
            candidate,
        )
