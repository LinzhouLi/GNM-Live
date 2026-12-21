"""Damped normal equations. No dense matrix over the entire sequence."""

import torch

from gnm_live.layout import DYNAMIC

MINIMUM_DIAGONAL = 1.0e-7
RIDGE = 1.0e-9


def damped(matrix, damping):
    result = matrix.clone()
    diagonal = result.diagonal(dim1=-2, dim2=-1)
    penalty = diagonal.clamp_min(MINIMUM_DIAGONAL) * damping + RIDGE
    diagonal += penalty
    return result, penalty


def triangular(factor, rhs, transpose=False):
    return torch.linalg.solve_triangular(factor.mT if transpose else factor, rhs, upper=transpose)


def solve(system, damping):
    matrix, gradient = system.hessian, system.gradient
    local, penalty = damped(matrix[:, :DYNAMIC, :DYNAMIC], damping)
    rhs = -gradient[:, :DYNAMIC, None]
    flags = []
    # The dynamic-only solve has its own in-place CUDA path.
    # Eliminate local actions in parallel. Only the shared identity and
    # optional focal lengths couple different keyframes.
    factor, status = torch.linalg.cholesky_ex(local)
    flags.append(status)
    cross = matrix[:, :DYNAMIC, DYNAMIC:]
    projected = triangular(factor, torch.cat([cross, rhs], 2))
    coupling, target = projected[:, :, :-1], projected[:, :, -1:]
    stacked = coupling.flatten(0, 1)
    global_matrix, global_penalty = damped(matrix[:, DYNAMIC:, DYNAMIC:].sum(0), damping)
    global_gradient = gradient[:, DYNAMIC:].sum(0)
    complement = global_matrix - stacked.T @ stacked
    reduced_rhs = -global_gradient[:, None] - stacked.T @ target.flatten(0, 1)
    reduced_factor, reduced_status = torch.linalg.cholesky_ex(complement)
    flags.append(reduced_status)
    shared_change = triangular(reduced_factor, triangular(reduced_factor, reduced_rhs), True)
    change = triangular(factor, target - coupling @ shared_change, True)
    shared_change = shared_change[:, 0]
    change = change.squeeze(-1)
    predicted = (change * (penalty * change + rhs.squeeze(-1))).sum()
    predicted += (shared_change * (global_penalty * shared_change - global_gradient)).sum()
    valid = torch.cat([status.reshape(-1) for status in flags]).eq(0).all()
    return change, shared_change, predicted, valid
