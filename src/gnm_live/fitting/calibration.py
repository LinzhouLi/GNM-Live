"""One pixel focal length shared by a single camera across all selected frames."""

from dataclasses import replace

from gnm_live.layout import DYNAMIC, IDENTITY


def reduce_focal(system, direction):
    """J_f = ratio * J_fx + J_fy. Contract before LM damping and Schur elimination."""
    full = system.hessian
    assert full.ndim == 3 and full.shape[1:] == (DYNAMIC + IDENTITY + 2,) * 2
    reduced = full[:, :-1, :-1].contiguous()
    cross = full[:, :-2, -2:] @ direction
    reduced[:, -1, :-1] = cross
    reduced[:, :-1, -1] = cross
    reduced[:, -1, -1] = ((full[:, -2:, -2:] @ direction) * direction).sum(-1)
    gradient = system.gradient[:, :-1].clone()
    gradient[:, -1] = system.gradient[:, -2:] @ direction
    return replace(system, hessian=reduced, gradient=gradient)
