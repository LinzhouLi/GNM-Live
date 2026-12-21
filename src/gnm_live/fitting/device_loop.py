"""A CUDA WHILE node around the existing full LM attempt.

Torch owns all storage and the exact same linearization/solve/validation as
the host path. CUDA accepts or rejects and adjusts damping on the device.
"""

import ctypes as ct
import weakref

import torch

from gnm_live.cuda.bindings import library
from gnm_live.fitting.solver import (
    INITIAL_DAMPING,
    MAX_DAMPING,
    MIN_DAMPING,
    RELATIVE_TOLERANCE,
)

Pointer = ct.c_void_p


class _Buffers(ct.Structure):
    _fields_ = [
        (name, Pointer)
        for name in (
            "action",
            "damping",
            "summary",
            "trial",
            "current_r",
            "trial_r",
            "current_uv",
            "trial_uv",
            "rotation",
            "pixels",
            "status",
        )
    ] + [(name, ct.c_int) for name in ("params", "joints", "stride", "coordinates")]


class _Limits(ct.Structure):
    _fields_ = [
        (name, ct.c_double) for name in ("initial_damping", "minimum", "maximum", "tolerance")
    ] + [("max_accepted", ct.c_int), ("max_attempts", ct.c_int)]


def check(status, field):
    if status:
        raise RuntimeError(f"Conditional LM graph: {field} failed, CUDA status {status}")


def stream():
    return Pointer(torch.cuda.current_stream().cuda_stream)


class DeviceLoop:
    """Fixed dynamic shape and stopping limits. Other problems retain the CPU loop."""

    def __init__(self, workspace, steps):
        self.workspace = w = workspace
        self.steps = steps
        self.dll = library("loop")
        attempt = Pointer()
        # Pin the torch graph and its private allocator pool for the lifetime
        # of the native graph. The clone references its intermediate tensors.
        linearization = Pointer()
        self.linear_pool = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.linear_pool):
            w.system = w.evaluate(w.actions, True)
            status = self.dll.clone_attempt(stream(), ct.byref(linearization))
        check(status, "clone linearization")
        self.pool = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.pool):
            self.outputs = w._attempt()
            status = self.dll.clone_attempt(stream(), ct.byref(attempt))
        check(status, "clone")
        summary, trial, _, _, current, candidate = self.outputs
        r = current.rotations
        assert r.stride()[-2:] == (3, 1) and r.stride() == candidate.rotations.stride()
        self.rotation = torch.empty_like(r, memory_format=torch.contiguous_format)
        self.pixels = torch.empty_like(current.pixels)
        self.status = torch.empty(6, dtype=torch.float64, device=w.actions.device)
        contiguous = [
            w.actions,
            w.damping,
            summary,
            trial,
            current.pixels,
            candidate.pixels,
        ]
        assert all(x.dtype == torch.float32 and x.is_contiguous() for x in contiguous)
        buffers = _Buffers(
            *(
                v.data_ptr()
                for v in (
                    w.actions,
                    w.damping,
                    summary,
                    trial,
                    r,
                    candidate.rotations,
                    current.pixels,
                    candidate.pixels,
                    self.rotation,
                    self.pixels,
                    self.status,
                )
            ),
            w.actions.numel(),
            r.shape[1],
            r.stride(1),
            self.pixels.numel(),
        )
        limits = _Limits(
            INITIAL_DAMPING,
            MIN_DAMPING,
            MAX_DAMPING,
            RELATIVE_TOLERANCE,
            steps,
            steps + 2,
        )
        self.graph = Pointer()
        check(
            self.dll.build_loop(
                attempt,
                linearization,
                ct.byref(buffers),
                ct.byref(limits),
                ct.byref(self.graph),
            ),
            "instantiate",
        )
        self.finalize = weakref.finalize(self, self.dll.destroy_loop, self.graph)
