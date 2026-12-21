"""Single-image SDPA for 64-dimensional FP16 heads, query scaling folded into Q."""

import ctypes as ct

import torch

from gnm_live.cuda.bindings import library


def attention(q, k, v, tile):
    if (
        q.shape[:2] != (1, 16)
        or k.shape[:2] != (1, 16)
        or k.shape != v.shape
        or k.stride() != v.stride()
        or min(q.shape[2], k.shape[2]) < 1
        or tile not in (32, 64)
        or any(
            t.dtype != torch.float16
            or t.shape[-1] != 64
            or t.device.index != torch.cuda.current_device()
            or t.stride(2) % 8
            or t.stride(1) % 8
            or t.stride(-1) != 1
            or t.data_ptr() % 16 != 0
            or not t.is_cuda
            for t in (q, k, v)
        )
    ):
        raise ValueError("Expected single image CUDA FP16 Q/K/V, 16 heads, 64 channels")
    m, n = q.shape[2], k.shape[2]
    out = q.new_empty((1, m, 1024))
    rc = library("attention").self_attention(
        ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        *(ct.c_void_p(t.data_ptr()) for t in (q, k, v, out)),
        m,
        n,
        q.stride(2),
        q.stride(1),
        k.stride(2),
        k.stride(1),
        tile,
    )
    if rc:
        raise RuntimeError(f"Attention failed with CUDA {rc}")
    return out
