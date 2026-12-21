"""Zero-copy CUDA calls. Each native function takes the Torch stream first."""

import ctypes
import os
from functools import lru_cache

import torch

from gnm_live.layout import LIB


@lru_cache
def library(module: str):
    return ctypes.CDLL(str(LIB / (module + (".dll" if os.name == "nt" else ".so"))))


def launch(module: str, function: str, *arguments) -> None:
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device)
    packed = [ctypes.c_void_p(stream.cuda_stream)]
    for value in arguments:
        if isinstance(value, torch.Tensor):
            if not value.is_contiguous() or not value.is_cuda or value.device.index != device:
                raise ValueError(f"{function} requires contiguous tensors on cuda:{device}")
            if value.dtype not in (
                torch.float32,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise TypeError(f"Unsupported type {value.dtype} for {function}")
            packed.append(ctypes.c_void_p(value.data_ptr()))
        elif value is None:
            packed.append(ctypes.c_void_p())
        elif isinstance(value, float):
            packed.append(ctypes.c_float(value))
        else:
            packed.append(ctypes.c_int(int(value)))
    status = getattr(library(module), function)(*packed)
    if status:
        raise RuntimeError(f"{module}.{function} CUDA error {status}")
