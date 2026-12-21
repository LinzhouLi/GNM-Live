"""cuBLASLt plans for the exact shapes and epilogues of both ViTs."""

import ctypes as ct
import json
import weakref
from pathlib import Path

import torch

from gnm_live.cuda.bindings import library

BUILTIN = Path(__file__).resolve().parent / "profiles"
WORKSPACE_BYTES = 16 * 1024 * 1024
Ptr = ct.c_void_p


def check(status):
    if status:
        raise RuntimeError(f"ViT GEMM status {status} (CUDA errors use a 1000 offset)")


def pointer(x):
    return Ptr(x.data_ptr()) if x is not None else Ptr()


class ProfileUnavailable(RuntimeError):
    """No accelerator profile matches the current GPU and library versions."""


class Engine:
    """One owner per stream. All plans share a single serial scratch allocation."""

    def __init__(self, *, network="glr_large", calibrate=False, half_math=False):
        from gnm_live.layout import HOME

        if network not in ("glr_large", "gmr"):
            raise ValueError(f"Unsupported ViT {network}")
        suffix = ("-gmr" if network == "gmr" else "") + ("-f16.json" if half_math else "-f32.json")
        local = HOME / ".cache" / ("local" + suffix)
        self.half_math = half_math
        self.split_rows = half_math
        self.calibrate = calibrate
        self.path = local if calibrate else BUILTIN / ("rtx4090" + suffix)
        self.dll = library("vit_lt")
        self.handle = Ptr()
        check(self.dll.create_handle(ct.byref(self.handle)))
        self.finalize = weakref.finalize(self, self.dll.destroy_handle, self.handle)
        self.workspace = torch.empty(WORKSPACE_BYTES, device="cuda", dtype=torch.uint8)
        self.plans = {}
        self.platform = dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cublas_lt=self.dll.lt_version(),
            workspace=WORKSPACE_BYTES,
        )
        if self.half_math:
            self.platform["accumulation"] = "fp16"
        self.choices = {}
        if not calibrate:
            for candidate in (self.path, local):
                if candidate.is_file():
                    saved = json.loads(candidate.read_text())
                    if self.platform == saved["platform"]:
                        self.choices = saved["choices"]
                        self.path = candidate
                        break
            if not self.choices:
                raise ProfileUnavailable("Missing cuBLASLt profile. Run gnm-live tune.")

    def save(self):
        if self.path.parent == BUILTIN:
            raise ValueError("Built-in profiles cannot be overwritten")
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.path.write_text(
            json.dumps(dict(platform=self.platform, choices=self.choices), indent=2)
        )

    def build(self, key, data):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("All ViT shapes must be prepared before capture")
        handle = Ptr()
        count = ct.c_int()
        check(
            self.dll.make_plan(
                self.handle,
                *key,
                int(self.half_math),
                pointer(self.workspace),
                ct.c_size_t(WORKSPACE_BYTES),
                ct.byref(handle),
                ct.byref(count),
            )
        )
        weakref.finalize(self, self.dll.destroy_plan, handle)
        name = "_".join(map(str, key))
        if self.calibrate:
            times = (ct.c_float * count.value)()
            check(self.dll.tune(Ptr(torch.cuda.current_stream().cuda_stream), handle, *data, times))
            index = min(range(count.value), key=times.__getitem__)
            if times[index] >= 1.0e8:
                raise RuntimeError(f"No valid GEMM for {name}")
            self.choices[name] = dict(
                index=index, count=count.value, time_us=times[index], first_us=times[0]
            )
            print(name, index, round(times[index], 2), "us", flush=True)
        choice = self.choices[name]
        if count.value != choice["count"]:
            raise RuntimeError("GEMM heuristics changed. Regenerate tuning profile.")
        self.plans[key] = (handle, choice["index"])

    def linear(self, op, x, gelu, add):
        x = x.contiguous()
        assert x.shape == (1, x.shape[1], op.in_features) and x.dtype == torch.float16
        out = x.new_empty(1, x.shape[1], op.out_features)
        if add is not None:
            assert add.shape == out.shape and add.is_contiguous() and add.dtype == x.dtype
        # 1026 and 1030 rows both cost a whole extra tile wave. Schedule
        # the tail as a second GEMM into its final slice, with no concatenation
        # or change to the token order. Only row-independent projections split.
        split = (
            self.split_rows
            and add is None
            and op.in_features == 1024
            and (
                (x.shape[1] == 1026 and op.out_features == 4096 and gelu)
                or (x.shape[1] in (1026, 1030) and op.out_features == 2048 and not gelu)
            )
        )
        if split:
            self._multiply(op, x[:, :1024], gelu, None, out[:, :1024])
            self._multiply(op, x[:, 1024:], gelu, None, out[:, 1024:])
        else:
            self._multiply(op, x, gelu, add, out)
        return out

    def _multiply(self, op, x, gelu, add, out):
        weight = op.weight
        key = (
            x.shape[1],
            op.in_features,
            op.out_features,
            int(op.bias is not None),
            int(gelu),
            int(add is not None),
        )
        data = tuple(pointer(z) for z in (weight, x, op.bias, add, out))
        if key not in self.plans:
            self.build(key, data)
        handle, index = self.plans[key]
        check(self.dll.execute(Ptr(torch.cuda.current_stream().cuda_stream), handle, index, *data))


def enable(model, engine):
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight.dtype == torch.float16:
            module.engine = engine
    return model
