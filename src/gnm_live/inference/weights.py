"""Load named FP32 arrays into native modules. Runtime requires no LiteRT."""

import numpy as np
import torch

from gnm_live.inference.glr import GLRLarge
from gnm_live.inference.gmr import GMR
from gnm_live.inference.transformer import Attention
from gnm_live.layout import MODEL, NETWORK_WEIGHTS


def load_model(name, *, accelerated=True, device="cuda", root=MODEL):
    """Load a single ViT. Retain FP32 on the geometrically sensitive layers."""
    cls = {"glr_large": GLRLarge, "gmr": GMR}[name]
    with torch.device("meta"):
        model = cls()
    with np.load(root / NETWORK_WEIGHTS[name], allow_pickle=False) as weights:
        tensors = {key: torch.from_numpy(weights[key]) for key in weights.files}
    model.load_state_dict(tensors, strict=True, assign=True)
    model = model.requires_grad_(False).eval()
    # Folded patch normalization, geometry and prediction heads are
    # sensitive to rounding. Both networks use one policy for all frames.
    precise_prefixes = (
        ("encoder.patch.", "heads.", "log_variance.")
        if name == "glr_large"
        else (
            "encoder.patch.",
            "frequencies",
            "camera_",
            "norm.",
            "identity.",
            "expression.",
            "rotation.",
            "translation.",
        )
    )
    for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        precise = key.startswith(precise_prefixes)
        tensor.data = tensor.to(device=device, dtype=torch.float32 if precise else torch.float16)
    model.encoder.patch.to(memory_format=torch.channels_last)
    for module in model.modules():
        if isinstance(module, Attention):
            module.tile = 32 if accelerated else None
    if accelerated:
        from gnm_live.inference.cublas_lt import Engine, enable

        enable(model, Engine(network=name))
        fast = Engine(half_math=True, network=name)
        enable(model.encoder.layers, fast)
        # Keep residual projections and softmax reductions in FP32.
        for key, layer in model.named_modules():
            if hasattr(layer, "engine") and key.split(".")[-1] in ("q", "kv", "up"):
                layer.engine = fast
    return model
