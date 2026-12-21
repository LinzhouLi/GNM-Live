"""Preview full meshes with a depth buffer. No optimization state is changed."""

import torch

from gnm_live.cuda.bindings import launch
from gnm_live.layout import FULL_VERTICES


def overlay(head, vertices, intrinsics, rgb):
    frames, height, width, channels = rgb.shape
    if (
        vertices.shape != (frames, FULL_VERTICES, 3)
        or vertices.dtype != torch.float32
        or intrinsics.shape != (frames, 4)
        or intrinsics.dtype != torch.float32
        or channels != 3
        or rgb.dtype != torch.uint8
    ):
        raise ValueError("Expected full FP32 meshes, fx fy cx cy and RGB8 images")
    image = rgb.contiguous().clone()
    normals = torch.zeros_like(vertices, memory_format=torch.contiguous_format)
    depth = torch.full((frames, height, width), -1, dtype=torch.long, device=vertices.device)
    launch(
        "rasterize",
        "mesh_textured",
        frames,
        FULL_VERTICES,
        len(head.triangles),
        width,
        height,
        head.triangles,
        vertices.contiguous(),
        intrinsics.contiguous(),
        normals,
        depth,
        image,
        head.uv,
        head.colors,
        head.edgeflow,
    )
    return image
