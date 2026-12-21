"""Viewer buffers using GLR-Large connectivity and GNM v4 vertex groups."""

import json
import struct
from copy import copy

import cv2
import numpy as np
import torch

from gnm_live.layout import (
    FULL_VERTICES,
    GLR_METADATA,
    GNM_HEAD,
    GNM_TEXTURE,
    LANDMARKS,
    MODEL,
    MODEL_DOWNLOAD,
)


def viewer_head(head):
    """Build WebGL and recording data once, without changing the fit topology."""
    view = copy(head)
    device = head.triangles.device
    triangles = head.triangles.cpu().numpy()
    with np.load(MODEL / GNM_HEAD) as model:
        if not np.array_equal(triangles, model["triangles"]):
            raise ValueError(f"GNM texture topology mismatch. Run {MODEL_DOWNLOAD}")
        groups = dict(zip(model["vertex_group_names"], model["vertex_groups"], strict=True))
        exterior = groups["eye_exteriors"] > 1e-4
        keep = ~exterior[triangles].any(axis=1)
        faces = triangles[keep]
        uv = model["triangle_uvs"][keep]
    # Only skin uses the edge-flow texture. Retain per-corner UVs at seams.
    skin = groups["skin"] > 1e-4
    uv[~skin[faces].all(axis=1)] = -1
    png = np.frombuffer((MODEL / GNM_TEXTURE).read_bytes(), dtype=np.uint8)
    if uv.shape != (*faces.shape, 2) or not np.isfinite(uv).all():
        raise ValueError("Invalid GNM texture coordinates")
    image = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (4096, 4096):
        raise ValueError("Expected GNM's 4K edge-flow texture")
    colors = vertex_colors(groups)
    view.triangles = torch.as_tensor(faces, device=device)
    view.uv = torch.as_tensor(uv, device=device)
    view.colors = torch.as_tensor(colors, device=device)
    # Contiguous grayscale mip levels for antialiased CUDA recording.
    levels = [image.ravel()]
    while image.shape[0] > 1:
        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        levels.append(image.ravel())
    view.edgeflow = torch.as_tensor(np.concatenate(levels), device=device)
    view.appearance = appearance(faces, uv, colors, png)
    return view


def vertex_colors(groups):
    # Same component color rules and group threshold as gnm.shape.visualization.vertex_colors.
    base = np.array([50, 156, 237], dtype=float)
    colors = np.tile(base, (FULL_VERTICES, 1))
    for name, scale, offset in (
        ("scleras", 0.6, 0.4),
        ("irises", 0.6, 0),
        ("gums", 0.7, 0),
        ("teeth", 0.6, 0.4),
        ("tongue", 0.7, 0),
        ("mouth_sock", 0.7, 0),
    ):
        colors[groups[name] > 1e-4] = base * scale + offset * 255
    return colors.round().astype(np.uint8)


def appearance(faces, uv, colors, png):
    """Static WebGL attributes. Split only vertices with multiple UVs at seams."""
    info = json.loads((MODEL / GLR_METADATA).read_bytes())
    mapping = info["signatures"][0]["tasks"][0]["landmarks"]
    pairs = np.array([(p["first"], p["second"]) for p in mapping["connectivity"]])
    if pairs.min() < 0 or pairs.max() >= LANDMARKS:
        raise ValueError("Invalid GLR landmark connectivity")
    corners = np.column_stack((faces.ravel(), uv.reshape(-1, 2)))
    vertices, indices = np.unique(corners, axis=0, return_inverse=True)
    if len(vertices) > 65535:
        raise ValueError("Too many texture vertices")
    source = vertices[:, 0].astype("<u2")
    return b"".join(
        (
            struct.pack("<II", len(pairs), len(source)),
            pairs.astype("<u2").tobytes(),
            vertices[:, 1:].astype("<f4").tobytes(),
            indices.astype("<u2").tobytes(),
            source.tobytes(),
            colors[source].tobytes(),
            png.tobytes(),
        )
    )
