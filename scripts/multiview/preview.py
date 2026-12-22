"""Render only sampled meshes. No full-resolution vertex tracks are retained."""

import cv2
import numpy as np
import torch

from gnm_live.geometry.render import overlay

from .acquire import read_one, sample_rows

MESH_OPACITY = 0.8


@torch.no_grad()
def previews(folder, renderer, data, result, photos, count):
    valid = np.flatnonzero(result["frame_reliable"])
    shape = renderer.canonical(torch.as_tensor(result["identity"], device="cuda"), full=True)
    centers = np.array([c.center for c in data.cameras])
    for i in sample_rows(valid, count):
        action = torch.as_tensor(result["dynamic"][i : i + 1], device="cuda")
        world = renderer.forward(shape, action).vertices
        candidates = np.flatnonzero(result["frame_view_mask"][i])
        scores = result["confidence"][i, candidates]
        distance = np.full(len(candidates), np.inf)
        panels = []
        for _ in range(min(3, len(candidates))):
            j = candidates[scores.argmax()]
            distance = np.minimum(
                distance, np.linalg.norm(centers[candidates] - centers[j], axis=1)
            )
            scores = distance
            bgr = photos.get((i, j))
            if bgr is None:
                bgr = read_one(data, i, j)
            rgb = torch.as_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), device="cuda")
            cam = torch.as_tensor(result["cameras"][j], device="cuda")
            local = world @ cam[:9].view(3, 3).T + cam[9:12]
            rendered = overlay(renderer, local, cam[None, 12:], rgb[None])[0]
            mesh = cv2.cvtColor(rendered.cpu().numpy(), cv2.COLOR_RGB2BGR)
            # The renderer already preserves the input outside the mesh.
            blended = cv2.addWeighted(bgr, 1.0 - MESH_OPACITY, mesh, MESH_OPACITY, 0.0)
            tile = np.hstack((bgr, blended)) if len(candidates) == 1 else np.vstack((bgr, blended))
            label = f"{data.cameras[j].name}   {result['error_px'][i, j]:.2f} px"
            for color, thickness in [((15, 15, 15), 5), ((255, 255, 255), 2)]:
                cv2.putText(
                    tile,
                    label,
                    (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    thickness,
                    cv2.LINE_AA,
                )
            panels.append(tile)
        sheet = np.hstack(panels)
        scale = 1080 / sheet.shape[1]
        image = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        path = folder / f"preview_{data.ids[i]:06}.jpg"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError(f"Cannot save {path}")
