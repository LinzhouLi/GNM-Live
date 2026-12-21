"""Bundle the seven independent contact searches of a dynamic frame.

The per-contact reference implementation is still used for multi-frame and
joint solves. These descriptors are built only while capturing the graphs.
"""

import ctypes as ct

import torch

from gnm_live.cuda.bindings import library
from gnm_live.fitting.device_loop import check, stream
from gnm_live.fitting.oral_contacts import FRONT, TONGUE
from gnm_live.geometry.contacts import ContactRows
from gnm_live.layout import DYNAMIC


class _Hull(ct.Structure):
    """Matching native/hull_batch.cuh. CUDA takes a snapshot at launch."""

    _fields_ = (
        [(key, ct.c_int) for key in ("vertices", "columns", "planes", "support", "queries")]
        + [("pad", ct.c_float)]
        + [
            (key, ct.c_void_p)
            for key in (
                "positions",
                "vertex_jacobian",
                "triangles",
                "indices",
                "checks",
                "normals",
                "signs",
                "projections",
                "offsets",
                "distances",
                "maximum",
                "residual",
                "jacobian",
            )
        ]
    )


def grouped_hulls(objective, skin, wall):
    """Evaluate five external and two inner terms, in loss accumulation order."""
    outer = objective.head.hulls
    if len(outer) != 5 or len(FRONT) != 2 or ct.sizeof(_Hull) != 128:
        raise ValueError("Unsupported contact layout")
    if (skin.jacobian is None) != (wall.jacobian is None):
        raise ValueError("Skin and wall must linearize together")
    linearize = skin.jacobian is not None
    batch = (_Hull * 7)()
    terms = []
    # Keep every intermediate alive until both consumers have been enqueued.
    storage = []
    for head, geometry, names, columns in (
        (objective.head, skin, outer, DYNAMIC),
        (objective.wall.head, wall, FRONT, TONGUE.stop - TONGUE.start),
    ):
        vertices = geometry.vertices
        jacobian = geometry.jacobian
        if vertices.shape != (1, len(head.indices), 3) or vertices.dtype != torch.float32:
            raise ValueError("Batched hulls need a single FP32 frame")
        if linearize and (
            jacobian.shape != (*vertices.shape, columns) or jacobian.dtype != torch.float32
        ):
            raise ValueError("Unexpected contact derivative width")
        for name in names:
            triangles, indices, checks = [
                head.contact_indices[name + suffix].contiguous() for suffix in ("_tri", "_v", "_q")
            ]
            planes, support, samples = len(triangles), len(indices), len(checks)
            if not all(a.dtype == torch.long for a in (triangles, indices, checks)):
                raise TypeError("Contact indices require int64 storage")
            if (
                triangles.numel() != 3 * planes
                or support != indices.numel()
                or samples != checks.numel()
            ):
                raise ValueError("Invalid contact indices")
            temp = [
                vertices.new_empty((1, *shape))
                for shape in (
                    (planes, 3),
                    (planes,),
                    (planes, support),
                    (planes,),
                    (samples, planes),
                    (samples,),
                    (samples,),
                )
            ]
            rows = vertices.new_empty(1, samples, columns) if linearize else None
            inputs = (vertices, jacobian, triangles, indices, checks, *temp, rows)
            if not all(
                a.is_contiguous() and a.device == skin.vertices.device and a.is_cuda
                for a in inputs
                if a is not None
            ):
                raise ValueError("Grouped contacts need contiguous data on a single GPU")
            storage.append(inputs)
            batch[len(terms)] = _Hull(
                len(head.indices),
                columns,
                planes,
                support,
                samples,
                head.offsets[name + "_pad"],
                *(a.data_ptr() if a is not None else 0 for a in inputs),
            )
            terms.append(ContactRows(name, temp[-1], rows))
    planes = max(h.planes for h in batch)
    queries = max(h.queries for h in batch)
    check(
        library("contacts").grouped_contacts(stream(), ct.byref(batch), planes, queries),
        "grouped hull search",
    )
    if linearize:
        check(
            library("contact_jacobian").grouped_hull_j(stream(), ct.byref(batch), queries),
            "grouped hull derivatives",
        )
    return terms[: len(outer)], terms[len(outer) :]
