"""Contact residuals and analytic derivatives for the compact mesh.

The first pass freezes discrete correspondences for one linearization.
A trial always runs the search again, without requesting derivatives.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from gnm_live.cuda.bindings import launch

EYE_TERMS = ("eyeball_contact", "eyeball_intersection")
LIP_COLUMNS = 19
CONTACT_PAIRS = 2 * LIP_COLUMNS


@dataclass(frozen=True)
class ContactRows:
    name: str
    residual: Tensor
    jacobian: Tensor | None


def sparse_derivative(vertex_rows, indices, local_gradients):
    frames, vertices, _, columns = vertex_rows.shape
    count, neighbors = indices.shape[-2:]
    result = vertex_rows.new_empty(frames, count, columns)
    launch(
        "contact_jacobian",
        "sparse_j",
        frames,
        vertices,
        columns,
        count,
        neighbors,
        vertex_rows,
        indices.expand(frames, -1, -1).contiguous(),
        local_gradients,
        result,
    )
    return result


class Anatomy:
    def __init__(self, head):
        self.head = head
        indices = head.contact_indices
        self.lips = torch.stack([indices["upper"], indices["lower"]])
        if self.lips.shape != (2, 5, LIP_COLUMNS):
            raise ValueError("Unexpected lip topology")
        self.triangles = indices["lip_faces"].contiguous()
        # Each ring slot stores a triangle corner index, including its orientation.
        corners = self.triangles.flatten()
        degree = torch.bincount(corners, minlength=len(head.indices))
        self.ring = corners.new_full((len(degree), int(degree.max())), -1)
        order = corners.argsort(stable=True)
        offsets = degree.cumsum(0) - degree
        slots = torch.arange(len(order), device=order.device) - offsets[corners[order]]
        self.ring[corners[order], slots] = order
        self.eye_groups = {}
        for name in EYE_TERMS:
            groups = []
            for side in range(2):
                prefix = f"{name}_{side}_"
                anchors = torch.cat(
                    [
                        indices[prefix + key].reshape(-1)
                        for key in (
                            "sclera_side_indices",
                            "limbus_point_index",
                            "corneal_apex_index",
                        )
                    ]
                )
                checks = indices[prefix + "check_indices"]
                groups.append(torch.cat([anchors.expand(len(checks), 4), checks[:, None]], 1))
            self.eye_groups[name] = torch.cat(groups)
            if head.offsets[name + "_0_offset"] != head.offsets[name + "_1_offset"]:
                raise ValueError("The two eyes need identical contact margins")

    def evaluate(self, geometry):
        yield from self.surface_contacts(geometry)
        for name in self.head.hulls:
            yield self._hull(name, geometry)

    def surface_contacts(self, geometry):
        """The lip and eye terms that use local contact stencils."""
        vertices = geometry.vertices
        jacobian = geometry.jacobian
        frames, count = vertices.shape[:2]
        degree = self.ring.shape[1]
        lip_gaps = vertices.new_empty(frames, CONTACT_PAIRS)
        lip_indices = lip_gradients = None
        if jacobian is not None:
            lip_indices = self.ring.new_empty(frames, CONTACT_PAIRS, 2 + 3 * degree)
            lip_gradients = vertices.new_empty(*lip_indices.shape, 3)
        launch(
            "contacts",
            "lip_contact",
            frames,
            count,
            degree,
            vertices,
            self.lips,
            self.triangles,
            self.ring,
            lip_gaps,
            lip_indices,
            lip_gradients,
        )
        yield ContactRows(
            "sticky_lips",
            lip_gaps,
            sparse_derivative(jacobian, lip_indices, lip_gradients)
            if jacobian is not None
            else None,
        )

        for name, indices in self.eye_groups.items():
            gaps = vertices.new_empty(frames, len(indices))
            gradients = (
                vertices.new_empty(frames, len(indices), 5, 3) if jacobian is not None else None
            )
            launch(
                "contacts",
                "eye_contact",
                frames,
                count,
                len(indices),
                vertices,
                indices,
                self.head.offsets[name + "_0_offset"],
                name == "eyeball_intersection",
                gaps,
                gradients,
            )
            yield ContactRows(
                name,
                gaps,
                sparse_derivative(jacobian, indices, gradients) if jacobian is not None else None,
            )

    def _hull(self, name, geometry):
        vertices = geometry.vertices
        frames, count = vertices.shape[:2]
        triangles, supports, queries = [
            self.head.contact_indices[name + suffix].contiguous() for suffix in ("_tri", "_v", "_q")
        ]
        planes = len(triangles)
        samples = len(queries)
        normals, signs, projections, offsets, distances, maximum, gaps = [
            vertices.new_empty(frames, *shape)
            for shape in (
                (planes, 3),
                (planes,),
                (planes, len(supports)),
                (planes,),
                (samples, planes),
                (samples,),
                (samples,),
            )
        ]
        buffers = (normals, signs, projections, offsets, distances, maximum, gaps)
        launch(
            "contacts",
            "hull_contact",
            frames,
            count,
            planes,
            len(supports),
            samples,
            self.head.offsets[name + "_pad"],
            vertices,
            triangles,
            supports,
            queries,
            *buffers,
        )
        rows = None
        if geometry.jacobian is not None:
            columns = geometry.jacobian.shape[-1]
            rows = vertices.new_zeros(frames, samples, columns)
            launch(
                "contact_jacobian",
                "hull_j",
                frames,
                count,
                columns,
                samples,
                planes,
                len(supports),
                geometry.jacobian,
                vertices,
                triangles,
                supports,
                queries,
                *buffers,
                rows,
            )
        return ContactRows(name, gaps, rows)
