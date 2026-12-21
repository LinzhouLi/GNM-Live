"""One immutable topology and explicitly owned, replaceable identity snapshots."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gnm_live.cuda.bindings import launch
from gnm_live.layout import (
    DYNAMIC,
    EXPRESSIONS,
    FIT_CONSTRAINTS,
    FIT_WEIGHTS,
    FITTING_VERTICES,
    FULL_VERTICES,
    GLR_METADATA,
    GNM_HEAD,
    IDENTITY,
    JOINTS,
    LANDMARKS,
    MODEL,
)


@dataclass(frozen=True)
class Topology:
    base: Tensor
    identity_basis: Tensor
    expression_basis: Tensor
    bones: Tensor
    weights: Tensor


@dataclass(frozen=True)
class Canonical:
    identity: Tensor
    neutral: Tensor
    joints: Tensor


@dataclass(frozen=True)
class Geometry:
    vertices: Tensor
    rotations: Tensor
    axes: Tensor | None
    jacobian: Tensor | None


def load_topology(arrays, indices):
    def basis(name):
        return arrays[name][:, indices].permute(1, 2, 0).contiguous()

    weights, bones = arrays["skinning_weights"][:, indices].T.topk(2)
    return Topology(
        arrays["template_vertex_positions"][indices].contiguous(),
        basis("vertex_identity_basis"),
        basis("expression_basis"),
        bones.int().contiguous(),
        weights.contiguous(),
    )


class Head:
    """Full and compact meshes share joint data and a single GLR index map."""

    def __init__(self, reference: Path = MODEL, metadata: Path | None = None):
        # The official head also contains strings, UVs and group masks. Only
        # geometry and the derived fitting constraints belong on the GPU.
        fields = (
            "template_vertex_positions",
            "template_joint_positions",
            "vertex_identity_basis",
            "joint_identity_basis",
            "expression_basis",
            "joint_parent_indices",
            "triangles",
            "skinning_weights",
            "pose_correctives_regressor",
        )
        with np.load(reference / GNM_HEAD) as head:
            arrays = {name: torch.as_tensor(head[name], device="cuda") for name in fields}
        with np.load(reference / FIT_CONSTRAINTS) as constraints:
            for name in constraints.files:
                if name in arrays:
                    raise ValueError(f"Unexpected geometry in {FIT_CONSTRAINTS}: {name}")
                arrays[name] = torch.as_tensor(constraints[name], device="cuda")
        metadata = metadata if metadata is not None else reference / GLR_METADATA
        self.loss_weights = json.loads((reference / FIT_WEIGHTS).read_bytes())["weights"]
        self.hulls = tuple(
            name
            for name in self.loss_weights
            if name.startswith(("lower_teeth", "upper_teeth", "tongue_"))
        )
        if (
            arrays["joint_parent_indices"].tolist() != [-1, 0, 1, 1]
            or arrays["pose_correctives_regressor"].any()
            or ((arrays["skinning_weights"] != 0).sum(0) > 2).any()
            or arrays["expression_basis"].shape != (EXPRESSIONS, FULL_VERTICES, 3)
            or arrays["vertex_identity_basis"].shape != (IDENTITY, FULL_VERTICES, 3)
            or arrays["joint_identity_basis"].shape != (IDENTITY, JOINTS, 3)
        ):
            raise ValueError(
                "Expected standard v4 head, two influences at most and zero pose correctives"
            )
        for key in (
            "template_vertex_positions",
            "template_joint_positions",
            "expression_basis",
            "vertex_identity_basis",
            "joint_identity_basis",
            "skinning_weights",
        ):
            if arrays[key].dtype != torch.float32 or not arrays[key].isfinite().all():
                raise ValueError(f"Invalid GNM data in {key}")
        mapping = json.loads(metadata.read_bytes())["signatures"][0]["tasks"][0]["landmarks"]
        self.original = torch.tensor(mapping["landmark_indices"], device="cuda", dtype=torch.long)
        if self.original.shape != (LANDMARKS,):
            raise ValueError("Expected 729 single-vertex observations")
        keys = ["lip_faces", "upper", "lower"] + [
            key
            for key in arrays
            if key.startswith(("eyeball_", *self.hulls)) and not key.endswith(("pad", "offset"))
        ]
        self.indices = torch.cat(
            [self.original] + [arrays[key].flatten().long() for key in keys]
        ).unique()
        if (
            len(self.indices) != FITTING_VERTICES
            or self.indices.min() < 0
            or self.indices.max() >= FULL_VERTICES
        ):
            raise ValueError("Unexpected landmark/contact topology")
        remap = torch.full((FULL_VERTICES,), -1, device="cuda", dtype=torch.long)
        remap[self.indices] = torch.arange(len(self.indices), device="cuda")
        self.landmarks = remap[self.original]
        self.contact_indices = {key: remap[arrays[key].long()] for key in keys}
        self.offsets = {
            key: float(value) for key, value in arrays.items() if key.endswith(("pad", "offset"))
        }
        self.template_joints = arrays["template_joint_positions"]
        self.joint_basis = arrays["joint_identity_basis"].permute(1, 2, 0).contiguous()
        self.triangles = arrays["triangles"].int().contiguous()
        self.identity_prior = arrays["id_prior"]
        self.full = load_topology(arrays, slice(None))
        self.compact = load_topology(arrays, self.indices)
        # Full-face pre-skinning differences cancel the shared neutral shape.
        basis = arrays["expression_basis"].flatten(1).double()
        self.gram = ((basis @ basis.T) / basis.shape[1]).float()
        self.rotation_weights = basis.new_empty(4, dtype=torch.float32)  # Filled by Tuning
        # FK inheritance: neck -> head -> {left eye, right eye}.
        self.ancestors = torch.tensor(
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]],
            device="cuda",
            dtype=torch.float32,
        ).repeat_interleave(3, dim=1)
        self.identity_matrix = torch.eye(3, device="cuda")

    def canonical(self, identity: Tensor, *, full=False) -> Canonical:
        topology = self.full if full else self.compact
        if identity.numel() != IDENTITY or identity.dtype != torch.float32:
            raise ValueError("One FP32 identity is shared by all frames")
        coefficients = identity.reshape(IDENTITY).contiguous()
        neutral = torch.empty_like(topology.base)
        joints = torch.empty_like(self.template_joints)
        launch(
            "geometry",
            "canonical",
            len(neutral),
            topology.base,
            topology.identity_basis,
            self.template_joints,
            self.joint_basis,
            coefficients,
            neutral,
            joints,
        )
        return Canonical(coefficients, neutral, joints)

    def forward(
        self, canonical: Canonical, dynamic: Tensor, *, linearize=False, joint=False
    ) -> Geometry:
        if dynamic.ndim != 2 or dynamic.shape[1] != DYNAMIC or dynamic.dtype != torch.float32:
            raise ValueError("Expected [frames,398] FP32 actions")
        frames = len(dynamic)
        points = len(canonical.neutral)
        topology = self.full if points == FULL_VERTICES else self.compact
        if frames < 1 or points != len(topology.base) or (linearize and topology is self.full):
            raise ValueError("Only the fitting mesh supports derivatives")
        state = dynamic.contiguous()
        transforms = state.new_empty(frames, JOINTS, 4, 3)
        axes = state.new_empty(frames, JOINTS, 3, 3) if linearize else None
        offsets = state.new_empty(frames, JOINTS, IDENTITY, 3) if joint and linearize else None
        launch(
            "geometry",
            "skeleton",
            frames,
            state,
            canonical.joints,
            self.joint_basis,
            transforms,
            axes,
            offsets,
        )
        columns = (DYNAMIC + IDENTITY if joint else DYNAMIC) if linearize else 0
        posed = state.new_empty(frames, points, 3)
        jacobian = state.new_empty(frames, points, 3, columns) if linearize else None
        launch(
            "geometry",
            "skin",
            frames,
            points,
            columns,
            canonical.neutral,
            canonical.joints,
            topology.expression_basis,
            topology.identity_basis,
            state,
            topology.bones,
            topology.weights,
            transforms,
            axes,
            offsets,
            posed,
            jacobian,
        )
        return Geometry(posed, transforms[:, :, :3], axes, jacobian)
