"""Convert user-provided GNM v4.0 checkpoints. This module runs without PyTorch."""

import json
import shutil
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from gnm_live.layout import (
    FIT_CONSTRAINTS,
    FIT_WEIGHTS,
    GLR_METADATA,
    GNM_HEAD,
    GNM_TEXTURE,
    NETWORK_WEIGHTS,
)


def mark_conversion(path: Path, change: str) -> None:
    with ZipFile(path, "a") as archive:
        archive.comment = (
            f"Modified by the GNM Live project. {change} See LICENSE and NOTICE for attribution."
        ).encode("utf-8")


def export_fitting(source: Path, output: Path) -> None:
    """Export the prior and contact constraints computed by the official fitter."""
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter.losses import face_losses
    from gnm.shape import gnm_numpy

    head = gnm_numpy.GNM.from_custom_file(str(source))
    gnm_loader.register_fitter_vertex_groups(head)
    terms = face_losses.build_face_loss(gnm_np=head)
    if len(terms) < 13 or terms[9].name != "sticky_lips":
        raise ValueError("Unsupported GNM loss layout. Check the google-gnm version")
    m = {"id_prior": np.asarray(terms[1].component_weights)}
    m["lip_faces"] = terms[9].triangles
    m["upper"] = terms[9].upper_lip_indices
    m["lower"] = terms[9].lower_lip_indices
    for term in terms[10:12]:
        for side, data in enumerate(term.eyeball_surface_data):
            for k in [
                "check_indices",
                "sclera_side_indices",
                "limbus_point_index",
                "corneal_apex_index",
                "offset",
            ]:
                m[f"{term.name}_{side}_{k}"] = np.asarray(getattr(data, k))
    for term in terms[12:]:
        (h,) = term.intersection_tests
        if not np.all(np.asarray(h.correspondences.weights) == 1):
            raise ValueError("Unexpected contact interpolation weights")
        m[term.name + "_tri"] = h.hull_triangles
        m[term.name + "_v"] = h.hull_vertex_indices
        m[term.name + "_q"] = h.correspondences.indices[:, 0]
        m[term.name + "_pad"] = h.padding
    np.savez(output / FIT_CONSTRAINTS, **m)
    mark_conversion(
        output / FIT_CONSTRAINTS, "Extracted the identity prior and contact constraints from GNM."
    )
    spec = {
        "notice": "GNM Live extracted these fitting weights from Google GNM v4.0.",
        "weights": {t.name: float(t.weight) for t in terms},
    }
    (output / FIT_WEIGHTS).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8", newline="\n")


def prepare_models(checkpoints: Path, output: Path) -> None:
    """Keep the upstream geometry, texture and landmark metadata byte-for-byte."""
    from .litert import MODELS, extract

    head = checkpoints / "gnm-v4/v4_0" / GNM_HEAD
    metadata = checkpoints / MODELS["glr_large"][0] / "metadata.json"
    texture = files("gnm.shape").joinpath("data", "textures", GNM_TEXTURE)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        shutil.copyfile(head, stage / GNM_HEAD)
        (stage / GNM_TEXTURE).write_bytes(texture.read_bytes())
        export_fitting(stage / GNM_HEAD, stage)
        for name, relative in NETWORK_WEIGHTS.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            extract(name, checkpoints, target)
            label = "GLR Large" if name == "glr_large" else "GMR"
            mark_conversion(
                target,
                f"Converted the Google {label} v4.0 LiteRT graph to named weight arrays for GNM Live.",
            )
        shutil.copyfile(metadata, stage / GLR_METADATA)
        for path in stage.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
    print(f"Prepared GNM, GLR-Large and GMR under {output.resolve()}")
