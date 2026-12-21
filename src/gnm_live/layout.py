"""Shared GNM v4 layout. Distances are in metres and rotations in radians."""

import os
from pathlib import Path

# Resolve paths once per process, independent of the installed package.
HOME = Path(os.environ.get("GNM_LIVE_HOME", Path.cwd())).expanduser().resolve()
MODEL = HOME / "models"
LIB = HOME / "build" / "native"
# Names relative to the runtime model directory. Keep upstream files intact.
GNM_HEAD = "gnm_head.npz"
GNM_TEXTURE = "edgeflow_bw_4k.png"
FIT_CONSTRAINTS = "gnm_fit_constraints.npz"
FIT_WEIGHTS = "gnm_fit_weights.json"
GLR_METADATA = "glr_head_large/metadata.json"
NETWORK_WEIGHTS = {"glr_large": "glr_head_large/model.npz", "gmr": "gmr_head/model.npz"}
FACEBOXES_PATH = MODEL / "faceboxesv2.pth"
ASSETS = (
    GNM_HEAD,
    GNM_TEXTURE,
    FIT_CONSTRAINTS,
    FIT_WEIGHTS,
    GLR_METADATA,
    *NETWORK_WEIGHTS.values(),
    FACEBOXES_PATH.name,
)
MODEL_DOWNLOAD = f'hf download LinzhouLi/GNM-Live --local-dir "{MODEL}"'

EXPRESSIONS = 383
JOINTS = 4
IDENTITY = 253
ANGLES = 3 * JOINTS
DYNAMIC = EXPRESSIONS + ANGLES + 3
EXPRESSION = slice(0, EXPRESSIONS)
ROTATION = slice(EXPRESSIONS, EXPRESSIONS + ANGLES)
HEAD_ROTATION = slice(EXPRESSIONS + 3, EXPRESSIONS + 6)
TRANSLATION = slice(DYNAMIC - 3, DYNAMIC)
LANDMARKS = 729
FITTING_VERTICES = 2466
FULL_VERTICES = 17821
FOCAL = slice(12, 14)  # in packed camera, after the 3x3 rotation and translation
MAX_GEOMETRY_BATCH = 12
