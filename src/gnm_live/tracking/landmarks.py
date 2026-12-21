"""Anatomical masks in GLR-Large output order, shared by cropping and filtering."""

import json
from functools import cache

import numpy as np

from gnm_live.layout import GLR_METADATA, GNM_HEAD, LANDMARKS, MODEL


@cache
def neck_and_back_masks():
    mapping = json.loads((MODEL / GLR_METADATA).read_bytes())
    ids = mapping["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"]
    with np.load(MODEL / GNM_HEAD) as model:
        neck = model["skinning_weights"][0, ids]
        depth = model["template_vertex_positions"][ids, 2]
    if neck.shape != (LANDMARKS,):
        raise ValueError("Expected the full GLR-Large landmark mapping")
    return neck > 0.5, depth < -0.025
