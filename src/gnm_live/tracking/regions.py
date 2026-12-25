"""The two live smoothing masks in GLR-Large observation order."""

from functools import cache

import numpy as np

from gnm_live.geometry.landmarks import neck_and_back_masks

REGIONS = {
    "smoothing": "Shoulders, neck & back of head",
    "smooth_other": "All other landmarks",
}


@cache
def region_masks():
    neck, back = neck_and_back_masks()
    smooth = neck | back
    return {"smoothing": smooth, "smooth_other": ~smooth}


def region_descriptions():
    return [
        dict(key=key, label=REGIONS[key], indices=np.flatnonzero(mask).tolist())
        for key, mask in region_masks().items()
    ]
