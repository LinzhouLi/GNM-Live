"""Length-prefixed preview packets with aligned GPU geometry and JPEG data."""

import json
import struct

import cv2

from gnm_live.io.sources import SourceError

PREVIEW_QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 89]


def packet(meta, geometry=b"", jpeg=b""):
    """Little endian lengths, padded JSON, FP32 XYZ + raw XY [+ filtered XY], then JPEG."""
    data = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    return b"".join(
        (struct.pack("<III", len(data), len(geometry), len(jpeg)), data, geometry, jpeg)
    )


def compress(bgr):
    ok, data = cv2.imencode(".jpg", bgr, PREVIEW_QUALITY)
    if not ok:
        raise SourceError("Could not encode preview")
    return data.tobytes()
