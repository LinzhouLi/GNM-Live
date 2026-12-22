"""Monocular VFHQ input adapter and GPU worker. No reference fit is required."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from gnm_live.inference.preprocessing import camera_matrix
from gnm_live.monocular import MonocularFitter
from scripts.multiview.data import Camera, _near_black
from scripts.multiview.worker import Worker
from scripts.prepare_vfhq import INDEX


class Clip:
    def __init__(self, args, threads):
        folder = Path(args.root) / args.subject / args.sequence
        raw = (folder / INDEX).read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.index_sha256:
            raise ValueError(f"Frame index changed during scheduling for {folder}")
        meta = json.loads(raw)
        self.width, self.height = meta["width"], meta["height"]
        keys = meta["frames"]
        if meta["version"] != 1 or not keys or any(not k.isdigit() for k in keys):
            raise ValueError(f"Invalid frame index for {folder}")
        self.files = {int(k): folder / "images" / f"{k}.jpg" for k in keys}
        self.invalid = {int(k) for k, row in keys.items() if row is None}
        if len(self.files) != len(keys):
            raise ValueError(f"Ambiguous frame IDs for {folder}")
        self.ids = np.array(sorted(self.files), dtype=np.int64)
        self.threads = threads
        self.status = np.full((len(self.ids), 1), "missing", dtype="U16")
        k = camera_matrix(self.width, self.height, gmr=False)
        self.cameras = [Camera("mono", k, np.eye(3, 4, dtype=np.float32))]

    def read(self, frame_id):
        if frame_id in self.invalid:
            return None
        try:
            return cv2.imread(str(self.files[frame_id]), cv2.IMREAD_COLOR)
        except cv2.error:
            return None

    def images_for(self, j):
        # Limit outstanding full-resolution images even for very long videos.
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            window = 2 * self.threads
            for start in range(0, len(self.ids), window):
                rows = self.ids[start : start + window]
                for i, image in enumerate(pool.map(self.read, rows), start):
                    if self.ids[i] in self.invalid:
                        self.status[i, j] = "invalid_source"
                    elif image is None:
                        self.status[i, j] = "decode"
                    elif image.shape != (self.height, self.width, 3):
                        self.status[i, j] = "resolution"
                    elif _near_black(image):
                        self.status[i, j] = "black"
                    else:
                        self.status[i, j] = "ok"
                        yield i, image


class MonocularWorker(Worker):
    def load_data(self, args, threads):
        return Clip(args, threads)

    def solve(self, args, measurements):
        fitter = MonocularFitter(measurements, head=self.head, frame_step=args.frame_step)
        result = fitter.fit(args.keyframes)
        result["glr_weights"] = measurements.weights[result["frame_view_mask"]].astype(np.float16)
        cam = result["cameras"][0]
        result["K"] = np.array(
            [[cam[12], 0, cam[14]], [0, cam[13], cam[15]], [0, 0, 1]], dtype=np.float32
        )
        metadata = dict(
            initial_frame_id=int(result["initial_frame_id"]),
            initial_focal_px=result["initial_focal_px"],
            focal_px=result["focal_px"],
            calibration_status=result["calibration_status"],
            keyframe_ids=result["keyframe_ids"].tolist(),
            first_pass_reliable=int(result["first_pass_reliable"].sum()),
            tracking_passes=2,
        )
        return result, metadata
