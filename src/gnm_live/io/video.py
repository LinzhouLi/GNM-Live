"""Deterministic, ordered video replay. Export and benchmark use the same public API."""

import json
import math
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from gnm_live.api import HeadTracker, TrackerConfig, TrackingResult


def write_fit(archive: ZipFile, log, index: int, stamp: float, result: TrackingResult | None):
    """Keep the source index even if no face was found. Never pickle user data."""
    meta = {"frame": index, "seconds": stamp, "tracked": result is not None}
    if result is not None:
        r = result
        meta.update(
            fit_index=r.index,
            version=r.identity_version,
            error_px=r.error_px,
            keyframes=r.keyframes,
            keyframe=r.is_keyframe,
            identity_updated=r.identity_updated,
            width=r.camera.width,
            height=r.camera.height,
        )
        fields = dict(
            vertices=r.vertices,
            identity=r.identity,
            expression=r.expression,
            joint_rotvecs=r.pose.joint_rotvecs,
            root_translation_m=r.pose.root_translation_m,
            root_rotation=r.pose.root_rotation,
            head_position_m=r.pose.position_m,
            intrinsics=r.camera.values,
            landmarks=r.landmarks,
            observations=r.observations,
            projected=r.projected,
            weights=r.weights,
            tracking_box=r.tracking_box,
            glr_crop=r.glr_crop,
        )
        for name, tensor in fields.items():
            with archive.open(f"{index:06d}/{name}.npy", "w") as dst:
                np.lib.format.write_array(dst, tensor.cpu().numpy(), allow_pickle=False)
    log.write(json.dumps(meta, allow_nan=False) + "\n")


def process_video(source: Path, mode: str, limit: int | None, output: Path | None) -> None:
    """Process all frames, keeping decode, export and warm-up out of GPU timing."""
    if not source.is_file() or (limit is not None and limit < 1):
        raise ValueError("Supply a video file and a positive frame limit")
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(source))
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot open video or read its frame rate")
        if output:
            output.mkdir(parents=True, exist_ok=False)
            log = stack.enter_context((output / "frames.jsonl").open("x", encoding="utf8"))
            archive = stack.enter_context(ZipFile(output / "tracking.npz", "x", allowZip64=True))
        tracker = stack.enter_context(HeadTracker(TrackerConfig(gmr_mode=mode)))
        count = tracked = 0
        errors, times = [], []
        while limit is None or count < limit:
            ok, bgr = cap.read()
            if not ok:
                break
            if count == 0:
                tracker.prepare(bgr.shape[1], bgr.shape[0])
                if output:
                    np.save(output / "triangles.npy", tracker.triangles.cpu().numpy())
                torch.cuda.synchronize()
            stamp = count / fps
            start = time.perf_counter()
            result = tracker.track(bgr, stamp)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if result is not None:
                tracked += 1
                errors.append(result.error_px)
                if result.index > 10:
                    times.append(elapsed)
            if output:
                write_fit(archive, log, count, stamp, result)
            count += 1
        if not count:
            raise ValueError("No readable video frames")
        summary = dict(
            gmr=mode,
            frames=count,
            tracked=tracked,
            steady_frames=len(times),
            median_error_px=float(np.median(errors)) if errors else None,
            p50_ms=float(np.median(times)) if times else None,
            p95_ms=float(np.percentile(times, 95)) if times else None,
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
        if not tracked:
            raise RuntimeError("No face could be tracked in this video")
