"""Opt-in local debug sessions, indexed by processed input frame (not UI refresh)."""

import json
import threading
from datetime import datetime
from queue import Empty, Full, Queue
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from gnm_live.geometry.render import overlay
from gnm_live.layout import (
    DYNAMIC,
    FULL_VERTICES,
    HOME,
    IDENTITY,
    LANDMARKS,
    TRANSLATION,
)

ROOT = HOME / "recordings"
SAMPLE = np.dtype(
    [
        ("vertices", "<f4", (FULL_VERTICES, 3)),
        ("raw", "<f4", (LANDMARKS, 2)),
        ("weights", "<f4", (LANDMARKS,)),
        ("observed", "<f4", (LANDMARKS, 2)),
        ("projected", "<f4", (LANDMARKS, 2)),
        ("box", "<f4", (4,)),
        ("dynamic", "<f4", (DYNAMIC,)),
        ("identity", "<f4", (IDENTITY,)),
        ("center", "<f4", (IDENTITY,)),
        ("gmr", "<f4", (TRANSLATION.start,)),
    ]
)


def sample(pipe, result, flat, render_head):
    """Snapshot the same accepted state as the packet, including the unfiltered GLR."""
    fit, prediction = result.fit, result.prediction
    gmr = prediction.motion
    if prediction.registration is not None:
        gmr = prediction.registration[1][:, : TRANSLATION.start]
    if gmr is None:
        gmr = fit.dynamic.new_full((TRANSLATION.start,), float("nan"))
    fitted = torch.cat(
        [
            prediction.weights.flatten(),
            result.fitted_pixels.flatten(),
            fit.projected.flatten(),
            prediction.next_box.flatten(),
            fit.dynamic.flatten(),
            fit.canonical.identity.flatten(),
            pipe.solver.objective.center.flatten(),
            gmr.flatten(),
        ]
    )
    rendered = overlay(
        render_head,
        result.vertices[None],
        pipe.cameras[:, 12:16],
        pipe.frontend.input[None].flip(-1),
    )
    # Only the vertices and raw GLR are common to both packet layouts.
    raw = flat[: FULL_VERTICES * 3 + LANDMARKS * 2]
    data = np.concatenate((raw, fitted.cpu().numpy())).view(SAMPLE)
    return rendered[0].flip(-1).cpu().numpy(), data


class Recording:
    """Bound the write queue. Skip a *pair* on overload so all three streams stay aligned."""

    def __init__(self, root=ROOT):
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
        self.path = root / name
        self.queue = Queue(maxsize=12)
        self.done = threading.Event()
        self.count = self.dropped = 0
        self.error = ""
        self.thread = threading.Thread(target=self._write, name="record", daemon=True)
        self.thread.start()

    def submit(self, meta, bgr, rendered, state):
        if self.done.is_set():
            return
        try:
            self.queue.put_nowait((dict(meta), bgr, rendered, state))
        except Full:
            self.dropped += 1

    def info(self):
        return dict(
            path=str(self.path),
            frames=self.count,
            dropped=self.dropped,
            error=self.error,
        )

    def close(self):
        self.done.set()
        self.thread.join()
        return self.info()

    def _write(self):
        writers = []
        try:
            self.path.mkdir(parents=True, exist_ok=False)
            with (
                (self.path / "frames.jsonl").open("w", encoding="utf-8") as log,
                ZipFile(self.path / "samples.npz", "x", allowZip64=True) as arrays,
            ):
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        meta, bgr, rendered, state = self.queue.get(timeout=0.05)
                    except Empty:
                        continue
                    h, w = bgr.shape[:2]
                    if not writers:
                        size = (w, h)
                        # AVI uses a constant rate. Actual timing is in captureTime on every row.
                        fps = meta["captureFps"] if 1 <= meta["captureFps"] <= 120 else 30.0
                        for name in ("input", "result"):
                            writer = cv2.VideoWriter(
                                str(self.path / (name + ".avi")),
                                cv2.VideoWriter_fourcc(*"MJPG"),
                                fps,
                                ((w + 1) & ~1, (h + 1) & ~1),
                            )
                            if not writer.isOpened():
                                raise OSError("MJPG unavailable")
                            writers.append(writer)
                    if (w, h) != size:
                        self.error = "Recording stopped because the input resolution changed."
                        break
                    key = f"{self.count:06d}" if state is not None else None
                    meta.update(
                        index=self.count,
                        sample=key,
                        videoFps=fps,
                        recordDrops=self.dropped,
                    )
                    if state is not None:
                        with arrays.open(key + ".npy", "w") as dest:
                            np.lib.format.write_array(dest, state, allow_pickle=False)
                    for writer, frame in zip(writers, (bgr, rendered), strict=True):
                        if w % 2 or h % 2:
                            frame = cv2.copyMakeBorder(
                                frame, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE
                            )
                        writer.write(frame)
                    log.write(json.dumps(meta, allow_nan=False, separators=(",", ":")) + "\n")
                    self.count += 1
        except Exception:
            self.error = "Recording failed. Check permissions and free space."
        finally:
            self.done.set()
            for writer in writers:
                writer.release()
