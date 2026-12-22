"""Bounded CPU decode producers and one GPU consumer per worker."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
from queue import Empty, Full, Queue
from threading import Event
from time import perf_counter

import numpy as np
import torch

from gnm_live.inference.faceboxes import FaceNotFound
from gnm_live.layout import DYNAMIC, IDENTITY, LANDMARKS
from gnm_live.multiview.observations import Measurements, epipolar_inliers, visible_box


def read_one(data, i, j):
    """Re-read a selected view without mutating the acquisition audit trail."""
    one = copy(data)
    one.ids = data.ids[i : i + 1]
    one.status = data.status[i : i + 1].copy()
    if hasattr(data, "selected"):
        one.selected = data.selected[i : i + 1]
    with closing(one.images_for(j)) as frames:
        item = next(frames, None)
    if item is None:
        raise OSError(f"Cannot reread camera {data.cameras[j].name}, frame {data.ids[i]}")
    return item[1]


def decoded(data, threads):
    """Each thread owns its capture/zip. Never accumulate an entire video."""
    ready = Queue(maxsize=threads * 4)
    cancelled = Event()

    def produce(j):
        for i, image in data.images_for(j):
            while not cancelled.is_set():
                try:
                    ready.put((i, j, image), timeout=0.1)
                    break
                except Full:
                    continue
            if cancelled.is_set():
                return

    with ThreadPoolExecutor(max_workers=threads) as pool:
        pending = [pool.submit(produce, j) for j in range(len(data.cameras))]
        try:
            while pending or not ready.empty():
                for task in pending.copy():
                    if task.done():
                        task.result()
                        pending.remove(task)
                if not pending and ready.empty():
                    break
                try:
                    yield ready.get(timeout=0.05)
                except Empty:
                    continue
        finally:
            cancelled.set()
            for task in pending:
                task.cancel()


@torch.no_grad()
def collect(data, frontend, min_views, threads, preview_count):
    shape = data.status.shape
    confidence = np.zeros(shape, np.float32)
    pixels = np.zeros((*shape, LANDMARKS, 2), np.float32)
    weights = np.zeros((*shape, LANDMARKS), np.float32)
    boxes = np.full((*shape, 4), np.nan, np.float32)
    registration = np.zeros((shape[0], IDENTITY + DYNAMIC), np.float32)
    winner = np.full(shape[0], -1)
    cameras = np.asarray([c.packed() for c in data.cameras], dtype=np.float32)
    samples = set(sample_rows(np.arange(shape[0]), preview_count))
    photos = {}
    calls = acquired = 0
    waiting = 0.0
    with closing(decoded(data, threads)) as images:
        while True:
            start = perf_counter()
            item = next(images, None)
            waiting += perf_counter() - start
            if item is None:
                break
            i, j, image = item
            acquired += 1
            if image.shape != (data.height, data.width, 3):
                raise ValueError(f"Unexpected resolution {image.shape} in {data.cameras[j].name}")
            # Every view is acquired independently. A failed crop cannot move the next ROI.
            frontend.reset()
            try:
                pred = frontend.predict(image, min_confidence=0.5, run_gmr=False)
            except FaceNotFound:
                data.status[i, j] = "no_face"
                continue
            confidence[i, j] = frontend.confidence
            if pred is None:
                data.status[i, j] = "low_confidence"
                continue
            box = pred.next_box.cpu().numpy()
            if not visible_box(box, data.width, data.height):
                data.status[i, j] = "clipped"
                continue
            xy, w = pred.pixels.cpu().numpy(), pred.weights.cpu().numpy()
            if not np.isfinite(xy).all() or not np.isfinite(w).all():
                data.status[i, j] = "nonfinite"
                continue
            # Only a new best camera can supply the GMR seed. Break ties by
            # camera index so asynchronous decoding cannot affect the choice.
            old = winner[i]
            if old < 0 or (confidence[i, j], -j) > (confidence[i, old], -old):
                identity, seed = frontend.seed()
                calls += 1
                reg = torch.cat((identity, seed[0])).cpu().numpy()
                if not np.isfinite(reg).all():
                    data.status[i, j] = "nonfinite"
                    continue
                registration[i] = reg
                winner[i] = j
            pixels[i, j], weights[i, j], boxes[i, j] = xy, w, box
            if i in samples:
                photos[i, j] = image

    for i, status in enumerate(data.status):
        idx = np.flatnonzero(status == "ok")
        if len(idx) < min_views or len(data.cameras) == 1:
            continue
        good = epipolar_inliers(cameras[idx], pixels[i, idx], weights[i, idx])
        status[idx[~good]] = "epipolar"
        # A foreign view can have the highest confidence. Never seed from it.
        if good.sum() >= min_views and status[winner[i]] != "ok":
            j = np.where(status == "ok", confidence[i], -1).argmax()
            frontend.reset()
            pred = frontend.predict(read_one(data, i, j), min_confidence=0.5)
            if pred is None:
                raise RuntimeError("Could not reacquire the selected GMR view")
            identity, seed = pred.registration
            registration[i] = torch.cat((identity, seed[0])).cpu().numpy()
            calls += 1
            if not np.isfinite(registration[i]).all():
                raise ValueError("Nonfinite replacement registration")
    weights[data.status != "ok"] = 0
    measurements = Measurements(
        data.ids,
        np.array([c.name for c in data.cameras]),
        cameras,
        data.status,
        confidence,
        pixels,
        weights,
        registration[:, :IDENTITY],
        registration[:, IDENTITY:],
    )
    return measurements, boxes, photos, dict(images=acquired, gmr_calls=calls, decode_wait=waiting)


def sample_rows(rows, count):
    if len(rows) <= count:
        return rows
    return rows[np.linspace(0, len(rows) - 1, count, dtype=int)]
