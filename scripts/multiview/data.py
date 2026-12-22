"""Read synchronized, calibrated views without materializing video in memory."""

import csv
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    name: str
    k: np.ndarray
    rt: np.ndarray  # World to camera, translation in metres.

    @property
    def center(self):
        return -self.rt[:, :3].T @ self.rt[:, 3]

    def packed(self):
        return np.r_[self.rt[:, :3].ravel(), self.rt[:, 3], self.k.diagonal()[:2], self.k[:2, 2]]


def _select(cameras, names):
    if not names:
        return cameras
    lookup = {c.name: c for c in cameras}
    if len(set(names)) != len(names) or set(names) - lookup.keys():
        raise ValueError("Camera IDs must be unique and present in the calibration")
    return [lookup[name] for name in names]


def _near_black(image):
    # Tolerate compression noise and isolated bright sensor pixels.
    sample = image[::8, ::8]
    return np.count_nonzero(sample > 20) < sample.size * 0.005


def _thumbnail(image):
    small = cv2.resize(image, (64, 96), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def isolated_jump(before, current, after):
    """Compare immediate source neighbours, even when fitting a subsampled clip."""
    if before is None or after is None:
        return False
    change = min(np.mean((current - x) ** 2) for x in (before, after))
    # At least a 23 dB discontinuity on both sides and a return to the old view.
    return change > 255**2 * 10**-2.3 and change > 4 * np.mean((before - after) ** 2)


def _capture(path):
    # Several cameras per GPU are decoded at once. Bound FFmpeg's inner pool.
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])


def _video_frames(cap, ids, valid):
    start = max(0, ids[0] - 1)
    if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(start)):
        raise OSError(f"Cannot seek to frame {start}")
    before = current = image = None
    wanted = set(ids)
    for index in range(start, ids[-1] + 2):
        ok, following = cap.read()
        after = _thumbnail(following) if ok else None
        frame = index - 1
        if frame in wanted and image is not None:
            reason = "ok"
            if valid is not None and (frame >= len(valid) or not valid[frame]):
                reason = "jump_mask"
            elif _near_black(image):
                reason = "black"
            elif isolated_jump(before, current, after):
                reason = "jump"
            yield frame, reason, image
        if not ok:
            break  # Never advance frame IDs past a decoder failure.
        before, current, image = current, after, following


class Nersemble:
    def __init__(self, root, subject, sequence, selection, names, max_views):
        base = root / subject
        folder = base / "sequences" / sequence
        self.images = folder / "images"
        files = sorted(self.images.glob("cam_*_s.mp4"))
        if not files:
            raise FileNotFoundError(f"No cam_*_s.mp4 in {self.images}")
        params = json.loads((base / "calibration/camera_params.json").read_text())
        # A truncated first camera must not shorten every other track.
        count = 0
        for path in files:
            cap = _capture(path)
            try:
                length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if length > count:
                    count = length
                    self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            finally:
                cap.release()
        if not count:
            raise OSError(f"No readable videos under {self.images}")
        self.ids = np.arange(count)[selection]
        k = np.asarray(params["intrinsics"], dtype=float)
        k[0] *= self.width / 2200
        k[1] *= self.height / 3208
        cameras = []
        for path in files:
            name = path.stem[4:-2]
            rt = np.array(params["world_2_cam"][name], dtype=float)[:3]
            cameras.append(Camera(name, k, rt))
        self.cameras = _select(cameras, names)[:max_views]
        self.status = np.full((len(self.ids), len(self.cameras)), "missing", dtype="U16")
        masks = folder / "frame_jump_validation.npz"
        self.valid = {}
        if masks.exists():
            with np.load(masks) as archive:
                self.valid = dict(archive)

    def images_for(self, j):
        name = f"cam_{self.cameras[j].name}_s.mp4"
        cap = _capture(self.images / name)
        rows = {frame: i for i, frame in enumerate(self.ids)}
        try:
            if not cap.isOpened():
                return
            for frame, reason, image in _video_frames(cap, self.ids, self.valid.get(name)):
                i = rows[frame]
                self.status[i, j] = reason
                if reason == "ok":
                    yield i, image
        finally:
            cap.release()


def _ava_lut():
    # Linear BGR bytes to the display transfer used by the Ava256 preprocessing.
    black = np.array([4.2, 3.1, 4.4]) / 255
    gain = np.array([1.6, 1.1059, 1.279545])
    value = (np.arange(256)[:, None] / 255 * gain - black) / (1.1059 * (1 - black))
    return np.rint(255 * value.clip(0, 1) ** (1 / 1.5254)).astype(np.uint8).reshape(256, 1, 3)


_AVA_LUT = _ava_lut()


def ava_views(centers, pose, limit):
    """Select a frontal anchor and angularly separated views in the head frame."""
    rays = (centers - pose[:, 3] * 0.001) @ pose[:, :3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True).clip(min=1e-8)
    # Ava256's local +Z points out through the face.
    eligible = (rays[:, 2] > np.cos(np.deg2rad(75))) & (np.abs(rays[:, 1]) < 0.71)
    status = np.where(eligible, "unselected", "rear_or_steep").astype("U16")
    score = rays[:, 2].copy()
    distance = np.full(len(rays), np.inf)
    for _ in range(min(int(eligible.sum()), limit)):
        j = np.argmax(np.where(eligible, score, -np.inf))
        status[j] = "selected"
        eligible[j] = False
        distance = np.minimum(distance, 1 - rays @ rays[j])
        score = distance * rays[:, 2]
    return status


class Ava256:
    width, height = 667, 1024

    def __init__(self, root, subject, sequence, selection, names, max_views):
        folder = root / subject / "decoder"
        self.images = folder / "image"
        with (folder / "frame_list.csv").open(newline="") as f:
            ids = [int(r["frame_id"]) for r in csv.DictReader(f) if r["seg_id"] == sequence]
        self.ids = np.array(ids, dtype=np.int64)[selection]
        cameras = []
        for row in json.loads((folder / "camera_calibration.json").read_text())["KRT"]:
            k = np.asarray(row["K"], dtype=float).T
            k[:2] /= 4
            rt = np.asarray(row["T"], dtype=float).T[:3]
            rt[:, 3] /= 1000
            cameras.append(Camera(str(row["cameraId"]), k, rt))
        self.cameras = _select(cameras, names)
        centers = np.array([c.center for c in self.cameras])
        self.status = np.full((len(self.ids), len(self.cameras)), "missing_pose", dtype="U16")
        with ZipFile(folder / "head_pose/head_pose.zip") as poses:
            for i, frame in enumerate(self.ids):
                try:
                    pose = np.loadtxt(BytesIO(poses.read(f"{frame:06}.txt")))
                except (KeyError, ValueError, BadZipFile):
                    continue
                if pose.shape == (3, 4) and np.isfinite(pose).all():
                    self.status[i] = ava_views(centers, pose, max_views)

        self.selected = self.status == "selected"
        self.status[self.selected] = "missing"

    def images_for(self, j):
        indices = np.flatnonzero(self.selected[:, j])
        name = f"cam{self.cameras[j].name}"
        path = self.images / f"{name}.zip"
        if not len(indices) or not path.exists():
            return
        try:
            with ZipFile(path) as images:
                for i in indices:
                    try:
                        raw = images.read(f"{name}/{self.ids[i]:06}.avif")
                        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    except (KeyError, BadZipFile, cv2.error):
                        continue
                    if image is None:
                        self.status[i, j] = "decode"
                    elif _near_black(image):
                        self.status[i, j] = "black"
                    else:
                        self.status[i, j] = "ok"
                        yield i, cv2.LUT(image, _AVA_LUT)
        except BadZipFile:
            self.status[indices, j] = "decode"


def dataset(args):
    if args.start < 0 or args.stride < 1 or (args.frames is not None and args.frames < 1):
        raise ValueError("Expected a nonnegative start, positive stride and positive frame count")
    if not 3 <= args.min_views <= args.max_views:
        raise ValueError("Expected 3 <= min-views <= max-views")
    stop = args.start + args.stride * args.frames if args.frames else None
    selection = slice(args.start, stop, args.stride)
    source = {"nersemble": Nersemble, "ava256": Ava256}[args.dataset]
    data = source(
        Path(args.root), args.subject, args.sequence, selection, args.cameras, args.max_views
    )
    if not len(data.ids) or len(data.cameras) < args.min_views:
        raise ValueError("No selected frames or too few cameras for this sequence")
    return data
