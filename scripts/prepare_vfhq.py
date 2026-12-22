"""Index local VFHQ clips. Preserve RGBA sources and split RGB and soft alpha."""

import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

INDEX = "frames.json"
JPEG = [
    cv2.IMWRITE_JPEG_QUALITY,
    95,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
]


def selection(parser):
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="CSV with a relative_path column")
    parser.add_argument("--limit", type=int)


def clips(args):
    root = args.root.resolve()
    if args.limit is not None and args.limit < 1:
        raise ValueError("Expected positive --limit")
    if args.manifest:
        with args.manifest.open(newline="") as f:
            names = list(dict.fromkeys(r["relative_path"] for r in csv.DictReader(f)))
    else:
        names = sorted(
            d.relative_to(root).as_posix() for d in root.glob("group*/Clip+*") if d.is_dir()
        )
    if not names:
        raise ValueError("No VFHQ clips selected")
    for name in names[: args.limit]:
        path = root / name
        if not re.fullmatch(r"group[0-9]+/Clip\+[^/]+", name) or not path.is_dir():
            raise ValueError(f"Missing or invalid clip {name!r}")
        yield path


class InvalidSource(ValueError):
    """An unusable frame must not change the numbering of subsequent frames."""


def write_pair(source, jpg, mask):
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise InvalidSource(f"Expected 8-bit RGBA in {source}")
    ok, rgb = cv2.imencode(".jpg", image[:, :, :3], JPEG)
    saved, alpha = cv2.imencode(".png", image[:, :, 3], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok or not saved:
        raise OSError(f"Image encoding failed for {source}")
    if cv2.imdecode(rgb, cv2.IMREAD_COLOR).shape[:2] != image.shape[:2] or not np.array_equal(
        cv2.imdecode(alpha, cv2.IMREAD_UNCHANGED), image[:, :, 3]
    ):
        raise ValueError(f"Encoded image validation failed for {source}")
    for path, buf in ((jpg, rgb), (mask, alpha)):
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(buf.tobytes())
        tmp.replace(path)
    return [image.shape[1], image.shape[0], rgb.nbytes, alpha.nbytes]


def convert(clip):
    sources = sorted((p for p in clip.glob("*.png") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not sources or len(set(int(p.stem) for p in sources)) != len(sources):
        raise ValueError(f"Missing or ambiguous frame IDs in {clip}")
    index = clip / INDEX
    old = json.loads(index.read_text()) if index.is_file() else {}
    before = old.get("frames", {}) if old.get("version") == 1 else {}
    frames = {}
    unchanged = True
    for folder in ("images", "masks"):
        (clip / folder).mkdir(exist_ok=True)
    for p in sources:
        jpg = clip / "images" / (p.stem + ".jpg")
        mask = clip / "masks" / p.name
        stat = p.stat()
        key = [stat.st_size, stat.st_mtime_ns]
        prev = before.get(p.stem)
        if (
            prev
            and prev[:2] == key
            and jpg.is_file()
            and mask.is_file()
            and [jpg.stat().st_size, mask.stat().st_size] == prev[-2:]
        ):
            frames[p.stem] = prev
        else:
            unchanged = False
            try:
                frames[p.stem] = key + write_pair(p, jpg, mask)
            except InvalidSource as exc:
                print(f"Flagging invalid frame: {exc}", flush=True)
                frames[p.stem] = None
    sizes = {tuple(v[2:4]) for v in frames.values() if v}
    if not sizes:
        raise InvalidSource(f"No valid 8-bit RGBA frames in {clip}")
    if len(sizes) != 1:
        raise ValueError(f"Multiple input sizes within {clip}")
    width, height = sizes.pop()
    record = dict(version=1, width=width, height=height, frames=frames)
    if old != record:
        tmp = index.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(index)
    return sum(v is not None for v in frames.values()), unchanged and old == record


def prepare(clip):
    cv2.setNumThreads(1)
    try:
        return convert(clip)
    except (OSError, ValueError, cv2.error) as exc:
        print(f"FAILED {clip}: {exc}", flush=True)
        return 0, False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    selection(p)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    paths = list(clips(args))
    total = skipped = failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (count, cached) in enumerate(pool.map(prepare, paths), 1):
            total += count
            skipped += cached
            failed += not count
            if i % 50 == 0 or i == len(paths):
                print(
                    f"{i}/{len(paths)} clips, {total} frames, {skipped} unchanged, {failed} failed",
                    flush=True,
                )
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
