"""Inspect the first valid mesh in an export from gnm-live track."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    triangles = np.load(folder / "triangles.npy", allow_pickle=False)
    with (
        np.load(folder / "tracking.npz", allow_pickle=False) as archive,
        (folder / "frames.jsonl").open(encoding="utf8") as log,
    ):
        for line in log:
            meta = json.loads(line)
            if meta["tracked"]:
                key = f"{meta['frame']:06d}"
                vertices = archive[f"{key}/vertices"]
                print(f"Frame {key} has {len(vertices)} vertices and {len(triangles)} triangles")
                print("Camera intrinsics", archive[f"{key}/intrinsics"])
                return
    raise ValueError("No tracked frames found")


if __name__ == "__main__":
    main()
