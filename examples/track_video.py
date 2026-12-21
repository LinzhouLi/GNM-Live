"""Print fitted head positions for a local video without starting a server."""

import argparse
from pathlib import Path

import cv2

from gnm_live import HeadTracker, TrackerConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps > 0:
            raise ValueError("Expected a video with a valid frame rate")
        with HeadTracker(TrackerConfig(gmr_mode="every")) as tracker:
            frame = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                result = tracker.track(bgr, timestamp=frame / fps)
                if result is not None:
                    print(frame, result.pose.position_m.tolist(), result.error_px)
                frame += 1
    finally:
        cap.release()


if __name__ == "__main__":
    main()
