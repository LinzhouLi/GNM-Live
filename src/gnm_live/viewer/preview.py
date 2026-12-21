"""Translate accepted states to a browser preview without blocking on JPEG encoding."""

import time
from collections import deque

import numpy as np
import torch

from gnm_live.inference.faceboxes import FaceNotFound
from gnm_live.inference.preprocessing import GLR_SIDE
from gnm_live.io.recording import sample
from gnm_live.pipeline import TrackingLost
from gnm_live.tracking.stream import Stream
from gnm_live.viewer.appearance import viewer_head

from .protocol import compress, packet


class PreviewStream:
    """One continuous track until an explicit reset, signal loss or a time gap."""

    def __init__(self, pipe, mode, render_head=None):
        self.render_head = render_head
        self.pipe = pipe
        self.stream = Stream(pipe, mode)
        self.times = deque(maxlen=60)
        self.lost = 0
        self.skipped = 0
        self.last_number = -1
        self.snapshots = 0
        self.segment = None
        self.keyframe = False

    @torch.no_grad()
    def process(self, frame, encoder, recorder=None):
        pipe = self.pipe
        height, width = frame.bgr.shape[:2]
        self.skipped += frame.number - self.last_number - 1
        self.last_number = frame.number
        image = encoder.submit(compress, frame.bgr)
        recording = recorder is not None and not recorder.done.is_set()
        rendered, state = frame.bgr, None
        start = time.perf_counter()
        geometry = b""
        meta = dict(
            kind="frame",
            number=frame.number,
            captureTime=frame.timestamp,
            width=width,
            height=height,
            skipped=self.skipped,
            mode=self.stream.mode,
            state="searching",
        )
        try:
            result = self.stream.step(frame.bgr, frame.timestamp)
            # The blocking copy fences the pinned upload before the next frame.
            # Keep positions in camera space. The browser applies K for overlay.
            prediction = result.prediction
            filtered = result.fitted_pixels is not prediction.pixels
            parts = [result.vertices.flatten(), prediction.pixels.flatten()]
            if filtered:
                parts.append(result.fitted_pixels.flatten())
            parts.extend(
                (
                    result.fit.head_position,
                    pipe.cameras[0, 12:16],
                    prediction.next_box,
                    pipe.frontend.roi,
                )
            )
            data = torch.cat(parts).cpu().numpy()
            if not np.isfinite(data).all() or data[-1] <= 0:
                raise TrackingLost("Invalid geometry or GLR crop")
            # Use the actual pre-inference transform, not an expansion of this frame's box.
            wire, head, intrinsics, box, roi = np.split(data, [-14, -11, -7, -3])
            x, y, scale = roi.tolist()
            edge = GLR_SIDE / scale
            fit = result.fit
            if fit.index == 0:
                self.segment = frame.number
            if recording:
                if self.render_head is None:
                    self.render_head = viewer_head(pipe.head)
                rendered, state = sample(pipe, result, wire, self.render_head)
            geometry = wire.tobytes()
            meta.update(
                state="tracking",
                version=fit.version,
                error=round(fit.error_px, 3),
                headPositionM=head.tolist(),
                intrinsics=intrinsics.tolist(),
                fitIndex=fit.index,
                segment=self.segment,
                trackingBox=box.tolist(),
                cropBox=[x, y, x + edge, y + edge],
                filtered=filtered,
                keyframe=fit.keyframe,
                updated=fit.identity_update,
                keyframes=fit.keyframes,
                capacity=pipe.settings.capacity,
                deltaId=fit.identity_delta,
                accepted=fit.accepted,
                rejected=fit.rejected,
                refinementTrials=fit.refinement_trials,
                cost0=fit.initial_cost,
                cost=fit.final_cost,
            )
            self.snapshots += 1
        except FaceNotFound:
            # No landmarks or network history were published. Retry detection.
            pass
        except TrackingLost:
            self.lost += 1
            self.stream.reset()
        end = time.perf_counter()
        # Capture cadence includes frames replaced before fitting. Driver FPS
        # metadata alone can reflect the request even if frames arrive slower.
        self.times.append((frame.number, frame.timestamp, end))
        first_number, first_capture, first_end = self.times[0]
        interval = frame.timestamp - first_capture
        capture_fps = (frame.number - first_number) / interval if interval > 0 else 0
        fps = (len(self.times) - 1) / max(end - first_end, 1e-6)
        jpeg = image.result()
        meta.update(
            fps=round(fps, 1),
            captureFps=round(capture_fps, 1),
            ms=round((end - start) * 1000, 2),
            losses=self.lost,
            latency=round((time.perf_counter() - frame.timestamp) * 1000, 2),
        )
        meta["settings"] = pipe.tuning.values
        meta["confidence"] = pipe.frontend.confidence
        if recorder is not None:
            if recording:
                recorder.submit(meta, frame.bgr, rendered, state)
            meta["recording"] = recorder.info()
        self.keyframe = meta.get("keyframe", False)
        return packet(meta, geometry, jpeg)
