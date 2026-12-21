"""Bounded single-viewer mailbox and opt-in recording lifecycle."""

import threading
from collections import deque

from gnm_live.inference.pipeline import GMR_MODES
from gnm_live.io.recording import Recording
from gnm_live.io.sources import SourceError
from gnm_live.layout import MAX_GEOMETRY_BATCH
from gnm_live.tracking.tuning import DEFAULTS, validated


class Session:
    """One HTTP reader, a GPU producer and no unbounded video recording."""

    def __init__(self, options, token, settings=None):
        self.configure(options.mode, DEFAULTS if settings is None else settings)
        self.recording = None
        self.options = options
        self.token = token
        self.stop = threading.Event()
        self.recalibrate = threading.Event()
        self.changed = threading.Condition()
        self.latest = None
        # A slow HTTP reader may miss previews, but must see every admitted pose.
        self.pending_keys = deque(maxlen=MAX_GEOMETRY_BATCH)
        self.done = False
        self.error = None

    def configure(self, mode, values):
        """Publish one immutable-by-convention snapshot to the CUDA owner."""
        if mode not in GMR_MODES:
            raise ValueError("Invalid GMR mode")
        self.settings = (mode, validated(values))

    def record(self, enabled):
        with self.changed:
            if enabled:
                if self.stop.is_set() or self.done or self.recording is not None:
                    raise SourceError("Cannot start a recording in this session")
                self.recording = Recording()
                return self.recording.info()
            recorder, self.recording = self.recording, None
        return recorder.close() if recorder else None

    def publish(self, payload, *, keyframe=False):
        with self.changed:
            # A keyframe doubles as a regular preview. Never encode or send it twice.
            if keyframe:
                self.pending_keys.append(payload)
            self.latest = None if keyframe else payload
            self.changed.notify()

    def poll(self, timeout=0.5):
        with self.changed:
            self.changed.wait_for(
                lambda: self.done or self.pending_keys or self.latest is not None,
                timeout,
            )
            if self.pending_keys:
                data = self.pending_keys.popleft()
            else:
                data, self.latest = self.latest, None
            return data, self.done and not self.pending_keys and self.latest is None

    def finish(self, error):
        with self.changed:
            self.error = error
            self.done = True
            self.changed.notify()
