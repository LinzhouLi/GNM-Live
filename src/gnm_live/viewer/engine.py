"""Single CUDA owner, bounded preview delivery and recoverable video sessions."""

import struct
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

import cv2
import torch

from gnm_live.io.sources import Camera, SourceError
from gnm_live.layout import FULL_VERTICES, LANDMARKS
from gnm_live.pipeline import Pipeline
from gnm_live.runtime import configure
from gnm_live.viewer.appearance import viewer_head

from .preview import PreviewStream


class Engine:
    """Keep CUDA graphs in one thread even as browser requests come and go."""

    def __init__(self, video=None):
        self.queue = Queue(maxsize=1)
        self.lock = threading.Lock()
        self.active = None
        self.ready = threading.Event()
        self.shutdown = threading.Event()
        self.issue = None
        self.video = video
        self.topology = self.appearance = None
        self.thread = threading.Thread(target=self._run, name="gnm", daemon=True)

    def submit(self, session):
        with self.lock:
            if self.shutdown.is_set():
                raise SourceError("Shutting down")
            if self.issue or not self.ready.is_set():
                raise SourceError(self.issue or "The model is warming up. Please wait.")
            if self.active and not self.active.stop.is_set():
                raise SourceError("Another session is active. Stop it first.")
            if self.queue.full():
                raise SourceError("Switching inputs. Please wait.")
            self.active = session
            self.queue.put_nowait(session)

    def control(self, token, command):
        with self.lock:
            s = self.active
            if s and s.token == token:
                if command == "reset":
                    s.recalibrate.set()
                elif command == "stop":
                    s.stop.set()

    def configure(self, token, command, data):
        with self.lock:
            s = self.active
            if not s or s.token != token or s.stop.is_set():
                raise SourceError("This session has ended")
            if command == "settings":
                mode = data.pop("mode", s.settings[0])
                s.configure(mode, data)
                return s.settings[1]
        if command != "record" or type(data.get("enabled")) is not bool:
            raise ValueError("Invalid recording request")
        return s.record(data["enabled"])

    def request_shutdown(self):
        """Refuse a shutdown while another tab is capturing a stream."""
        with self.lock:
            if self.active is not None:
                raise SourceError("Stop capture before shutting down")
            self.shutdown.set()

    def close(self):
        self.shutdown.set()
        with self.lock:
            if self.active:
                self.active.stop.set()
        self.thread.join(timeout=6)

    @torch.no_grad()
    def _run(self):
        try:
            configure()
            tic = time.perf_counter()
            pipe = Pipeline(1280, 720)
            encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jpeg")
            self.render_head = viewer_head(pipe.head)
            self.appearance = self.render_head.appearance
            triangles = self.render_head.triangles.cpu().numpy()
            if triangles.min() < 0 or triangles.max() >= FULL_VERTICES or FULL_VERTICES > 65535:
                raise ValueError("Invalid GNM triangle indices")
            self.topology = (
                struct.pack("<II", FULL_VERTICES, LANDMARKS) + triangles.astype("<u2").tobytes()
            )
            print(
                f"GPU ready in {time.perf_counter() - tic:.1f}s on {torch.cuda.get_device_name()}",
                flush=True,
            )
        except Exception:
            traceback.print_exc()
            self.issue = "Could not load the model. Check the GNM server log."
            return
        finally:
            self.ready.set()

        with encoder:
            while not self.shutdown.is_set():
                try:
                    session = self.queue.get(timeout=0.2)
                except Empty:
                    continue
                error = None
                try:
                    if not session.stop.is_set() and not self.shutdown.is_set():
                        self._track(pipe, encoder, session)
                except SourceError as exc:
                    error = str(exc)
                except Exception:
                    traceback.print_exc()
                    error = "Tracking failed. Check the server log and reconnect."
                finally:
                    session.stop.set()
                    recorded = session.record(False)
                    if recorded and recorded["error"] and not error:
                        error = recorded["error"]
                    session.finish(error)
                    with self.lock:
                        if self.active is session:
                            self.active = None
                    pipe.reset()
                    del session

    def _track(self, pipe, encoder, session):
        cam = Camera(session.options, session.stop)
        online = PreviewStream(pipe, session.options.mode, self.render_head)
        if session.options.source == "video":
            # Inspect the header only. Do not consume samples while rebinding.
            cap = cv2.VideoCapture(str(session.options.video))
            try:
                if not cap.isOpened():
                    raise SourceError("Unable to open video file")
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if session.options.rotation in (90, 270):
                    width, height = height, width
                from gnm_live.io.sources import MAX_LONG_SIDE

                resize = min(1.0, MAX_LONG_SIDE / max(width, height))
                online.stream.bind(round(width * resize), round(height * resize))
            finally:
                cap.release()
        cam.thread.start()
        try:
            last_input = time.monotonic()
            while not session.stop.is_set() and not self.shutdown.is_set():
                frame = cam.after(online.last_number)
                if frame is None:
                    if cam.done:
                        break
                    if time.monotonic() - last_input > 7:
                        raise SourceError("No frames received. Check the camera or phone address.")
                    continue
                last_input = time.monotonic()
                height, width = frame.bgr.shape[:2]
                if (width, height) != (pipe.width, pipe.height):
                    # Graph binding can take longer than the history gap. Start
                    # the trajectory on the newest frame once the GPU is ready.
                    online.stream.bind(width, height)
                    frame = cam.newest()
                    if session.stop.is_set():
                        break
                if session.recalibrate.is_set():
                    session.recalibrate.clear()
                    online.stream.reset()
                # Only the CUDA owner writes graph buffers. One coherent snapshot per fit.
                mode, values = session.settings
                if online.stream.mode != mode:
                    online.stream.set_mode(mode)
                if pipe.tuning.values != values:
                    pipe.tuning.apply(values)
                data = online.process(frame, encoder, session.recording)
                session.publish(data, keyframe=online.keyframe)
            print(
                f"{session.options.source}/{online.stream.mode} fitted={online.snapshots}, "
                f"skipped={online.skipped}, lost={online.lost}",
                flush=True,
            )
        finally:
            session.stop.set()
            cam.thread.join(timeout=0.6)
