"""Direct camera readers. Only the newest decoded image crosses to the tracker."""

import http.client
import ipaddress
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}
MAX_JPEG_BYTES = 12 * 1024 * 1024
MAX_LONG_SIDE = 1280
LOCAL_NETWORKS = tuple(
    ipaddress.ip_network(s)
    for s in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "127.0.0.0/8",
        "169.254.0.0/16",
    )
)


class SourceError(Exception):
    """A recoverable camera or media error safe to show in the viewer."""


def phone_url(address):
    """Accept a bare IP:port or full MJPEG URL."""
    if not isinstance(address, str) or not address.strip() or len(address) > 512:
        raise ValueError("Enter a local camera address")
    address = address.strip()
    try:
        url = urlsplit(address if "://" in address else "http://" + address)
        ip = ipaddress.IPv4Address(url.hostname)
        port = url.port
    except (ValueError, TypeError) as exc:
        raise ValueError("Enter a local IPv4 address and port") from exc
    if (
        url.scheme not in ("http", "https")
        or url.username is not None
        or url.fragment
        or not any(ip in net for net in LOCAL_NETWORKS)
        or port == 0
        or not address.isascii()
        or any(c.isspace() for c in address)
    ):
        raise ValueError("Use a local HTTP(S) MJPEG URL")
    return url._replace(path="/video" if url.path in ("", "/") else url.path)


@dataclass(frozen=True)
class Options:
    source: str
    mode: str
    rotation: int = 0
    usb: int = 0
    address: str = ""
    video: Path | None = None

    def __post_init__(self):
        if self.source not in ("usb", "phone", "video") or self.mode not in (
            "first",
            "every",
        ):
            raise ValueError("Choose an input and a GMR mode")
        if self.rotation not in (0, 90, 180, 270):
            raise ValueError("Invalid rotation")
        if self.source == "phone":
            phone_url(self.address)
        if type(self.usb) is not int or not 0 <= self.usb <= 15:
            raise ValueError("Camera ID must be between 0 and 15")
        if self.source == "video" and (self.video is None or not self.video.is_file()):
            raise ValueError("Invalid video source")


def jpeg_frames(response, stop):
    """Read multipart streams including split JPEG markers and missing lengths."""
    buf = bytearray()
    last = time.monotonic()
    while not stop.is_set():
        block = response.read1(65536)
        if not block:
            return
        buf.extend(block)
        while (start := buf.find(b"\xff\xd8")) >= 0:
            if start:
                del buf[:start]
            end = buf.find(b"\xff\xd9", 2)
            if end < 0:
                break
            last = time.monotonic()
            yield bytes(buf[: end + 2])
            del buf[: end + 2]
        else:
            del buf[:-1]
        if len(buf) > MAX_JPEG_BYTES or time.monotonic() - last > 5:
            raise SourceError("No valid MJPEG frames received. Check the stream path.")


def phone_frames(options, stop):
    url = phone_url(options.address)
    # Direct socket, no redirects and no change to other applications' proxies.
    factory = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    con = factory(url.hostname, url.port, timeout=3)
    try:
        con.request("GET", url._replace(netloc="", scheme="").geturl())
        response = con.getresponse()
        if response.status != 200:
            raise SourceError(f"Camera returned HTTP {response.status}. Check the stream URL.")
        for jpeg in jpeg_frames(response, stop):
            stamp = time.perf_counter()
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                yield stamp, bgr
    except (OSError, http.client.HTTPException, cv2.error) as exc:
        raise SourceError("Camera disconnected. Check the IP, port, Wi-Fi and camera app.") from exc
    finally:
        con.close()


def usb_frames(options, stop):
    cap = None
    apis = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for api in apis:
        cap = cv2.VideoCapture(options.usb, api)
        if cap.isOpened():
            break
        cap.release()
    if not cap.isOpened():
        raise SourceError(
            "Could not open the USB camera. Check its ID and permissions or close other camera apps."
        )
    try:
        # DirectShow renegotiates the pixel format when size or FPS changes.
        # Request MJPEG last to avoid falling back to low-rate raw YUY2 on USB.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        while not stop.is_set():
            ok, bgr = cap.read()
            if not ok:
                raise SourceError("USB camera read failed. Check the connection.")
            yield time.perf_counter(), bgr
    finally:
        cap.release()


def video_frames(options, stop):
    cap = cv2.VideoCapture(str(options.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps > 0:
            raise SourceError("Unable to open video file")
        # Feed all original images at up to 60 Hz. The tracker uses arrival time.
        period = 1.0 / min(fps, 60)
        start = time.perf_counter()
        index = 0
        while not stop.is_set():
            ok, bgr = cap.read()
            if not ok:
                return
            if stop.wait(max(0, start + index * period - time.perf_counter())):
                return
            yield time.perf_counter(), bgr
            index += 1
    finally:
        cap.release()


def orient(bgr, degrees):
    if degrees:
        bgr = cv2.rotate(bgr, ROTATIONS[degrees])
    scale = min(1.0, MAX_LONG_SIDE / max(bgr.shape[:2]))
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return bgr


@dataclass(frozen=True)
class Capture:
    number: int
    timestamp: float
    bgr: np.ndarray


class Camera:
    """A single replacement slot. Never build up a queue behind GPU work."""

    def __init__(self, options, stop):
        self.options = options
        self.stop = stop
        self.changed = threading.Condition()
        self.latest = None
        self.done = False
        self.error = None
        self.thread = threading.Thread(target=self._capture, name="capture", daemon=True)

    def _capture(self):
        reader = {"usb": usb_frames, "phone": phone_frames, "video": video_frames}[
            self.options.source
        ]
        try:
            for n, (stamp, bgr) in enumerate(reader(self.options, self.stop)):
                if self.stop.is_set():
                    break
                frame = Capture(n, stamp, orient(bgr, self.options.rotation))
                with self.changed:
                    self.latest = frame
                    self.changed.notify()
            if self.options.source != "video" and not self.stop.is_set():
                self.error = "Stream disconnected. Please reconnect."
        except SourceError as exc:
            self.error = str(exc)
        except Exception:
            self.error = "Capture failed. Check camera and format."
        finally:
            with self.changed:
                self.done = True
                self.changed.notify()

    def newest(self):
        """Take the freshest image after a one-time CUDA input-size change."""
        with self.changed:
            return self.latest

    def after(self, number):
        with self.changed:
            self.changed.wait_for(
                lambda: (
                    self.done
                    or self.stop.is_set()
                    or (self.latest is not None and self.latest.number > number)
                ),
                0.1,
            )
            if self.latest is not None and self.latest.number > number:
                return self.latest
            if self.done and self.error:
                raise SourceError(self.error)
            return None
