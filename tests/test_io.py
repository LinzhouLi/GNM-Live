"""CPU tests for the camera, viewer protocol and recording boundaries."""

import io
import json
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import call, patch

import cv2
import numpy as np

from gnm_live.io.recording import SAMPLE, Recording
from gnm_live.io.sources import Options, jpeg_frames, orient, phone_frames, phone_url, usb_frames
from gnm_live.viewer.protocol import packet
from gnm_live.viewer.server import STATIC, WEB
from gnm_live.viewer.session import Session


class InputTests(unittest.TestCase):
    def test_camera_addresses(self):
        self.assertEqual(phone_url("192.168.0.10:8081").path, "/video")
        self.assertEqual(phone_url("https://10.0.0.1/feed").path, "/feed")
        for bad in (
            "example.org",
            "http://8.8.8.8",
            "file:///input",
            "http://user@10.0.0.1",
            "10.0.0.1:0",
        ):
            with self.assertRaises(ValueError):
                phone_url(bad)
        with self.assertRaises(ValueError):
            Options("usb", "every", usb=-1)
        with self.assertRaises(ValueError):
            Options("video", "every")

    def test_mjpeg_split_markers_and_concatenated_frames(self):
        a, b = b"\xff\xd8abc\xff\xd9", b"\xff\xd8xyz\xff\xd9"

        class SlowStream(io.BytesIO):
            def read1(self, n):
                return self.read(2)

        for source in [SlowStream, io.BytesIO]:
            response = source(b"noise" + a + b"\r\n" + b)
            self.assertEqual(list(jpeg_frames(response, threading.Event())), [a, b])

    def test_phone_decodes_local_color_stream(self):
        # Exercise real HTTP framing and OpenCV decoding without a physical camera.
        images = []
        for color in ((20, 80, 230), (210, 55, 18)):
            pixels = np.full((22, 38, 3), color, np.uint8)
            ok, jpg = cv2.imencode(".jpg", pixels)
            self.assertTrue(ok)
            images.append(jpg.tobytes())
        requests = []

        class Phone(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=test")
                self.end_headers()
                for image in images:
                    self.wfile.write(b"--test\r\nContent-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(image + b"\r\n")
                self.wfile.write(b"--test--\r\n")

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Phone) as server:
            worker = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            worker.start()
            try:
                address = f"127.0.0.1:{server.server_port}"
                options = Options("phone", "every", address=address)
                frames = list(phone_frames(options, threading.Event()))
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(requests, ["/video"])
        self.assertEqual(len(frames), 2)
        self.assertGreaterEqual(frames[1][0], frames[0][0])
        for (_, frame), data in zip(frames, images, strict=True):
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(frame, decoded)

    def test_usb_requests_mjpeg_last_and_releases_device(self):
        # Some drivers reset the codec when a later size or rate is negotiated.
        stop = threading.Event()
        image = np.zeros((10, 12, 3), np.uint8)
        with patch("gnm_live.io.sources.cv2.VideoCapture") as capture:
            device = capture.return_value
            device.isOpened.return_value = True
            device.read.return_value = (True, image)
            frames = usb_frames(Options("usb", "first", usb=2), stop)
            self.assertIs(next(frames)[1], image)
            stop.set()
            self.assertEqual(list(frames), [])
            self.assertEqual(capture.call_args.args[0], 2)
            self.assertEqual(
                device.set.call_args_list,
                [
                    call(cv2.CAP_PROP_FRAME_WIDTH, 1280),
                    call(cv2.CAP_PROP_FRAME_HEIGHT, 720),
                    call(cv2.CAP_PROP_FPS, 30),
                    call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                ],
            )
            device.release.assert_called_once_with()

    def test_input_rotation(self):
        bgr = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        np.testing.assert_equal(orient(bgr, 90), np.rot90(bgr, -1))
        self.assertEqual(orient(np.zeros((1920, 1080, 3), np.uint8), 0).shape, (1280, 720, 3))


class ViewerTests(unittest.TestCase):
    def test_packet_alignment(self):
        data = packet({"kind": "frame"}, b"abcd", b"xyz")
        js, geo, jpeg = struct.unpack_from("<III", data)
        self.assertEqual(js % 4, 0)
        self.assertEqual(len(data), 12 + js + geo + jpeg)
        self.assertEqual(json.loads(data[12 : 12 + js]), {"kind": "frame"})
        self.assertEqual(data[-7:], b"abcdxyz")
        with self.assertRaises(ValueError):
            packet({"error": float("nan")})

    def test_keyframes_survive_latest_frame_queue(self):
        session = Session(Options("usb", "first"), "test")
        session.publish(b"key", keyframe=True)
        session.publish(b"discard")
        session.publish(b"latest")
        session.finish(None)
        self.assertEqual(session.poll(), (b"key", False))
        self.assertEqual(session.poll(), (b"latest", True))

    def test_web_bundle_is_english_and_local(self):
        self.assertNotIn("/example", STATIC)
        for filename, _ in STATIC.values():
            content = (WEB / filename).read_text("utf8")
            self.assertNotRegex(content, r"[\u3400-\u9fff]")
        html = (WEB / "index.html").read_text("utf8")
        self.assertIn('lang="en"', html)
        self.assertNotIn("https://", html)
        self.assertIn("videoSource", html)

    def test_recording_alignment_with_missing_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            rec = Recording(Path(folder))
            bgr = np.full((21, 31, 3), 45, np.uint8)
            for i in range(3):
                state = np.zeros(1, dtype=SAMPLE) if i != 1 else None
                rec.submit(dict(number=i, captureFps=30.0), bgr, bgr, state)
            result = rec.close()
            self.assertEqual(result["error"], "")
            self.assertEqual(result["frames"], 3)
            rows = [json.loads(s) for s in (rec.path / "frames.jsonl").read_text().splitlines()]
            self.assertEqual([r["sample"] for r in rows], ["000000", None, "000002"])
            with np.load(rec.path / "samples.npz", allow_pickle=False) as samples:
                self.assertEqual(samples.files, ["000000", "000002"])
                self.assertEqual(samples["000000"].dtype, SAMPLE)
            for name in ("input", "result"):
                cap = cv2.VideoCapture(str(rec.path / (name + ".avi")))
                try:
                    self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 3)
                    self.assertEqual(cap.read()[1].shape, (22, 32, 3))
                finally:
                    cap.release()
