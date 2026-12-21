"""Loopback-only HTTP viewer. Local files, camera frames and state are never uploaded."""

import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gnm_live.io.sources import Options, SourceError
from gnm_live.tracking.regions import region_descriptions
from gnm_live.tracking.tuning import CONTROLS

from .protocol import packet
from .session import Session

WEB = Path(__file__).parent / "static"
STATIC = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/transport.js": ("transport.js", "text/javascript"),
    "/parameters.js": ("parameters.js", "text/javascript"),
    "/projection.js": ("projection.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
    "/mesh.js": ("mesh.js", "text/javascript"),
    "/keyframes.js": ("keyframes.js", "text/javascript"),
}


class Server(ThreadingHTTPServer):
    def __init__(self, port, engine):
        super().__init__(("127.0.0.1", port), Handler)
        self.engine = engine
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _headers(self, code, mime, length=None):
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        if length is None:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _reply(self, data=b"", mime="application/octet-stream", code=200):
        self._headers(code, mime, len(data))
        self.wfile.write(data)

    def _json(self, code=200, **body):
        self._reply(json.dumps(body, ensure_ascii=False).encode(), "application/json", code)

    def do_GET(self):
        """Serve only listed resources and the current model metadata."""
        if self.headers.get("Host") not in self.server.hosts:
            return self.send_error(403)
        engine = self.server.engine
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            return self._reply((WEB / name).read_bytes(), mime + "; charset=utf-8")
        if self.path == "/controls":
            return self._json(
                controls=CONTROLS,
                regions=region_descriptions(),
                video=engine.video.name if engine.video else None,
            )
        if self.path == "/appearance" and engine.appearance is not None:
            return self._reply(engine.appearance)
        if self.path == "/health":
            return self._json(
                ready=engine.ready.is_set(),
                error=engine.issue,
                running=engine.active is not None,
            )
        if self.path == "/topology" and engine.ready.is_set():
            data = engine.topology
            return self._reply(data) if data else self._reply(code=204)
        self.send_error(404)

    def do_POST(self):
        """Only the local page may open a capture, record or mutate the solver."""
        host = self.headers.get("Host")
        if (
            host not in self.server.hosts
            or self.headers.get("Origin") != "http://" + host
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 2048:
                return self.send_error(413)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError
            token = data.pop("token", None)
            if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9-]{32,36}", token):
                raise ValueError
            if self.path == "/shutdown":
                self.server.engine.request_shutdown()
                self._json(ok=True)
                self.server.shutdown()
                return
            if self.path in ("/reset", "/stop"):
                self.server.engine.control(token, self.path[1:])
                return self._json(ok=True)
            if self.path in ("/settings", "/record"):
                result = self.server.engine.configure(token, self.path[1:], data)
                return self._json(ok=True, result=result)
            if self.path != "/live":
                return self.send_error(404)
            settings = data.pop("settings", None)
            session = Session(Options(video=self.server.engine.video, **data), token, settings)
            self.server.engine.submit(session)
        except (TypeError, ValueError, OverflowError) as exc:
            return self._json(
                400,
                error=str(exc) if type(exc) is ValueError and str(exc) else "Invalid request",
            )
        except SourceError as exc:
            return self._json(HTTPStatus.CONFLICT, error=str(exc))
        self._stream(session)

    def _stream(self, session):
        # A stalled viewer may skip previews. It cannot block the fitting thread.
        try:
            self.connection.settimeout(3)
            self._headers(200, "application/octet-stream")
            while True:
                payload, done = session.poll()
                if payload:
                    self._chunk(payload)
                elif not done:
                    self._chunk(packet(dict(kind="heartbeat")))
                if done:
                    self._chunk(packet(dict(kind="end", error=session.error)))
                    self.wfile.write(b"0\r\n\r\n")
                    break
        except OSError:
            pass
        finally:
            session.stop.set()
            self.close_connection = True

    def _chunk(self, data):
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
