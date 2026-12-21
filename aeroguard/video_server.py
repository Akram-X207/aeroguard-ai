"""Local MJPEG HTTP video streaming server for AeroGuard AI."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Optional

from aeroguard.overlays import make_status_jpeg

VIDEO_PORT = 8765
NO_SIGNAL_JPEG = make_status_jpeg("STANDBY", "Press Start Monitoring or use Cloud / Demo tabs")


class VideoStreamHandler(BaseHTTPRequestHandler):
    state = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.split("?")[0] != "/video":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        last_sent = None
        last_write = 0.0
        try:
            while True:
                with self.state.lock:
                    jpeg = self.state.latest_frame
                    running = self.state.running
                if jpeg is None:
                    jpeg = NO_SIGNAL_JPEG
                if jpeg is last_sent and time.monotonic() - last_write < 1.0:
                    time.sleep(0.05 if not running else 0.02)
                    continue
                last_sent = jpeg
                last_write = time.monotonic()
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                )
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass


def start_video_server(state, start_port: int = VIDEO_PORT) -> Optional[int]:
    handler = type("BoundVideoHandler", (VideoStreamHandler,), {"state": state})
    for port in range(start_port, start_port + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        except OSError:
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return port
    return None

