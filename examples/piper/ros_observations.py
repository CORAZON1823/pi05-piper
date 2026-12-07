"""ROS observation bridge; --execute also enables publishing Piper targets."""

import argparse
from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
import io
import json
import signal
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    from ros_sensors import LiveSensors

    sensors = LiveSensors(extra_checks=True)

    # LiveSensors disables rospy's own signal handlers. Explicitly unregister
    # the node when the shell wrapper terminates this background process.
    def shutdown(signum, frame):
        sensors.rospy.signal_shutdown(f"Piper bridge received signal {signum}")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    if args.execute:
        sensors.enable_publishing()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/actions" or not args.execute:
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 100000:
                    raise ValueError("Invalid request size")
                actions = np.asarray(json.loads(self.rfile.read(size)), dtype=float)
                if (
                    actions.ndim != 2
                    or actions.shape[1] != 14
                    or not 1 <= len(actions) <= 50
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError("Expected 1..50 finite 14-dimensional actions")
                # Match Piper's physical gripper opening range; no ALOHA geometry.
                actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0, 0.08)
                sensors.check_control_ownership()
                for target in actions:
                    began = time.monotonic()
                    sensors.snapshot(timeout=0.5)
                    sensors.publish(target)
                    time.sleep(max(0.0, 1.0 / 30 - (time.monotonic() - began)))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"OK")
            except Exception as error:
                self.send_error(503, str(error))

        def do_GET(self):
            if self.path != "/observation":
                self.send_error(404)
                return
            try:
                images, state, stamps = sensors.snapshot(timeout=5.0)
                buffer = io.BytesIO()
                np.savez(
                    buffer,
                    state=state,
                    stamps=stamps,
                    cam_high=images[0],
                    cam_left_wrist=images[1],
                    cam_right_wrist=images[2],
                )
                data = buffer.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as error:
                self.send_error(503, str(error))

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"ROS bridge ready on 127.0.0.1:{args.port}; execute={args.execute}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        sensors.rospy.signal_shutdown("Observation bridge stopped")


if __name__ == "__main__":
    main()
