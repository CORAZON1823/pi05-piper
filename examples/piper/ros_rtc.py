"""ROS-side RTC action queue and independent nominal 30 Hz publishing loop.

Run using the ROS Python environment. HTTP never executes action chunks synchronously.
Without --execute it consumes the timeline and logs, but creates no publishers.
"""

import argparse
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import signal
import threading
import time

import numpy as np
from rtc_queue import ActionTimeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from ros_sensors import LiveSensors

    timeline = ActionTimeline(horizon=32)
    sensors = LiveSensors(extra_checks=True)
    halt = threading.Event()
    latest = {"sample": None, "time": 0.0, "error": None}
    if args.execute:
        sensors.enable_publishing()

    def shutdown(signum, frame):
        timeline.stop(f"signal {signum}")
        halt.set()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    def collect():
        while not halt.is_set() and not sensors.rospy.is_shutdown():
            try:
                sample = sensors.snapshot(timeout=0.2)
                with timeline.lock:
                    latest.update(sample=sample, time=time.monotonic(), error=None)
            except Exception as error:
                with timeline.lock:
                    latest["error"] = repr(error)

    def control():
        period = 1.0 / 30
        deadline = None
        with (args.output / "control.jsonl").open("w", buffering=1) as log:
            while not halt.is_set() and not sensors.rospy.is_shutdown():
                if timeline.status()["stopped"]:
                    break
                if not timeline.status()["started"]:
                    halt.wait(0.005)
                    continue
                if deadline is None:
                    deadline = time.monotonic()
                halt.wait(max(0.0, deadline - time.monotonic()))
                if halt.is_set():
                    break
                try:
                    with timeline.lock:
                        now = time.monotonic()
                        age = now - latest["time"]
                        if latest["sample"] is None or age > 0.5:
                            raise RuntimeError("Camera/joint observation stale: {}".format(latest["error"]))
                        # Do not catch up by publishing multiple commands in a burst.
                        if now - deadline > 2 * period:
                            raise RuntimeError("Controller missed its deadline by more than two periods")
                        item = timeline.next_action()
                        if item is None:
                            continue
                        step, target = item
                        if args.execute:
                            sensors.publish(target)
                        entry = {
                            "step": step,
                            "monotonic": now,
                            "wall_time": time.time(),
                            "revision": timeline.revision,
                            "plan_start": timeline.start,
                            "target": target.tolist(),
                            "feedback": latest["sample"][1].tolist(),
                            "sensor_age_s": age,
                            "lateness_s": now - deadline,
                            "published": args.execute,
                        }
                    log.write(json.dumps(entry) + "\n")
                    # Never shorten the next action interval after a late tick.
                    deadline = now + period
                except Exception as error:
                    timeline.stop(repr(error))
                    print(f"RTC controller stopped: {error}", flush=True)
                    break
        if sensors.rospy.is_shutdown() and not timeline.status()["stopped"]:
            timeline.stop("ROS shutdown")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, value, content_type="application/json"):
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                if self.path == "/status":
                    self.reply({**timeline.status(), "execute": args.execute})
                    return
                if self.path != "/observation":
                    self.send_error(404)
                    return
                with timeline.lock:
                    if latest["sample"] is None or time.monotonic() - latest["time"] > 0.5:
                        raise RuntimeError("Waiting for fresh synchronized cameras and joint feedback")
                    images, state, stamps = latest["sample"]
                    status = timeline.status()
                    previous, overlap = timeline.prefix()
                    values = {
                        "state": state.copy(),
                        "stamps": stamps.copy(),
                        "step": status["step"],
                        "revision": status["revision"],
                        "previous_actions": previous,
                        "overlap": overlap,
                        "sensor_age_s": time.monotonic() - latest["time"],
                        "cam_high": images[0],
                        "cam_left_wrist": images[1],
                        "cam_right_wrist": images[2],
                    }
                buffer = io.BytesIO()
                np.savez(buffer, **values)
                self.reply(buffer.getvalue(), "application/octet-stream")
            except Exception as error:
                self.send_error(503, str(error))

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 100000:
                    raise ValueError("Invalid request size")
                value = json.loads(self.rfile.read(size))
                if self.path == "/configure":
                    timeline.configure(int(value["steps"]))
                    self.reply(timeline.status())
                elif self.path == "/plan":
                    if args.execute:
                        sensors.check_control_ownership()
                    self.reply(timeline.install(int(value["start_step"]), int(value["revision"]), value["actions"]))
                elif self.path == "/stop":
                    timeline.stop()
                    self.reply(timeline.status())
                else:
                    self.send_error(404)
            except Exception as error:
                self.send_error(503, str(error))

        def log_message(self, *args):
            pass

    # Bind first: a port conflict must fail before a controller can run.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    collector = threading.Thread(target=collect, daemon=True)
    controller = threading.Thread(target=control, daemon=True)
    collector.start()
    controller.start()
    try:
        # Socket/listener readiness is not sensor readiness. Let ROS subscribers
        # collect a valid synchronized sample before the shell starts the client.
        print("RTC bridge waiting for fresh synchronized observations...", flush=True)
        deadline = time.monotonic() + 15.0
        while True:
            with timeline.lock:
                ready = latest["sample"] is not None and time.monotonic() - latest["time"] < 0.5
                sensor_error = latest["error"]
            if ready:
                break
            if time.monotonic() >= deadline or sensors.rospy.is_shutdown():
                raise RuntimeError(f"RTC sensors not ready after startup wait: {sensor_error}")
            halt.wait(0.02)
        print(f"RTC bridge ready on 127.0.0.1:{args.port}; execute={args.execute}", flush=True)
        server.serve_forever(poll_interval=0.1)
    finally:
        timeline.stop()
        halt.set()
        server.server_close()
        controller.join(timeout=2)
        collector.join(timeout=1)
        sensors.rospy.signal_shutdown("RTC bridge stopped")
        (args.output / "bridge_result.json").write_text(
            json.dumps(
                {
                    **timeline.status(),
                    "execute": args.execute,
                    "target_hz": 30,
                    "note": "Stopping publishing leaves the existing arm driver holding its last target.",
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
