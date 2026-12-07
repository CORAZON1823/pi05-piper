"""RTC inference loop. The ROS-side timeline keeps executing during model calls."""

import argparse
from collections import deque
import io
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from openpi_client.image_tools import resize_with_pad
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from rtc_data import CAMERAS
from rtc_data import TASK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Must match the ROS bridge's mode")
    parser.add_argument("--steps", type=int, default=0, help="0: continue until Ctrl+C")
    parser.add_argument("--min-execute-steps", type=int, default=16)
    parser.add_argument("--prompt", default=TASK)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bridge-port", type=int, default=8768)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 0 or not 1 <= args.min_execute_steps < 32 or not args.prompt.strip():
        parser.error("Expected steps>=0, 1<=min-execute-steps<32 and a nonempty prompt")
    base = f"http://127.0.0.1:{args.bridge_port}"

    def get_status():
        with urllib.request.urlopen(base + "/status", timeout=3) as response:
            return json.load(response)

    def post(path, value):
        request = urllib.request.Request(
            base + path, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)

    client = WebsocketClientPolicy("127.0.0.1", args.port)
    metadata = client.get_server_metadata()
    if metadata.get("rtc_algorithm") != "inference_time_vjp_exp" or metadata.get("action_horizon") != 32:
        raise RuntimeError("Start examples/piper/serve_rtc.py with H=32 first; this is not an RTC server")
    status = get_status()
    if status["execute"] != args.execute:
        raise RuntimeError("Client/bridge execute modes differ")
    post("/configure", {"steps": args.steps})
    args.output.mkdir(parents=True, exist_ok=True)
    delays = deque(maxlen=10)
    next_replan = 0
    chunks = 0
    failure = None
    began = time.monotonic()
    mode = "EXECUTE" if args.execute else "DRY RUN (no publishing)"
    print(
        f"RTC {mode}: H=32, min execution={args.min_execute_steps}, "
        f"nominal control=30Hz, steps={args.steps or 'continuous'}",
        flush=True,
    )
    print(f"Task: {args.prompt}\nRecords: {args.output}", flush=True)
    try:
        while True:
            status = get_status()
            if status["error"]:
                raise RuntimeError(status["error"])
            if status["stopped"]:
                break
            if status["step"] < next_replan:
                time.sleep(0.005)
                continue
            request_began = time.monotonic()
            with urllib.request.urlopen(base + "/observation", timeout=3) as response:
                data = response.read()
            with np.load(io.BytesIO(data), allow_pickle=False) as file:
                sample = {k: file[k].copy() for k in file.files}
            step, revision, overlap = int(sample["step"]), int(sample["revision"]), int(sample["overlap"])
            # Includes HTTP/image processing, model and plan upload, not just GPU
            # time. A one-step guard covers phase relative to the 30 Hz tick.
            estimate = max(delays, default=0)
            if overlap and estimate > overlap:
                raise RuntimeError(
                    f"Measured delay {estimate} exceeds remaining overlap {overlap}; shorten min-execute-steps"
                )
            images = {c: resize_with_pad(sample[c], 224, 224).transpose(2, 0, 1) for c in CAMERAS}
            result = client.infer(
                {
                    "images": images,
                    "state": sample["state"],
                    "prompt": args.prompt,
                    "rtc": {
                        "previous_actions": sample["previous_actions"],
                        "overlap": overlap,
                        "inference_delay": estimate if overlap else 0,
                    },
                }
            )
            actions = np.asarray(result["actions"])
            if actions.shape != (32, 14) or not np.isfinite(actions).all():
                raise ValueError("Invalid RTC actions")
            actions = actions.copy()
            actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0, 0.08)
            # Submit before compression/disk writes; discard actions whose slots
            # were already consumed while inference was running.
            status = get_status()
            if status["stopped"]:
                if status["error"]:
                    raise RuntimeError(status["error"])
                break
            installed = post("/plan", {"start_step": step, "revision": revision, "actions": actions.tolist()})
            seconds = time.monotonic() - request_began
            observed = int(installed["discarded_steps"])
            delays.append(max(observed + 1, math.ceil(seconds * 30) + 1))
            next_replan = step + args.min_execute_steps
            np.savez_compressed(
                args.output / f"chunk_{chunks:06d}.npz",
                state=sample["state"],
                stamps=sample["stamps"],
                predicted=actions,
                previous_actions=sample["previous_actions"],
                observation_step=step,
                overlap=overlap,
                estimated_delay=estimate,
                actual_delay=observed,
                **images,
            )
            entry = {
                "chunk": chunks,
                "observation_step": step,
                "overlap": overlap,
                "estimated_delay_steps": estimate,
                "discarded_steps": observed,
                "cycle_seconds": seconds,
                "policy_timing": result.get("policy_timing"),
                "installed": installed,
            }
            with (args.output / "chunks.jsonl").open("a") as log:
                log.write(json.dumps(entry) + "\n")
            print(
                f"chunk={chunks} obs_step={step} overlap={overlap} delay={observed} "
                f"(estimate={estimate}) request={seconds:.3f}s",
                flush=True,
            )
            chunks += 1
    except KeyboardInterrupt:
        print("Ctrl+C: stopping the RTC queue.", flush=True)
    except BaseException as error:
        failure = repr(error)
        raise
    finally:
        try:
            status = post("/stop", {})
        except Exception as error:
            status = {"status_read_error": repr(error)}
        (args.output / "result.json").write_text(
            json.dumps(
                {
                    "execute": args.execute,
                    "prompt": args.prompt,
                    "server_metadata": metadata,
                    "requested_steps": args.steps,
                    "min_execute_steps": args.min_execute_steps,
                    "elapsed_seconds": time.monotonic() - began,
                    "chunks": chunks,
                    "error": failure,
                    "final_status": status,
                    "note": "No automatic task-success assessment; 30Hz is a scheduling target.",
                },
                indent=2,
            )
            + "\n"
        )
        print(f"RTC records: {args.output}", flush=True)


if __name__ == "__main__":
    main()
