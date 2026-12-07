"""Synchronous Piper deployment: observations -> official policy -> ROS targets."""

import argparse
import io
import json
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
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--steps", type=int, default=0, help="0 runs until Ctrl+C")
    parser.add_argument("--chunk-steps", type=int, default=16)
    parser.add_argument("--prompt", default=TASK)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bridge-port", type=int, default=8766)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 0 or not 1 <= args.chunk_steps <= 32 or not args.prompt.strip():
        parser.error("Expected steps>=0, chunk-steps 1..32 and a nonempty prompt")
    client = WebsocketClientPolicy("127.0.0.1", args.port)
    metadata = client.get_server_metadata()
    if metadata.get("rtc"):
        raise RuntimeError("Start the ordinary serve_policy.py service for synchronous inference")
    args.output.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.bridge_port}"
    completed, error, began = 0, None, time.monotonic()
    print(f"Piper synchronous execution: predicts 32, executes {args.chunk_steps}; records {args.output}", flush=True)
    try:
        while args.steps == 0 or completed < args.steps:
            with urllib.request.urlopen(base + "/observation", timeout=10) as response:
                payload = response.read()
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                state = data["state"].copy()
                images = {c: resize_with_pad(data[c], 224, 224).transpose(2, 0, 1) for c in CAMERAS}

            # The trained model predicts 32 points. Replan after the selected prefix.
            observation = {"images": images, "state": state, "prompt": args.prompt}
            actions = np.asarray(client.infer(observation)["actions"])
            if actions.shape != (32, 14) or not np.isfinite(actions).all():
                raise ValueError("Expected finite 32x14 Piper actions")
            count = args.chunk_steps if args.steps == 0 else min(args.chunk_steps, args.steps - completed)
            commanded = actions[:count].copy()
            commanded[:, [6, 13]] = np.clip(commanded[:, [6, 13]], 0, 0.08)

            np.savez_compressed(
                args.output / f"chunk_{completed:06d}.npz",
                state=state,
                predicted=actions,
                commanded=commanded,
                **images,
            )
            request = urllib.request.Request(
                base + "/actions",
                data=json.dumps(commanded.tolist()).encode(),
                headers={"Content-Type": "application/json"},
            )
            # The ROS bridge publishes each point at 30 Hz before acknowledging.
            with urllib.request.urlopen(request, timeout=10) as response:
                response.read()
            completed += count
            print(f"Published {completed} action points", flush=True)
    except KeyboardInterrupt:
        print("Stopped by Ctrl+C", flush=True)
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        result = {
            "completed_steps": completed,
            "requested_steps": args.steps,
            "chunk_steps": args.chunk_steps,
            "task": args.prompt,
            "server_metadata": metadata,
            "error": error,
            "elapsed_seconds": time.monotonic() - began,
        }
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Records:", args.output, flush=True)


if __name__ == "__main__":
    main()
