"""Load the existing checkpoint and serve the separate inference-time RTC policy."""

import argparse
import logging
from pathlib import Path
import time

import numpy as np
from rtc_data import recorded_observation
from rtc_policy import RTCPolicy

from openpi.policies.policy_config import create_trained_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.config import get_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--warmup-dataset", help="Local LeRobot dataset root; defaults to the sibling dataset repository"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--max-guidance", type=float, default=5.0)
    args = parser.parse_args()
    if args.num_steps < 1 or not np.isfinite(args.max_guidance) or args.max_guidance <= 0:
        parser.error("num-steps and max-guidance must be positive")
    if not Path(args.checkpoint, "params").is_dir():
        parser.error("Checkpoint params directory is missing: " + args.checkpoint)
    config = get_config("pi05_piper_gluestick_lora")
    policy = RTCPolicy(
        create_trained_policy(config, args.checkpoint), num_steps=args.num_steps, max_guidance=args.max_guidance
    )
    policy.metadata["checkpoint"] = str(Path(args.checkpoint).resolve())
    # Compile both initial and guided inference BEFORE the control client can
    # connect, so compilation never happens halfway through robot motion.
    observation = recorded_observation(args.warmup_dataset)
    began = time.monotonic()
    print("RTC warm-up (recorded frame only; no ROS or robot publishing)...", flush=True)
    initial = policy.infer(observation)["actions"]
    guided_obs = {
        **observation,
        "rtc": {
            "previous_actions": initial,
            "overlap": 16,
            "inference_delay": 4,
        },
    }
    policy.infer(guided_obs)
    result = policy.infer(guided_obs)
    print(
        f"RTC READY: H={policy.horizon}, denoising={args.num_steps}, "
        f"warm-up={time.monotonic() - began:.1f}s, last guided call={result['policy_timing']['infer_ms']:.1f}ms",
        flush=True,
    )
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
