# This suite uses the unittest runner and unittest assertions.
# ruff: noqa: PT009, PT027
"""CPU-only RTC regression checks; fake sensors, no ROS connection or robot IO."""

import io
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
import numpy as np
from rtc_math import guided_velocity
from rtc_math import prefix_weights
from rtc_queue import ActionTimeline


def plan(base=0):
    actions = np.zeros((32, 14), dtype=np.float32)
    actions[:, 0] = base + np.arange(32)
    return actions


class TimelineTests(unittest.TestCase):
    def test_late_plan_discards_consumed_prefix(self):
        queue = ActionTimeline()
        queue.install(0, 0, plan())
        for _ in range(16):
            queue.next_action()
        previous, overlap = queue.prefix()
        self.assertEqual(overlap, 16)
        np.testing.assert_equal(previous[:16, 0], np.arange(16, 32))
        # Simulate four controller steps passing during inference.
        for _ in range(4):
            queue.next_action()
        status = queue.install(16, 1, plan(100))
        self.assertEqual(status["discarded_steps"], 4)
        index, target = queue.next_action()
        self.assertEqual(index, 20)
        self.assertEqual(target[0], 104)

    def test_underrun_stops_instead_of_replaying(self):
        queue = ActionTimeline()
        queue.install(0, 0, plan())
        for _ in range(32):
            self.assertIsNotNone(queue.next_action())
        self.assertIsNone(queue.next_action())
        self.assertIn("underrun", queue.status()["error"])

    def test_limit_and_stale_revision(self):
        queue = ActionTimeline()
        queue.configure(3)
        queue.install(0, 0, plan())
        with self.assertRaises(ValueError):
            queue.install(0, 0, plan())
        for _ in range(3):
            queue.next_action()
        self.assertIsNone(queue.next_action())
        self.assertTrue(queue.stopped)
        self.assertIsNone(queue.error)

    def test_invalid_or_expired_plan(self):
        queue = ActionTimeline()
        with self.assertRaises(ValueError):
            queue.install(1, 0, plan())
        with self.assertRaises(ValueError):
            queue.install(0, 0, np.full((32, 14), np.nan))
        queue.install(0, 0, plan())
        for _ in range(32):
            queue.next_action()
        with self.assertRaises(ValueError):
            queue.install(0, 1, plan())

    def test_native_gripper_clipping(self):
        queue = ActionTimeline()
        actions = plan()
        actions[:, 6] = -1
        actions[:, 13] = 1
        queue.install(0, 0, actions)
        np.testing.assert_allclose(queue.next_action()[1][[6, 13]], [0, 0.08])


class GuidanceTests(unittest.TestCase):
    def test_exp_mask_and_empty_overlap(self):
        weights = np.asarray(prefix_weights(2, 6, 10))
        np.testing.assert_allclose(weights[:2], 1)
        self.assertTrue(np.all(np.diff(weights) <= 0))
        np.testing.assert_equal(weights[6:], 0)
        np.testing.assert_equal(prefix_weights(0, 0, 32), np.zeros(32))

    def test_vjp_and_decreasing_time_sign(self):
        x = jnp.ones((1, 4, 2))
        previous = jnp.ones_like(x) * 3
        weights = jnp.ones_like(x)

        # v=.2*x; denoiser=(1-.2*t)*x; Jacobian=(1-.2*t)*I.
        def velocity(a, t):
            return 0.2 * a

        actual = guided_velocity(velocity, x, 0.5, previous, weights, 5.0)
        expected = 0.2 * x - 2.0 * (previous - 0.9 * x) * 0.9
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        # Negative dt must move x TOWARDS the prefix, not away from it.
        self.assertTrue(np.all(np.asarray(x - 0.1 * actual) > np.asarray(x)))

    def test_initial_time_finite_and_zero_weight_is_baseline(self):
        x = jnp.ones((1, 4, 2))

        def velocity(a, t):
            return 0.2 * a

        guided = guided_velocity(velocity, x, 1.0, x * 3, jnp.ones_like(x), 5.0)
        self.assertTrue(np.isfinite(guided).all())
        unchanged = guided_velocity(velocity, x, 0.5, x * 3, jnp.zeros_like(x), 5.0)
        np.testing.assert_allclose(unchanged, 0.2 * x)

    def test_padding_is_not_guided(self):
        x = jnp.ones((1, 32, 32))
        weights = prefix_weights(4, 16, 32)[None, :, None] * (jnp.arange(32) < 14)[None, None, :]
        actual = guided_velocity(lambda a, t: a * 0.2, x, 0.5, x * 3, weights, 5.0)
        np.testing.assert_allclose(np.asarray(actual)[:, :, 14:], 0.2)

    def test_jit_dynamic_delay_and_overlap(self):
        fn = jax.jit(lambda d, o: prefix_weights(d, o, 32))
        np.testing.assert_equal(fn(jnp.int32(0), jnp.int32(0)), np.zeros(32))
        self.assertEqual(float(fn(jnp.int32(5), jnp.int32(16))[4]), 1.0)


class BridgeTests(unittest.TestCase):
    def test_http_controller_continues_during_delayed_inference(self):
        # Actual ros_rtc HTTP/controller implementation, injected fake sensor
        # module. Neither rospy nor ACT's autonomous module is imported.
        fake = r"""
import json, sys, time, types
from pathlib import Path
import numpy as np
class FakeRos:
    stopped = False
    def is_shutdown(self): return self.stopped
    def signal_shutdown(self, reason): self.stopped = True
class Sensors:
    def __init__(self, **kwargs): self.rospy = FakeRos(); self.first = True
    def enable_publishing(self): pass
    def check_control_ownership(self): pass
    def snapshot(self, **kwargs):
        time.sleep(.4 if self.first else .005)
        self.first = False
        return [np.zeros((480,640,3), np.uint8)]*3, np.zeros(14), np.ones(5)*time.time()
    def publish(self, q):
        with (Path(sys.argv[sys.argv.index('--output')+1])/'fake_published.jsonl').open('a') as f:
            f.write(json.dumps(q.tolist())+'\n')
sys.modules['ros_sensors'] = types.SimpleNamespace(LiveSensors=Sensors)
import ros_rtc
ros_rtc.main()
"""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def get(path):
            return urllib.request.urlopen(base + path, timeout=2)

        def post(path, value):
            request = urllib.request.Request(base + path, data=json.dumps(value).encode())
            with urllib.request.urlopen(request, timeout=2) as response:
                return json.load(response)

        with tempfile.TemporaryDirectory(prefix="piper_rtc_test_") as temp:
            process = subprocess.Popen(
                [sys.executable, "-B", "-c", fake, "--port", str(port), "--output", temp, "--execute"],
                cwd=Path(__file__).parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            try:
                deadline = time.monotonic() + 8
                startup = b""
                while b"RTC bridge ready" not in startup:
                    if time.monotonic() > deadline or process.poll() is not None:
                        raise RuntimeError("Fake bridge did not become sensor-ready: " + startup.decode())
                    readable, _, _ = select.select([process.stdout], [], [], 0.1)
                    if readable:
                        startup += os.read(process.stdout.fileno(), 4096)
                # Exactly one initial observation request, like the deployment
                # client: no retry may hide a false readiness announcement.
                with get("/observation") as response:
                    first = np.load(io.BytesIO(response.read()), allow_pickle=False)
                self.assertEqual(int(first["step"]), 0)
                post("/configure", {"steps": 12})
                post("/plan", {"start_step": 0, "revision": 0, "actions": plan().tolist()})
                time.sleep(0.08)
                with (
                    get("/observation") as response,
                    np.load(io.BytesIO(response.read()), allow_pickle=False) as data,
                ):
                    step, revision = int(data["step"]), int(data["revision"])
                time.sleep(0.10)  # Inference delay; HTTP server/control must keep going.
                installed = post("/plan", {"start_step": step, "revision": revision, "actions": plan(100).tolist()})
                self.assertGreaterEqual(installed["discarded_steps"], 2)
                deadline = time.monotonic() + 3
                while True:
                    with get("/status") as response:
                        status = json.load(response)
                    if status["stopped"]:
                        break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                self.assertEqual(status["step"], 12)
                self.assertIsNone(status["error"])
            finally:
                process.terminate()
                output, _ = process.communicate(timeout=5)
                if process.returncode != 0:
                    self.fail(output.decode())
            lines = [json.loads(line) for line in (Path(temp) / "control.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in lines], list(range(12)))
            for entry in lines:
                expected = entry["step"] if entry["revision"] == 1 else 100 + entry["step"] - step
                self.assertEqual(entry["target"][0], expected)
            published = (Path(temp) / "fake_published.jsonl").read_text().splitlines()
            self.assertEqual(len(published), 12)
            self.assertTrue((Path(temp) / "bridge_result.json").is_file())


class SamplerTests(unittest.TestCase):
    def test_sampler_matches_openpi_without_guidance_and_guides_with_prefix(self):
        self._check_sampler(bfloat_head=False)

    def test_bfloat16_action_head_with_float32_guidance(self):
        self._check_sampler(bfloat_head=True)

    def _check_sampler(self, *, bfloat_head):
        import flax.nnx as nnx
        from rtc_policy import RTCSampler

        from openpi.models import model as model_lib
        from openpi.models.pi0 import Pi0
        from openpi.shared import nnx_utils

        class LLM(nnx.Module):
            def __call__(self, inputs, **kwargs):
                prefix, suffix = inputs
                return (prefix, None if suffix is None else suffix * 0.2), None

        class VLM(nnx.Module):
            def __init__(self):
                self.llm = LLM()

        class TinyModel(nnx.Module):
            def __init__(self):
                self.action_horizon, self.action_dim = 32, 32
                self.PaliGemma = VLM()

            def embed_prefix(self, obs):
                return jnp.zeros((1, 1, 32)), jnp.ones((1, 1), bool), jnp.zeros((1,), bool)

            def embed_suffix(self, obs, actions, time):
                return actions, jnp.ones((1, 32), bool), jnp.zeros((32,), bool), None

            def action_out_proj(self, suffix):
                # Real restored checkpoints use a bfloat16 action head, unlike
                # the original float32-only test double.
                return suffix.astype(jnp.bfloat16) if bfloat_head else suffix

        images = {c: jnp.zeros((1, 224, 224, 3)) for c in model_lib.IMAGE_KEYS}
        obs = model_lib.Observation(
            images=images, image_masks={c: jnp.ones((1,), bool) for c in images}, state=jnp.zeros((1, 32))
        )
        model = TinyModel()
        noise = jnp.ones((1, 32, 32))
        original = Pi0.sample_actions(model, jax.random.key(0), obs, noise=noise)
        sample = nnx_utils.module_jit(RTCSampler(model).sample)
        empty = sample(jax.random.key(0), obs, noise * 3, jnp.int32(0), jnp.int32(0), noise=noise)
        self.assertEqual(empty.dtype, jnp.float32)
        self.assertTrue(np.isfinite(empty).all())
        np.testing.assert_allclose(original, empty, rtol=0.005 if bfloat_head else 1e-6)
        guided = sample(jax.random.key(0), obs, noise * 3, jnp.int32(4), jnp.int32(16), noise=noise)
        self.assertEqual(guided.dtype, jnp.float32)
        self.assertTrue(np.isfinite(guided).all())
        self.assertGreater(float(guided[0, 0, 0]), float(empty[0, 0, 0]))
        np.testing.assert_allclose(np.asarray(guided)[:, :, 14:], np.asarray(empty)[:, :, 14:], rtol=1e-6)

    def test_native_prefix_quantile_normalization_roundtrip(self):
        from openpi import transforms
        from openpi.policies.aloha_policy import AlohaInputs
        from openpi.policies.aloha_policy import AlohaOutputs
        from openpi.shared.normalize import NormStats

        lower = np.linspace(-2, 0, 14)
        upper = lower + 3
        stats = {
            "state": NormStats(mean=np.zeros(14), std=np.ones(14), q01=lower, q99=upper),
            "actions": NormStats(mean=np.zeros(14), std=np.ones(14), q01=lower, q99=upper),
        }
        actions = np.broadcast_to(lower + 0.75, (32, 14)).copy()
        raw = {
            "images": {"cam_high": np.zeros((3, 224, 224), np.uint8)},
            "state": lower + 0.75,
            "actions": actions.copy(),
        }
        encode = transforms.compose(
            [
                AlohaInputs(adapt_to_pi=False),
                transforms.Normalize(stats, use_quantiles=True),
                transforms.PadStatesAndActions(32),
            ]
        )
        inputs = encode(raw)
        self.assertEqual(inputs["actions"].shape, (32, 32))
        np.testing.assert_allclose(inputs["actions"][:, :14], -0.5, atol=1e-6)
        np.testing.assert_equal(inputs["actions"][:, 14:], 0)
        decode = transforms.compose(
            [transforms.Unnormalize(stats, use_quantiles=True), AlohaOutputs(adapt_to_pi=False)]
        )
        result = decode({"state": inputs["state"], "actions": inputs["actions"]})["actions"]
        np.testing.assert_allclose(result, actions, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
