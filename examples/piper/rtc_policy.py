# RTC extends the pinned OpenPI policy internals for guided sampling.
# ruff: noqa: SLF001
"""JAX RTC adapter for this checkout's absolute-action Piper pi0.5 checkpoint.

The trained model, tokenizer, normalization and native Piper output transforms
come from create_trained_policy. No base openpi model code is patched.
"""

import time

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client.base_policy import BasePolicy
from rtc_math import guided_velocity
from rtc_math import prefix_weights

from openpi.models import model as model_lib
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils


class RTCSampler(nnx.Module):
    def __init__(self, model):
        self.model = model

    def sample(self, rng, observation, previous, delay, overlap, *, num_steps=10, max_guidance=5.0, noise=None):
        model = self.model
        observation = model_lib.preprocess_observation(None, observation, train=False)
        batch = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch, model.action_horizon, model.action_dim))
        tokens, mask, ar_mask = model.embed_prefix(observation)
        _, cache = model.PaliGemma.llm(
            [tokens, None], mask=make_attn_mask(mask, ar_mask), positions=jnp.cumsum(mask, axis=1) - 1
        )

        def velocity(actions, time):
            suffix, suffix_mask, suffix_ar, cond = model.embed_suffix(
                observation, actions, jnp.broadcast_to(time, batch)
            )
            attention = jnp.concatenate(
                [
                    einops.repeat(mask, "b p -> b s p", s=suffix.shape[1]),
                    make_attn_mask(suffix_mask, suffix_ar),
                ],
                axis=-1,
            )
            positions = jnp.sum(mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = model.PaliGemma.llm(
                [None, suffix],
                mask=attention,
                positions=positions,
                kv_cache=cache,
                adarms_cond=[None, cond],
            )
            # Restored model heads emit bfloat16, while the noise/action carry
            # and RTC VJP correction are float32. Promote only this small
            # velocity tensor so both lax.cond branches have the same dtype;
            # the model weights and backbone computation stay bfloat16.
            return model.action_out_proj(suffix_out[:, -model.action_horizon :]).astype(actions.dtype)

        temporal = prefix_weights(delay, overlap, model.action_horizon)
        dimensions = (jnp.arange(model.action_dim) < 14).astype(jnp.float32)
        weights = temporal[None, :, None] * dimensions[None, None, :]
        dt = -1.0 / num_steps

        def step(carry):
            actions, time = carry
            v = jax.lax.cond(
                overlap > 0,
                lambda: guided_velocity(velocity, actions, time, previous, weights, max_guidance),
                lambda: velocity(actions, time),
            )
            return actions + dt * v, time + dt

        actions, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
        return actions


class RTCPolicy(BasePolicy):
    def __init__(self, base, *, num_steps=10, max_guidance=5.0):
        if base._is_pytorch_model or not base._model.pi05:
            raise ValueError("This adapter supports the JAX pi0.5 Piper model only")
        if base.metadata.get("action_space") != "absolute_native_piper":
            raise ValueError("RTC action normalization has only been verified for absolute native Piper actions")
        self.base = base
        self.horizon = base._model.action_horizon
        self.num_steps = num_steps
        self.max_guidance = max_guidance
        self.sampler = RTCSampler(base._model)
        self.sample = nnx_utils.module_jit(self.sampler.sample)
        self.rng = jax.random.key(0)
        self._metadata = {
            **base.metadata,
            "rtc": True,
            "rtc_algorithm": "inference_time_vjp_exp",
            "action_horizon": self.horizon,
            "num_denoising_steps": num_steps,
            "max_guidance_weight": max_guidance,
            "native_action_dim": 14,
        }

    @property
    def metadata(self):
        return self._metadata

    def infer(self, obs):
        obs = dict(obs)
        rtc = obs.pop("rtc", {})
        previous = np.asarray(rtc.get("previous_actions", np.zeros((self.horizon, 14))), dtype=np.float32)
        overlap = int(rtc.get("overlap", 0))
        delay = int(rtc.get("inference_delay", 0))
        if previous.shape != (self.horizon, 14) or not np.isfinite(previous).all():
            raise ValueError("RTC prefix must be a finite horizon x 14 array in native Piper units")
        if not 0 <= delay <= overlap <= self.horizon:
            raise ValueError("Expected 0 <= inference_delay <= overlap <= prediction horizon")
        # Run the SAME input pipeline on prefix actions, including normalization
        # and padding; do not guide the model with raw radians/metres directly.
        obs["actions"] = previous.copy()
        inputs = self.base._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
        previous_normalized = inputs.pop("actions")
        self.rng, key = jax.random.split(self.rng)
        began = time.monotonic()
        actions = self.sample(
            key,
            model_lib.Observation.from_dict(inputs),
            previous_normalized,
            jnp.asarray(delay, dtype=jnp.int32),
            jnp.asarray(overlap, dtype=jnp.int32),
            num_steps=self.num_steps,
            max_guidance=self.max_guidance,
        )
        # np.asarray synchronizes the JAX dispatch before timing ends.
        actions = np.asarray(actions[0])
        result = self.base._output_transform({"state": np.asarray(inputs["state"][0]), "actions": actions})
        if result["actions"].shape != (self.horizon, 14) or not np.isfinite(result["actions"]).all():
            raise ValueError("RTC sampler returned invalid actions")
        result["policy_timing"] = {"infer_ms": (time.monotonic() - began) * 1000}
        return result
