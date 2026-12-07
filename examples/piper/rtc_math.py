"""Inference-time RTC equations, expressed in openpi's noise-to-data time convention.

Reference: arXiv:2506.07339v2, equations 2--5 and Algorithm 1;
Physical-Intelligence/real-time-chunking-kinetix/src/model.py:realtime_action.
openpi uses t=1 for noise, t=0 for data (the paper uses tau=1-t).
"""

import jax
import jax.numpy as jnp


def prefix_weights(delay, overlap, horizon):
    """Unit weights before delay, exponential taper to overlap, then zero."""
    start = jnp.minimum(delay, overlap)
    i = jnp.arange(horizon)
    ramp = jnp.clip((overlap - i) / (overlap - start + 1), 0.0, 1.0)
    weights = ramp * jnp.expm1(ramp) / jnp.expm1(1.0)
    return jnp.where(i >= overlap, 0.0, jnp.where(i < start, 1.0, weights))


def guided_velocity(velocity_fn, x, time, previous, weights, max_guidance):
    """VJP of the denoised estimate; gradients are with respect to actions only.

    The correction has a MINUS sign because integration runs from time 1 to 0.
    weights broadcasts over batch and action dimensions. Unused padded action
    dimensions must have zero weight; these are not robot commands.
    """

    def denoiser(actions):
        velocity = velocity_fn(actions, time)
        return actions - time * velocity, velocity

    clean, pullback, velocity = jax.vjp(denoiser, x, has_aux=True)
    correction = pullback((previous - clean) * weights)[0]
    # Equivalent to (1-tau)/tau * inv_r2 in the reference. This expression
    # avoids inf*0 at the first denoising step (time=1).
    denominator = jnp.maximum(time * (1.0 - time), 1e-8)
    scale = jnp.minimum(max_guidance, (time**2 + (1.0 - time) ** 2) / denominator)
    return velocity - scale * correction
