"""Partial re-noising and frozen-flow refinement of diffusion actions."""

import torch


@torch.no_grad()
def refine_actions(
    policy,
    context,
    initial_actions,
    noise_level=0.35,
    n_steps=10,
    generator=None,
    noise=None,
):
    """
    Args:
        context:
            Normalized policy latent context, [B, C, D].
        initial_actions:
            Normalized diffusion actions, [B, H, A].
        noise_level:
            Flow time at which the proposal is re-noised.
            0 returns the original proposal.
            1 discards the proposal and starts from pure noise.

    Returns:
        Refined normalized actions, [B, H, A].

    Supports the policy's lag=0 full-sequence flow schedule.
    """

    if not 0 <= noise_level <= 1:
        raise ValueError("noise_level must be in [0, 1]")

    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    if context.ndim != 3 or initial_actions.ndim != 3:
        raise ValueError("Expected context [B,C,D], actions [B,H,A]")

    if len(context) != len(initial_actions):
        raise ValueError("Batch sizes must match")

    if noise_level == 0:
        return initial_actions.clone()

    if noise is None:
        noise = torch.randn(
            initial_actions.shape,
            device=initial_actions.device,
            dtype=initial_actions.dtype,
            generator=generator,
        )

    # Interpolate from the original action proposal toward noise.
    x = (
        (1.0 - noise_level) * initial_actions
        + noise_level * noise
    )

    batch, horizon, _ = x.shape

    # Integrate the frozen flow from noise_level back to t=0.
    for step in range(n_steps):
        t_now = noise_level * (1.0 - step / n_steps)
        t_next = noise_level * (1.0 - (step + 1) / n_steps)

        t = torch.full(
            (batch, horizon),
            t_now,
            device=x.device,
            dtype=torch.float32,
        )

        velocity = policy(context, x, t).float()

        x = x + (t_next - t_now) * velocity

    return x
