"""Selected Grounding-TTA operations on tensors from a single image–query pair."""

from typing import Literal

import torch
from torch import Tensor


K = 10  # Paired stochastic samples per image–query pair.


def intra_token_masking(
    tokens: Tensor,
    scores: Tensor,
    branch: Literal["C2I", "I2C"],
    *,
    tau: float = 0.01,
    r: float = 0.65,
    sigma: float = 0.01,
) -> Tensor:
    """One layer of hierarchical intra-token masking.

    tokens [N, d] contains visual and text tokens. scores [N] contains the
    localization attention averaged over heads at the current layer.
    """
    if branch == "C2I":
        selected = scores > tau
    elif branch == "I2C":
        selected = scores <= tau
    else:
        raise ValueError("Expected C2I or I2C")

    masked = selected[:, None] & (torch.rand_like(tokens) < r)
    return torch.where(masked, sigma * torch.randn_like(tokens), tokens)


@torch.no_grad()
def internal_state_divergence(c2i: Tensor, i2c: Tensor) -> Tensor:
    """Compute D from K paired localization representations of shape [K, d]."""
    if c2i.ndim != 2 or c2i.shape != i2c.shape or c2i.shape[0] != K:
        raise ValueError(f"Both branches must have shape [{K}, d]")

    # Each row of E.T pairs the two branches at the same sampling index.
    joint = torch.cat((c2i, i2c), dim=1).float()
    centered = joint - joint.mean(dim=1, keepdim=True)
    covariance = centered @ centered.T / (joint.shape[1] - 1)
    # log10 det(C + epsilon I) / K, computed from the eigenvalues of C.
    return (torch.linalg.eigvalsh(covariance) + 1e-3).log10().mean()


@torch.no_grad()
def adaptive_weights(divergence: Tensor, gamma: Tensor) -> tuple[Tensor, Tensor]:
    """Compare D to its supplied exponential moving average gamma."""
    w_i2c = (0.5 + (divergence - gamma)).clamp(0, 1)
    w_c2i = 1 - w_i2c
    return w_c2i, w_i2c


def bi_contextual_loss(
    loss_c2i: Tensor, loss_i2c: Tensor, divergence: Tensor, gamma: Tensor
) -> Tensor:
    """Combine the two precomputed self-consistency losses."""
    w_c2i, w_i2c = adaptive_weights(divergence, gamma)
    return w_c2i * loss_c2i + w_i2c * loss_i2c
