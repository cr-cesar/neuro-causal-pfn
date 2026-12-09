"""The y-aware contrastive loss (Dufumier et al., 2021), on a continuous
label vector.

For 2B views with unit-length codes z and standardised labels y (each view
carries its patient's labels), with s_ik = z_i . z_k and the kernel
w_ik = exp(-||y_i - y_k||^2 / (2 sigma^2)):

  L = -(1 / 2B) sum_i sum_{k != i} [ w_ik / sum_{j != i} w_ij ]
          * log( exp(s_ik / tau) / sum_{t != i} exp(s_it / tau) )

Two views of the same patient have equal labels, so they get the largest
weight; patients with similar NIHSS and age are pulled together in proportion
to the kernel. With sigma -> 0 only views with identical labels count, which
is the supervised contrastive loss (Khosla et al., 2020) for equal labels.
"""
import torch
import torch.nn.functional as F


def rbf_weights(y: torch.Tensor, sigma: float) -> torch.Tensor:
    """[N, N] RBF kernel on the label vectors ``y`` [N, k] (diagonal kept)."""
    d2 = torch.cdist(y.float(), y.float()).pow(2)
    return torch.exp(-d2 / (2.0 * float(sigma) ** 2))


def yaware_loss(z: torch.Tensor, y: torch.Tensor, sigma: float = 1.0, tau: float = 0.1) -> torch.Tensor:
    """``z`` [N, d] codes (normalised here), ``y`` [N, k] standardised labels."""
    n = z.shape[0]
    if n < 2:
        raise ValueError("the y-aware loss needs at least two views")
    z = F.normalize(z.float(), dim=1)
    if y.dim() == 1:
        y = y[:, None]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = (z @ z.t()) / tau
    logits = logits.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    w = rbf_weights(y, sigma).masked_fill(eye, 0.0)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return -(w * log_prob.masked_fill(eye, 0.0)).sum(dim=1).mean()
