"""Med-EDL losses.

Reference implementation of the hierarchical evidence regularization
(Section 4.4):

  - Focal Evidence Loss (Eq. 6):
        L_FEL = E_FD[ (1 - y^T pi)^gamma * || y - pi ||_2^2 ],  gamma = 2

  - Domain Knowledge Alignment Regularizer (Eqs. 7-8):
        mu_attr = sum_k E_FD[pi_k] * phi_k
        L_DKAR  = KL( Dir(mu_attr * lambda + 1) || Dir(phi_yhat * lambda + 1) )

  - Complete objective:
        L = L_FEL + beta * L_DKAR,  beta = 0.1

The expectation in L_FEL is approximated using the FD mean and second moment
(closed form, no sampling), which is exact for the quadratic term:
    E[ ||y - pi||^2 ] = sum_k ( y_k^2 - 2 y_k E[pi_k] + E[pi_k^2] ).
"""
from __future__ import annotations

import torch

from .flexible_dirichlet import fd_mean, fd_second_moment


def focal_evidence_loss(alpha, p, tau, y_onehot, gamma: float = 2.0):
    """Eq. (6). y_onehot: [B, K]."""
    mean = fd_mean(alpha, p, tau)                 # E[pi]
    second = fd_second_moment(alpha, p, tau)      # E[pi^2]

    # E[||y - pi||^2] = sum_k (y_k^2 - 2 y_k E[pi_k] + E[pi_k^2])
    sq_err = (y_onehot ** 2 - 2 * y_onehot * mean + second).sum(dim=-1)

    # focal weight uses the expected matched-class prob: (1 - y^T E[pi])^gamma
    matched = (y_onehot * mean).sum(dim=-1)
    focal = (1.0 - matched).clamp(min=0.0) ** gamma

    return (focal * sq_err).mean()


def _dirichlet_kl(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8):
    """KL( Dir(a) || Dir(b) ), batched over [..., K]."""
    a = a.clamp(min=eps)
    b = b.clamp(min=eps)
    a0 = a.sum(-1)
    b0 = b.sum(-1)
    term = (torch.lgamma(a0) - torch.lgamma(b0)
            - (torch.lgamma(a) - torch.lgamma(b)).sum(-1)
            + ((a - b) * (torch.digamma(a) - torch.digamma(a0).unsqueeze(-1))).sum(-1))
    return term


def dkar_loss(alpha, p, tau, phi: torch.Tensor, lam: float = 10.0):
    """Eqs. (7)-(8).

    Args:
        phi: [K, S] prior knowledge matrix Phi (clinical attributes).
             On benchmarks use the identity (K == S) to obtain a generic
             regularizer (the Med-EDL-dagger variant).
        lam: attribute scaling lambda.
    """
    mean = fd_mean(alpha, p, tau)                  # [B, K]
    mu_attr = mean @ phi                           # [B, S]  (Eq. 7)

    yhat = mean.argmax(dim=-1)                     # [B]
    phi_yhat = phi[yhat]                           # [B, S]

    a = mu_attr * lam + 1.0                        # Dir(mu_attr * lam + 1)
    b = phi_yhat * lam + 1.0                       # Dir(phi_yhat * lam + 1)
    return _dirichlet_kl(a, b).mean()


def med_edl_loss(alpha, p, tau, y_onehot, phi,
                 gamma: float = 2.0, beta: float = 0.1, lam: float = 10.0):
    """Complete objective L = L_FEL + beta * L_DKAR."""
    fel = focal_evidence_loss(alpha, p, tau, y_onehot, gamma=gamma)
    dkar = dkar_loss(alpha, p, tau, phi, lam=lam)
    return fel + beta * dkar, {"fel": fel.detach(), "dkar": dkar.detach()}
