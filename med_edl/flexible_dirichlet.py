"""Flexible Dirichlet (FD) distribution utilities.

Reference implementation of the Flexible Dirichlet used in Med-EDL
(Yoon & Kim, NeurIPS 2025; Ongaro & Migliorati, J. Multivar. Anal. 2008).

A Flexible Dirichlet FD(alpha, p, tau) is a finite mixture of K Dirichlet
components:

    FD(alpha, p, tau) = sum_k p_k * Dir(alpha + tau * e_k)

where e_k is the k-th standard basis vector. This module provides the first
two moments used by the Med-EDL losses and uncertainty decomposition
(Proposition 1 in the paper).

All tensors follow the convention [..., K] for the class dimension.
"""
from __future__ import annotations

import torch


def fd_mean(alpha: torch.Tensor, p: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """E_FD[pi_k] = sum_j p_j * (alpha_k + tau * 1[j == k]) / (alpha_0 + tau).

    Args:
        alpha: [B, K] positive concentration parameters.
        p:     [B, K] mixture (allocation) probabilities, sum_k p_k = 1.
        tau:   [B, 1] or [B] positive dispersion parameter.
    Returns:
        [B, K] expected class probabilities under the FD.
    """
    if tau.dim() == 1:
        tau = tau.unsqueeze(-1)
    alpha0 = alpha.sum(dim=-1, keepdim=True)            # [B, 1]
    denom = alpha0 + tau                                # [B, 1]
    # component means: for component j, mean_k = (alpha_k + tau*1[j==k]) / denom
    # mixture mean_k = sum_j p_j * mean_{j,k}
    #               = (alpha_k + tau * p_k) / denom
    mean = (alpha + tau * p) / denom
    return mean


def fd_second_moment(alpha: torch.Tensor, p: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """E_FD[pi_k^2] following Proposition 1.

    E[pi_k^2] = sum_j p_j * (a_jk)(a_jk + 1) / ((alpha_0 + tau)(alpha_0 + tau + 1))
    with a_jk = alpha_k + tau * 1[j == k].
    """
    if tau.dim() == 1:
        tau = tau.unsqueeze(-1)
    alpha0 = alpha.sum(dim=-1, keepdim=True)
    denom = (alpha0 + tau) * (alpha0 + tau + 1.0)       # [B, 1]

    # For j != k: a_jk = alpha_k                      -> contributes (1 - p_k) mass weight
    # For j == k: a_kk = alpha_k + tau
    a_diag = alpha + tau                                # [B, K] (j == k case)
    term_offdiag = alpha * (alpha + 1.0)                # [B, K] (j != k, a = alpha_k)
    term_diag = a_diag * (a_diag + 1.0)                 # [B, K] (j == k)

    # mixture: sum_j p_j * term = (1 - p_k) * term_offdiag_k + p_k * term_diag_k
    second = ((1.0 - p) * term_offdiag + p * term_diag) / denom
    return second


def fd_covariance(alpha: torch.Tensor, p: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Full covariance matrix Cov_FD(pi_k, pi_j), shape [B, K, K].

    Uses Cov(pi_k, pi_j) = E[pi_k pi_j] - E[pi_k] E[pi_j].
    The cross second moments E[pi_k pi_j] (k != j) are obtained from the
    Dirichlet component cross-moments mixed over the FD components.
    """
    if tau.dim() == 1:
        tau = tau.unsqueeze(-1)
    B, K = alpha.shape
    alpha0 = alpha.sum(dim=-1, keepdim=True)            # [B, 1]
    mean = fd_mean(alpha, p, tau)                        # [B, K]

    # Per-component (j) Dirichlet parameters: a^{(j)} = alpha + tau * e_j
    # Dirichlet cross moment E[pi_k pi_l] = a_k a_l / (a0 (a0 + 1))   (k != l)
    #                        E[pi_k^2]    = a_k (a_k + 1) / (a0 (a0+1))
    # Mix over components with weights p_j.
    eye = torch.eye(K, device=alpha.device, dtype=alpha.dtype).unsqueeze(0)  # [1,K,K]
    # a^{(j)}: [B, j, k]
    a_comp = alpha.unsqueeze(1) + tau.unsqueeze(-1) * eye   # [B, K(j), K(k)]
    a0_comp = a_comp.sum(dim=-1, keepdim=True)              # [B, K(j), 1]
    norm = a0_comp * (a0_comp + 1.0)                        # [B, K(j), 1]

    # outer product a_k a_l per component
    outer = a_comp.unsqueeze(-1) * a_comp.unsqueeze(-2)     # [B, j, k, l]
    # diagonal correction: E[pi_k^2] uses a_k(a_k+1), not a_k^2
    diag_idx = torch.arange(K, device=alpha.device)
    outer[:, :, diag_idx, diag_idx] = a_comp * (a_comp + 1.0)
    cross_comp = outer / norm.unsqueeze(-1)                 # [B, j, k, l]

    # mix over j with weights p_j
    e_pipj = torch.einsum("bj,bjkl->bkl", p, cross_comp)    # [B, K, K]
    cov = e_pipj - mean.unsqueeze(-1) * mean.unsqueeze(-2)  # [B, K, K]
    return cov


def entropy(prob: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Shannon entropy H[prob] over the last dim."""
    return -(prob * (prob + eps).log()).sum(dim=-1)
