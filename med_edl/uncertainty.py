"""Risk-aware uncertainty decomposition (Section 4.5).

Implements the three interpretable uncertainty components (Eqs. 9-11):

  - Anatomical Plausibility Uncertainty (AnU, Eq. 9):
        AnU = -sum_k q_k log q_k,  q_k = (v_anat,k * p_k) / sum_j v_anat,j p_j

  - Pathological Confidence Uncertainty (PCU, Eq. 10):
        PCU = sum_s omega_s * Var(mu_attr,s)
        Var(mu_attr,s) = sum_{k,j} Cov_FD(pi_k, pi_j) phi_{k,s} phi_{j,s}
        omega_s = 1 / S  (uniform)

  - Clinical Risk Uncertainty (CRU, Eq. 11):
        CRU = w_anat * AnU + w_path * PCU + w_gen * EU
        EU  = H[E_FD[pi]] - E_FD[H[pi]]   (mutual information / epistemic term)

Default fusion weights (w_anat, w_path, w_gen) = (0.35, 0.40, 0.25) follow the
paper; in practice they are calibrated per fold on a held-out split.
"""
from __future__ import annotations

import torch

from .flexible_dirichlet import fd_mean, fd_covariance, entropy


def anatomical_plausibility_uncertainty(p: torch.Tensor, v_anat: torch.Tensor,
                                        eps: float = 1e-8) -> torch.Tensor:
    """Eq. (9). v_anat: [B, K] anatomical location compatibility per class."""
    w = v_anat * p
    q = w / (w.sum(dim=-1, keepdim=True) + eps)
    return entropy(q, eps=eps)


def pathological_confidence_uncertainty(alpha, p, tau, phi: torch.Tensor,
                                        omega: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. (10). phi: [K, S]. omega: [S] attribute weights (default uniform)."""
    cov = fd_covariance(alpha, p, tau)             # [B, K, K]
    # Var(mu_attr,s) = sum_{k,j} Cov(pi_k,pi_j) phi_{k,s} phi_{j,s}
    # = phi^T Cov phi  (per batch), take diagonal over s
    # einsum: [B,k,j],[k,s],[j,s] -> [B,s]
    var_s = torch.einsum("bkj,ks,js->bs", cov, phi, phi)
    S = phi.shape[1]
    if omega is None:
        omega = phi.new_full((S,), 1.0 / S)        # uniform omega_s = 1/S
    return (omega * var_s).sum(dim=-1)


def epistemic_uncertainty(alpha, p, tau, n_samples: int = 256) -> torch.Tensor:
    """EU = H[E[pi]] - E[H[pi]] (mutual information), Monte-Carlo over FD.

    The first term uses the closed-form FD mean; the second term is estimated
    by sampling the FD mixture (sample a component by p, then a Dirichlet).
    """
    mean = fd_mean(alpha, p, tau)                  # [B, K]
    total_entropy = entropy(mean)                  # H[E[pi]]

    B, K = alpha.shape
    tau_c = tau if tau.dim() == 2 else tau.unsqueeze(-1)
    # sample mixture component index per draw
    comp = torch.multinomial(p, n_samples, replacement=True)   # [B, n]
    eye = torch.eye(K, device=alpha.device)
    # build per-sample Dirichlet params alpha + tau * e_comp
    alpha_s = alpha.unsqueeze(1) + tau_c.unsqueeze(1) * eye[comp]  # [B, n, K]
    dist = torch.distributions.Dirichlet(alpha_s.clamp(min=1e-6))
    pi = dist.sample()                              # [B, n, K]
    cond_entropy = entropy(pi).mean(dim=1)          # E[H[pi]]
    return (total_entropy - cond_entropy).clamp(min=0.0)


def clinical_risk_uncertainty(anu, pcu, eu,
                              w_anat: float = 0.35,
                              w_path: float = 0.40,
                              w_gen: float = 0.25) -> torch.Tensor:
    """Eq. (11)."""
    return w_anat * anu + w_path * pcu + w_gen * eu


def decompose(alpha, p, tau, phi, v_anat, weights=(0.35, 0.40, 0.25)):
    """Convenience: return dict with AnU, PCU, EU, CRU."""
    anu = anatomical_plausibility_uncertainty(p, v_anat)
    pcu = pathological_confidence_uncertainty(alpha, p, tau, phi)
    eu = epistemic_uncertainty(alpha, p, tau)
    cru = clinical_risk_uncertainty(anu, pcu, eu, *weights)
    return {"AnU": anu, "PCU": pcu, "EU": eu, "CRU": cru}
