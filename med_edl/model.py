"""Med-EDL model.

Reference implementation of the Med-EDL evidence generator described in
Section 4.3 of the paper. Given deep features z and a domain-modulation
vector v, the Unified Evidence Generator produces Flexible Dirichlet
parameters (alpha, p, tau) via Eqs. (1)-(5):

    e     = ELU(W_e z + b_e) + 1                       (1)
    g     = sigmoid(W_g [z; v] + b_g)                  (2)
    alpha = exp(e * (1 + eps * g))                     (3)
    p     = softmax(W_p (z * MLP_p(v)) + b_p)          (4)
    tau   = softplus(w_tau^T [z; v] + b_tau)           (5)

On benchmark datasets without domain features, set v = 0 (the gate g reduces
to a learned bias), reproducing the Med-EDL-dagger variant in the paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .flexible_dirichlet import fd_mean


class UnifiedEvidenceGenerator(nn.Module):
    """Maps (z, v) -> Flexible Dirichlet parameters (alpha, p, tau)."""

    def __init__(self, feat_dim: int, domain_dim: int, num_classes: int,
                 eps: float = 0.1, mlp_hidden: int = 64):
        super().__init__()
        self.K = num_classes
        self.eps = eps
        zv_dim = feat_dim + domain_dim

        # Eq. (1): evidence head on z
        self.W_e = nn.Linear(feat_dim, num_classes)
        # Eq. (2): gate on [z; v]
        self.W_g = nn.Linear(zv_dim, num_classes)
        # Eq. (4): allocation head; MLP_p modulates z by v
        self.mlp_p = nn.Sequential(
            nn.Linear(domain_dim, mlp_hidden), nn.ReLU(),
            nn.Linear(mlp_hidden, feat_dim),
        )
        self.W_p = nn.Linear(feat_dim, num_classes)
        # Eq. (5): dispersion head on [z; v]
        self.w_tau = nn.Linear(zv_dim, 1)

    def forward(self, z: torch.Tensor, v: torch.Tensor):
        zv = torch.cat([z, v], dim=-1)

        e = torch.nn.functional.elu(self.W_e(z)) + 1.0           # (1) > 0
        g = torch.sigmoid(self.W_g(zv))                          # (2) in [0,1]
        alpha = torch.exp(e * (1.0 + self.eps * g)).clamp(max=1e4)  # (3)

        v_mod = self.mlp_p(v)                                    # MLP_p(v)
        p = torch.softmax(self.W_p(z * v_mod), dim=-1)           # (4)
        tau = torch.nn.functional.softplus(self.w_tau(zv))       # (5) > 0
        return alpha, p, tau


class MedEDL(nn.Module):
    """Backbone + Unified Evidence Generator.

    The backbone produces deep features z. The domain-modulation vector v is
    supplied externally (e.g. HU histogram / anatomical / morphological
    features for clinical data, or a zero vector on benchmarks).
    """

    def __init__(self, backbone: nn.Module, feat_dim: int, domain_dim: int,
                 num_classes: int, eps: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.domain_dim = domain_dim
        self.generator = UnifiedEvidenceGenerator(
            feat_dim, domain_dim, num_classes, eps=eps)

    def forward(self, x: torch.Tensor, v: torch.Tensor | None = None):
        z = self.backbone(x)
        if v is None:  # benchmark mode: v = 0 (domain modulation disabled)
            v = x.new_zeros(z.shape[0], self.domain_dim)
        alpha, p, tau = self.generator(z, v)
        return alpha, p, tau

    @torch.no_grad()
    def predict(self, x: torch.Tensor, v: torch.Tensor | None = None):
        alpha, p, tau = self.forward(x, v)
        mean = fd_mean(alpha, p, tau)
        return mean.argmax(dim=-1), mean
