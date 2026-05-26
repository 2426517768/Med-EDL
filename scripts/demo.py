"""End-to-end demo on synthetic data.

This script trains Med-EDL for a few steps on a small synthetic classification
problem to verify that the full pipeline runs: evidence generation (Eqs. 1-5),
the FEL + DKAR objective (Eqs. 6-8), and the AnU/PCU/CRU decomposition
(Eqs. 9-11).

It uses synthetic data on purpose so the repository is runnable by anyone
without the private clinical dataset. It does NOT reproduce the paper's
clinical accuracy (82.67%); that requires the IRB-restricted NCCT data.

Run:
    python -m scripts.demo            # from repo root
    # or
    python scripts/demo.py
"""
import torch
import torch.nn as nn

from med_edl import MedEDL, med_edl_loss, decompose
from med_edl.flexible_dirichlet import fd_mean


class TinyBackbone(nn.Module):
    """Minimal MLP backbone producing deep features z of dim feat_dim."""

    def __init__(self, in_dim: int, feat_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, feat_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


def make_synthetic(n=2000, in_dim=20, num_classes=5, domain_dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(num_classes, in_dim, generator=g) * 2.5
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = centers[y] + torch.randn(n, in_dim, generator=g)
    # synthetic domain-modulation vector correlated with the label
    v = torch.randn(n, domain_dim, generator=g) * 0.1
    v[:, 0] = y.float() / num_classes
    return x, v, y


def main():
    torch.manual_seed(0)
    num_classes, in_dim, feat_dim, domain_dim = 5, 20, 64, 8

    x, v, y = make_synthetic(n=2000, in_dim=in_dim,
                             num_classes=num_classes, domain_dim=domain_dim)
    xtr, vtr, ytr = x[:1600], v[:1600], y[:1600]
    xte, vte, yte = x[1600:], v[1600:], y[1600:]

    model = MedEDL(TinyBackbone(in_dim, feat_dim), feat_dim, domain_dim, num_classes)
    # Phi: on this synthetic task we use identity (generic regularizer),
    # matching the Med-EDL-dagger benchmark setting in the paper.
    phi = torch.eye(num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    y_onehot = torch.zeros(len(ytr), num_classes).scatter_(1, ytr[:, None], 1.0)

    model.train()
    for epoch in range(30):
        opt.zero_grad()
        alpha, p, tau = model(xtr, vtr)
        loss, parts = med_edl_loss(alpha, p, tau, y_onehot, phi)
        loss.backward()
        opt.step()
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1:3d}  loss {loss.item():.4f} "
                  f"(fel {parts['fel'].item():.4f}, dkar {parts['dkar'].item():.4f})")

    # evaluation
    model.eval()
    with torch.no_grad():
        alpha, p, tau = model(xte, vte)
        pred = fd_mean(alpha, p, tau).argmax(-1)
        acc = (pred == yte).float().mean().item()
        # uncertainty decomposition (use v's anatomical-like channels as v_anat proxy)
        v_anat = torch.softmax(torch.randn(len(xte), num_classes), dim=-1)
        unc = decompose(alpha, p, tau, phi, v_anat)
    print(f"\nsynthetic test accuracy: {acc:.3f}")
    print("uncertainty (mean over test set):")
    for k, val in unc.items():
        print(f"  {k}: {val.mean().item():.4f}")
    print("\nPipeline ran successfully (synthetic data; not the clinical result).")


if __name__ == "__main__":
    main()
