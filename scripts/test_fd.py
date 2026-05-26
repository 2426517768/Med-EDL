"""Sanity checks for the Flexible Dirichlet moments.

Verifies the closed-form FD mean / second moment / covariance against a
Monte-Carlo estimate. Run:

    python -m scripts.test_fd
    # or
    python scripts/test_fd.py
"""
import torch

from med_edl.flexible_dirichlet import fd_mean, fd_second_moment, fd_covariance


def mc_moments(alpha, p, tau, n=400_000):
    """Monte-Carlo estimate of FD mean, E[pi^2], and covariance for one item."""
    K = alpha.shape[-1]
    comp = torch.multinomial(p, n, replacement=True)        # [n]
    eye = torch.eye(K)
    alpha_s = alpha.unsqueeze(0) + tau * eye[comp]           # [n, K]
    pi = torch.distributions.Dirichlet(alpha_s).sample()    # [n, K]
    mean = pi.mean(0)
    second = (pi ** 2).mean(0)
    cov = torch.cov(pi.T)
    return mean, second, cov


def main():
    torch.manual_seed(0)
    K = 5
    alpha = torch.rand(K) * 3 + 0.5
    p = torch.softmax(torch.randn(K), dim=0)
    tau = torch.rand(1) * 2 + 0.5

    cf_mean = fd_mean(alpha[None], p[None], tau[None])[0]
    cf_second = fd_second_moment(alpha[None], p[None], tau[None])[0]
    cf_cov = fd_covariance(alpha[None], p[None], tau[None])[0]

    mc_mean, mc_second, mc_cov = mc_moments(alpha, p, tau)

    mean_err = (cf_mean - mc_mean).abs().max().item()
    second_err = (cf_second - mc_second).abs().max().item()
    cov_err = (cf_cov - mc_cov).abs().max().item()

    print(f"max |mean  closed-form - MC| = {mean_err:.4f}")
    print(f"max |E[pi^2] closed-form - MC| = {second_err:.4f}")
    print(f"max |cov   closed-form - MC| = {cov_err:.4f}")

    tol = 5e-3
    ok = mean_err < tol and second_err < tol and cov_err < tol
    print("\nPASS" if ok else "\nFAIL (increase n or check implementation)")
    assert ok, "Closed-form FD moments disagree with Monte-Carlo."


if __name__ == "__main__":
    main()
