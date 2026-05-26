# Med-EDL: Domain-Modulated Evidential Deep Learning

Reference implementation of the methods in:

> **Med-EDL: Domain-Modulated Evidential Deep Learning for Urinary Stone
> Composition Prediction from Non-Contrast CT.**
> Yushan Jiang, Moju Liu, Chao Wei, Zhongyu Shi.
> *Biomedical Signal Processing and Control* (under review).

---

## ⚠️ Scope and honesty note (please read first)

This repository is a **faithful reference implementation of the Med-EDL
method**, provided so that the architecture, losses, and uncertainty
decomposition described in the paper can be understood, inspected, and reused.

**It is not a turn-key reproduction of the paper's clinical numbers.** The
clinical results in the paper (e.g. 82.67% accuracy on five-class composition
prediction) were obtained on a single-center non-contrast CT dataset that
**cannot be shared publicly** due to patient-privacy restrictions under the
governing IRB protocol (see the paper's *Data availability* statement).
Because that dataset is unavailable, this repository:

- implements every component exactly as specified in Section 4 of the paper
  (Eqs. 1–11), and
- demonstrates the full pipeline end-to-end on **synthetic / public data**,

but does **not** claim to regenerate the clinical accuracy figures. We have
deliberately avoided shipping any fabricated "clinical" weights or data.

If you are looking to apply Med-EDL to your own data, this is the right
starting point: plug in your backbone, your domain-modulation features `v`,
and your prior-knowledge matrix `Phi`.

---

## What is implemented

| Paper component | Equation(s) | File |
|---|---|---|
| Flexible Dirichlet moments (Prop. 1) | — | `med_edl/flexible_dirichlet.py` |
| Unified Evidence Generator | (1)–(5) | `med_edl/model.py` |
| Focal Evidence Loss (FEL) | (6) | `med_edl/losses.py` |
| Domain Knowledge Alignment (DKAR) | (7)–(8) | `med_edl/losses.py` |
| Anatomical Plausibility Uncertainty (AnU) | (9) | `med_edl/uncertainty.py` |
| Pathological Confidence Uncertainty (PCU) | (10) | `med_edl/uncertainty.py` |
| Clinical Risk Uncertainty (CRU) + EU | (11) | `med_edl/uncertainty.py` |

The closed-form Flexible Dirichlet moments are unit-tested against a
Monte-Carlo estimate (`scripts/test_fd.py`).

## Installation

```bash
git clone https://github.com/<your-username>/Med-EDL.git
cd Med-EDL
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0.

## Quick start

```bash
# 1) verify the Flexible Dirichlet math (closed form vs Monte-Carlo)
python scripts/test_fd.py

# 2) run the full pipeline end-to-end on synthetic data
python scripts/demo.py
```

Expected: `test_fd.py` prints `PASS`; `demo.py` trains for 30 steps, prints a
decreasing loss, a synthetic test accuracy, and the mean AnU/PCU/EU/CRU.

## Using Med-EDL on your data

```python
import torch
from med_edl import MedEDL, med_edl_loss, decompose

backbone = ...                  # any nn.Module mapping x -> [B, feat_dim]
model = MedEDL(backbone, feat_dim=512, domain_dim=31, num_classes=5)

# domain-modulation vector v (e.g. HU histogram + anatomical + morphological
# features). On benchmarks without domain features, pass v=None to disable
# modulation (the "Med-EDL-dagger" setting in the paper).
alpha, p, tau = model(x, v)

# Phi: [K, S] prior-knowledge matrix (clinical attributes). Use torch.eye(K)
# for a generic regularizer on non-clinical benchmarks.
loss, parts = med_edl_loss(alpha, p, tau, y_onehot, phi)

# interpretable uncertainty
unc = decompose(alpha, p, tau, phi, v_anat)   # dict: AnU, PCU, EU, CRU
```

The clinical prior-knowledge matrix `Phi` used in the paper (urologist
consensus) is given in Table 3 of the manuscript and in
`configs/phi_clinical.json` for convenience.

## Repository layout

```
med_edl/
  flexible_dirichlet.py   # FD moments (mean, 2nd moment, covariance, entropy)
  model.py                # backbone + Unified Evidence Generator (Eqs. 1-5)
  losses.py               # FEL (Eq. 6) + DKAR (Eqs. 7-8) + combined objective
  uncertainty.py          # AnU/PCU/EU/CRU decomposition (Eqs. 9-11)
configs/
  phi_clinical.json       # prior-knowledge matrix Phi from Table 3
scripts/
  demo.py                 # end-to-end run on synthetic data
  test_fd.py              # FD moment correctness check
requirements.txt
LICENSE
```

## Citation

```bibtex
@article{jiang2026mededl,
  title   = {Med-EDL: Domain-Modulated Evidential Deep Learning for Urinary
             Stone Composition Prediction from Non-Contrast CT},
  author  = {Jiang, Yushan and Liu, Moju and Wei, Chao and Shi, Zhongyu},
  journal = {Biomedical Signal Processing and Control},
  year    = {2026},
  note    = {Under review}
}
```

## License

Released under the MIT License (see `LICENSE`).
