"""Med-EDL: Domain-Modulated Evidential Deep Learning (reference implementation).

This package is a faithful, self-contained reference implementation of the
methods described in the paper. It is intended for understanding and reuse of
the method, not as the exact training pipeline that produced the paper's
clinical numbers (the clinical NCCT dataset is not public; see README).
"""
from .flexible_dirichlet import fd_mean, fd_second_moment, fd_covariance, entropy
from .model import MedEDL, UnifiedEvidenceGenerator
from .losses import focal_evidence_loss, dkar_loss, med_edl_loss
from .uncertainty import (
    anatomical_plausibility_uncertainty,
    pathological_confidence_uncertainty,
    epistemic_uncertainty,
    clinical_risk_uncertainty,
    decompose,
)

__version__ = "0.1.0"
__all__ = [
    "fd_mean", "fd_second_moment", "fd_covariance", "entropy",
    "MedEDL", "UnifiedEvidenceGenerator",
    "focal_evidence_loss", "dkar_loss", "med_edl_loss",
    "anatomical_plausibility_uncertainty", "pathological_confidence_uncertainty",
    "epistemic_uncertainty", "clinical_risk_uncertainty", "decompose",
]
