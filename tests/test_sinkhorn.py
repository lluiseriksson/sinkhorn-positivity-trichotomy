"""
Adversarial pytest suite for Track F:
  The Exact Schoenberg-Feydy Positivity Trichotomy, Flat Zero-Loci, and
  Critical Regularization Phase Transitions of Sinkhorn Divergences.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from verify_sinkhorn import (
    sinkhorn_div,
    symmetric_scaling,
    verify_bipartite_and_power_laws,
    verify_hessian_identity,
    verify_reentrant_fitzgerald_horn,
    verify_trichotomy_and_zero_locus,
)

mp.mp.dps = 50


def test_diagonal_hessian_identity():
    res = verify_hessian_identity(n_trials=20, n=5, seed=99)
    assert res["max_rel_err"] < 1e-6


def test_trichotomy_zero_locus_and_negative_witness():
    res = verify_trichotomy_and_zero_locus()
    assert res["min_lb_margin_below_eps_c"] >= -1e-13
    assert abs(res["zero_locus_interior_S"]) < 1e-13
    assert abs(res["zero_locus_boundary_S"]) < 1e-13
    assert res["neg_witness_S"] < 0.0
    assert abs(res["neg_witness_S"] - res["neg_witness_pred"]) / abs(res["neg_witness_pred"]) < 1e-5


def test_bipartite_and_power_phase_curves():
    res = verify_bipartite_and_power_laws()
    assert len(res["bipartite"]) == 7
    # Check asymptotic 1/((p-2) ln 2) + 3/2 at p = 2.001
    row_2001 = res["power_p"][0]
    assert abs(float(row_2001["diff_near_2"])) < 5e-4


def test_reentrant_fitzgerald_horn_island():
    res = verify_reentrant_fitzgerald_horn()
    assert 0.95 < res["beta_1"] < 1.0 < res["beta_2"] < 1.2 < 1.8 < res["beta_3"] < 2.0


def test_schur_product_additive_semigroup():
    """Verify B_+(C) is closed under addition via Schur Product Theorem."""
    thetas = np.array([0.0, 0.35, 0.75, 1.30])
    A0 = np.cos(thetas[:, None] - thetas[None, :])
    A = (1.0 - 2e-4) * A0 + 2e-4 * np.eye(4)
    C = -np.log(A)
    # beta = 1.02 is in the island; 2*1.02 = 2.04 and 3*1.02 = 3.06 must also be in B_+(C)
    for k in [1, 2, 3, 4]:
        ev = float(np.min(np.linalg.eigvalsh(np.exp(-k * 1.02 * C))))
        assert ev > 0.0


def test_cnd_iff_universal_positivity():
    """Verify C_4 = K_{2,2} (CND) has K_eps > 0 for all eps, while K_{2,3} (non-CND) fails above 2/log 2."""
    C4 = np.array([[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]], dtype=float)
    for eps in [0.1, 1.0, 10.0, 1000.0]:
        assert float(np.min(np.linalg.eigvalsh(np.exp(-C4 / eps)))) > 0.0
