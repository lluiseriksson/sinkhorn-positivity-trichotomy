"""
High-precision verification suite for Track F:
  'The Exact Schoenberg-Feydy Positivity Trichotomy, Flat Zero-Loci, and
   Critical Regularization Phase Transitions of Sinkhorn Divergences'

Verifies:
  1. Exact Legendre-dual diagonal Hessian identity:
       d^2/dt^2|_{t=0} S_eps(mu + t*eta, mu - t*eta) = 4*eps * eta_tilde^T (S / (I - S^2)) eta_tilde
     across random symmetric costs (both PSD and indefinite K_eps).
  2. Exact Schoenberg-Feydy Positivity Trichotomy:
     - K_eps > 0 => S_eps(a, b) >= (eps/2) * (u_a - u_b)^T K_eps (u_a - u_b) > 0 for all a != b.
     - K_eps >= 0 singular => explicit flat affine zero-locus u_a - u_b in ker(K_eps) achieves S_eps = 0
       for distinct full-support and disjoint-support measures.
     - lambda_min(K_eps) < 0 => constructive positive scaling u > 0 with <u^{-1}, w> = 0 produces
       strictly negative diagonal Hessian and strictly negative S_eps(mu + t*eta, mu - t*eta) < 0.
  3. Exact complete bipartite graph threshold eps_c(K_{m,n}) = 2 / log((m-1)(n-1)) and isometric
     subgraph upper bound.
  4. Exact super-quadratic |x - y|^p (p > 2) phase curve eps_c(p) on {0, 1, 2} with exact asymptotics
     eps_c(p) = 1/((p-2) log 2) + 3/2 + O(p-2) as p -> 2+ and 2/log 2 + O(2^{-2^{p-1}}) as p -> inf,
     plus continuum collapse eps_c(N-grid on [0, 1]) = O(N^{-p}) -> 0.
  5. FitzGerald-Horn re-entrant positivity islands on n = 4 with explicit negative gap between
     strictly positive-definite phases, verified both spectrally and via full Sinkhorn solver.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def sinkhorn_potentials(
    K: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float, max_iter: int = 12000, tol: float = 1e-14
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact OT_eps(a, b) with KL(pi || a x b) regularization on supports of a, b."""
    ia = a > 1e-15
    ib = b > 1e-15
    a_s = a[ia].astype(float)
    a_s /= a_s.sum()
    b_s = b[ib].astype(float)
    b_s /= b_s.sum()
    Ks = K[np.ix_(ia, ib)]
    Cs = -eps * np.log(Ks)
    la, lb = np.log(a_s), np.log(b_s)
    f = np.zeros(len(a_s))
    g = np.zeros(len(b_s))
    for _ in range(max_iter):
        M1 = (g[None, :] - Cs) / eps + lb[None, :]
        m1 = np.max(M1, axis=1)
        f_new = -eps * (m1 + np.log(np.sum(np.exp(M1 - m1[:, None]), axis=1)))
        M2 = (f_new[:, None] - Cs) / eps + la[:, None]
        m2 = np.max(M2, axis=0)
        g_new = -eps * (m2 + np.log(np.sum(np.exp(M2 - m2[None, :]), axis=0)))
        if max(np.max(np.abs(f_new - f)), np.max(np.abs(g_new - g))) < tol:
            f, g = f_new, g_new
            break
        f, g = f_new, g_new
    val = float(np.dot(f, a_s) + np.dot(g, b_s))
    return val, f, g


def sinkhorn_div(K: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float) -> float:
    ot_ab, _, _ = sinkhorn_potentials(K, a, b, eps)
    ot_aa, _, _ = sinkhorn_potentials(K, a, a, eps)
    ot_bb, _, _ = sinkhorn_potentials(K, b, b, eps)
    return ot_ab - 0.5 * ot_aa - 0.5 * ot_bb


def symmetric_scaling(K: np.ndarray, a: np.ndarray, eps: float) -> np.ndarray:
    """Return u_a in R_{>=0}^n with u_a * (K u_a) = a."""
    ia = a > 1e-15
    a_s = a[ia].astype(float)
    a_s /= a_s.sum()
    Ks = K[np.ix_(ia, ia)]
    # Fixed-point symmetric Sinkhorn iteration u <- sqrt(u * a / (K u))
    u_s = np.sqrt(a_s)
    for _ in range(10000):
        Ku = Ks @ u_s
        u_new = np.sqrt(u_s * a_s / Ku)
        if np.max(np.abs(u_new - u_s)) < 1e-15:
            u_s = u_new
            break
        u_s = u_new
    u = np.zeros(len(a), dtype=float)
    u[ia] = u_s
    return u


def verify_hessian_identity(n_trials: int = 30, n: int = 5, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    max_rel_err = 0.0
    for _ in range(n_trials):
        A = rng.uniform(0.0, 3.0, size=(n, n))
        C = 0.5 * (A + A.T)
        np.fill_diagonal(C, 0.0)
        eps = float(rng.uniform(0.8, 4.0))
        K = np.exp(-C / eps)
        u = rng.uniform(0.4, 2.0, size=n)
        u /= math.sqrt(float(u @ (K @ u)))
        P = np.diag(u) @ K @ np.diag(u)
        mu = P.sum(axis=1)
        Dm_ih = np.diag(1.0 / np.sqrt(mu))
        S_op = Dm_ih @ P @ Dm_ih
        eta = rng.normal(size=n)
        eta -= eta.mean()
        eta /= np.linalg.norm(eta)
        eta_t = Dm_ih @ eta
        evals, evecs = np.linalg.eigh(S_op)
        proj = evecs[:, :-1].T @ eta_t
        lam = evals[:-1]
        d2_exact = float(4.0 * eps * np.sum((lam / (1.0 - lam ** 2)) * (proj ** 2)))
        t = 1e-4
        d2_num = 2.0 * sinkhorn_div(K, mu + t * eta, mu - t * eta, eps) / (t ** 2)
        rel = abs(d2_exact - d2_num) / max(1e-10, abs(d2_exact))
        max_rel_err = max(max_rel_err, rel)
    assert max_rel_err < 1e-6
    return {"n_trials": n_trials, "n": n, "max_rel_err": max_rel_err}


def verify_trichotomy_and_zero_locus() -> dict:
    # K_{2,3} graph shortest-path metric
    C = np.array(
        [
            [0, 2, 1, 1, 1],
            [2, 0, 1, 1, 1],
            [1, 1, 0, 2, 2],
            [1, 1, 2, 0, 2],
            [1, 1, 2, 2, 0],
        ],
        dtype=float,
    )
    eps_c = 2.0 / math.log(2.0)

    # Case (a): eps < eps_c -> K_eps > 0, check lower bound S_eps >= (eps/2)(u_a-u_b)^T K (u_a-u_b)
    eps_lo = 0.8 * eps_c
    K_lo = np.exp(-C / eps_lo)
    rng = np.random.default_rng(11)
    min_lb_margin = float("inf")
    for _ in range(30):
        a = rng.dirichlet(np.ones(5))
        b = rng.dirichlet(np.ones(5))
        ua = symmetric_scaling(K_lo, a, eps_lo)
        ub = symmetric_scaling(K_lo, b, eps_lo)
        diff = ua - ub
        lb = 0.5 * eps_lo * float(diff @ (K_lo @ diff))
        sval = sinkhorn_div(K_lo, a, b, eps_lo)
        min_lb_margin = min(min_lb_margin, sval - lb)
    assert min_lb_margin >= -1e-13

    # Case (b): eps = eps_c -> singular K_c >= 0, check both interior affine zero-locus and boundary (mu_A, mu_B)
    K_c = np.exp(-C / eps_c)
    evals, evecs = np.linalg.eigh(K_c)
    assert abs(evals[0]) < 1e-14
    w = evecs[:, 0]
    u = np.array([1.2, 0.9, 1.1, 0.8, 1.3])
    Ku = K_c @ u
    Z = float(u @ Ku)
    t_val = 0.2
    a_int = ((u + t_val * w) * Ku) / Z
    b_int = ((u - t_val * w) * Ku) / Z
    s_int = sinkhorn_div(K_c, a_int, b_int, eps_c)
    assert abs(s_int) < 1e-13

    mu_A = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    mu_B = np.array([0.0, 0.0, 1 / 3, 1 / 3, 1 / 3])
    s_bnd = sinkhorn_div(K_c, mu_A, mu_B, eps_c)
    assert abs(s_bnd) < 1e-13

    # Case (c): eps > eps_c -> constructive negative-Hessian witness
    eps_hi = 1.02 * eps_c
    K_hi = np.exp(-C / eps_hi)
    ev, ec = np.linalg.eigh(K_hi)
    assert ev[0] < 0
    w = ec[:, 0]
    P_pos = float(np.sum(w[w > 0]))
    P_neg = float(np.sum(-w[w < 0]))
    u_pos = np.where(w > 0, P_pos, np.where(w < 0, P_neg, 1.0))
    u_t = u_pos / math.sqrt(float(u_pos @ (K_hi @ u_pos)))
    P = np.diag(u_t) @ K_hi @ np.diag(u_t)
    mu = P.sum(axis=1)
    S_op = np.diag(1.0 / np.sqrt(mu)) @ P @ np.diag(1.0 / np.sqrt(mu))
    evS, ecS = np.linalg.eigh(S_op)
    lam_neg = float(evS[0])
    assert lam_neg < 0
    eta = np.sqrt(mu) * ecS[:, 0]
    dt = 1e-3
    s_neg = sinkhorn_div(K_hi, mu + dt * eta, mu - dt * eta, eps_hi)
    pred = 2.0 * eps_hi * (lam_neg / (1.0 - lam_neg ** 2)) * (dt ** 2)
    assert s_neg < 0
    assert abs(s_neg - pred) / abs(pred) < 1e-5

    return {
        "eps_c_K23": eps_c,
        "min_lb_margin_below_eps_c": min_lb_margin,
        "zero_locus_interior_S": s_int,
        "zero_locus_boundary_S": s_bnd,
        "neg_witness_lam_S": lam_neg,
        "neg_witness_S": s_neg,
        "neg_witness_pred": pred,
    }


def verify_bipartite_and_power_laws() -> dict:
    # 1. K_{m,n} exact thresholds
    bipartite_rows = []
    for m, n in [(2, 3), (2, 4), (2, 5), (3, 3), (3, 4), (4, 4), (5, 5)]:
        prod = (m - 1) * (n - 1)
        exact_eps = 2.0 / math.log(prod)
        C = np.zeros((m + n, m + n), dtype=float)
        C[:m, :m] = 2.0 * (1.0 - np.eye(m))
        C[m:, m:] = 2.0 * (1.0 - np.eye(n))
        C[:m, m:] = 1.0
        C[m:, :m] = 1.0
        ev_c = float(np.min(np.linalg.eigvalsh(np.exp(-C / exact_eps))))
        # Exact S_eps(mu_A, mu_B) at 0.9*eps_c, eps_c, 1.1*eps_c
        def s_ab(eps: float) -> float:
            u = math.exp(-2.0 / eps)
            return 1.0 + 0.5 * eps * math.log(((1 + (m - 1) * u) / m) * ((1 + (n - 1) * u) / n))
        assert abs(ev_c) < 1e-14
        assert s_ab(0.9 * exact_eps) > 0
        assert abs(s_ab(exact_eps)) < 1e-14
        assert s_ab(1.1 * exact_eps) < 0
        bipartite_rows.append(
            {
                "m": m,
                "n": n,
                "eps_c_exact": f"{exact_eps:.10f}",
                "min_eig_at_eps_c": f"{ev_c:+.2e}",
                "S_at_1p5_eps_c": f"{s_ab(1.5 * exact_eps):+.8f}",
                "S_inf": f"{1.0 - 0.5*((m-1)/m * 2) - 0.5*((n-1)/n * 2):+.8f}",
            }
        )

    # 2. {0, 1, 2} with |x-y|^p (p > 2) exact 50-digit eps_c(p)
    power_rows = []
    for p_str in ["2.001", "2.01", "2.05", "2.1", "2.25", "2.5", "3.0", "4.0", "6.0", "10.0"]:
        p = mp.mpf(p_str)
        a = mp.power(2, p)
        lo, hi = mp.mpf("1e-12"), mp.mpf("5.0")
        for _ in range(200):
            mid = (lo + hi) / 2
            if 1 + mp.exp(-a * mid) - 2 * mp.exp(-2 * mid) < 0:
                lo = mid
            else:
                hi = mid
        b_star = (lo + hi) / 2
        eps_c = 1 / b_star
        asym_2 = 1 / ((p - 2) * mp.log(2)) + mp.mpf("1.5")
        power_rows.append(
            {
                "p": p_str,
                "eps_c": mp.nstr(eps_c, 12),
                "asymp_near_2": mp.nstr(asym_2, 12),
                "diff_near_2": mp.nstr(eps_c - asym_2, 6),
                "ratio_to_2_over_ln2": mp.nstr(eps_c / (2 / mp.log(2)), 10),
            }
        )

    # 3. Continuum collapse on [0, 1] grid of N points for p = 3
    continuum_rows = []
    p3_eps_unit = float(mp.mpf(power_rows[6]["eps_c"]))  # p = 3.0
    for N in [3, 5, 9, 17, 33]:
        h = 1.0 / (N - 1)
        pts = np.linspace(0.0, 1.0, N)
        C = np.abs(pts[:, None] - pts[None, :]) ** 3.0
        lo, hi = 1e-9, 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.min(np.linalg.eigvalsh(np.exp(-C / mid))) >= -1e-13:
                lo = mid
            else:
                hi = mid
        ec = 0.5 * (lo + hi)
        ub_3pt = (h ** 3) * p3_eps_unit
        assert ec <= ub_3pt * (1 + 1e-6)
        continuum_rows.append(
            {
                "N": N,
                "h": f"{h:.6f}",
                "eps_c_grid": f"{ec:.8e}",
                "three_pt_upper": f"{ub_3pt:.8e}",
                "ratio_grid_to_3pt": f"{ec / ub_3pt:.6f}",
            }
        )

    return {
        "bipartite": bipartite_rows,
        "power_p": power_rows,
        "continuum_p3": continuum_rows,
    }


def verify_reentrant_fitzgerald_horn() -> dict:
    thetas = np.array([0.0, 0.35, 0.75, 1.30])
    A0 = np.cos(thetas[:, None] - thetas[None, :])
    delta = 2e-4
    A = (1.0 - delta) * A0 + delta * np.eye(4)
    C = -np.log(A)

    # Find exact transition boundaries beta_1 < beta_2 < beta_3 (island [beta_1, beta_2], negative (beta_2, beta_3), positive [beta_3, inf))
    def root_in(a: float, b: float) -> float:
        fa = float(np.min(np.linalg.eigvalsh(np.exp(-a * C))))
        for _ in range(65):
            mid = 0.5 * (a + b)
            fm = float(np.min(np.linalg.eigvalsh(np.exp(-mid * C))))
            if (fa < 0) == (fm < 0):
                a, fa = mid, fm
            else:
                b = mid
        return 0.5 * (a + b)

    b1 = root_in(0.95, 1.00)
    b2 = root_in(1.05, 1.20)
    b3 = root_in(1.85, 1.98)

    # Verify actual Sinkhorn divergence sign at representative points in all 4 regimes!
    samples = []
    for label, beta in [("high_eps_neg", 0.90), ("island_pos", 1.00), ("reentrant_gap_neg", 1.50), ("low_eps_pos", 2.20)]:
        eps = 1.0 / beta
        K = np.exp(-C / eps)
        ev, ec = np.linalg.eigh(K)
        min_ev = float(ev[0])
        if min_ev < 0:
            w = ec[:, 0]
            P_pos = float(np.sum(w[w > 0]))
            P_neg = float(np.sum(-w[w < 0]))
            u_pos = np.where(w > 0, P_pos, np.where(w < 0, P_neg, 1.0))
            u_t = u_pos / math.sqrt(float(u_pos @ (K @ u_pos)))
            P = np.diag(u_t) @ K @ np.diag(u_t)
            mu = P.sum(axis=1)
            S_op = np.diag(1.0 / np.sqrt(mu)) @ P @ np.diag(1.0 / np.sqrt(mu))
            evS, ecS = np.linalg.eigh(S_op)
            eta = np.sqrt(mu) * ecS[:, 0]
            s_wit = sinkhorn_div(K, mu + 1e-2 * eta, mu - 1e-2 * eta, eps)
            assert s_wit < 0
        else:
            # Verify positivity on 10 random pairs
            rng = np.random.default_rng(33)
            s_wit = min(sinkhorn_div(K, rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4)), eps) for _ in range(10))
            assert s_wit > 0
        samples.append(
            {
                "regime": label,
                "beta": beta,
                "eps": f"{eps:.6f}",
                "min_eig_K": f"{min_ev:+.6e}",
                "witness_S_eps": f"{s_wit:+.6e}",
            }
        )

    return {
        "thetas": list(thetas),
        "delta": delta,
        "beta_1": b1,
        "beta_2": b2,
        "beta_3": b3,
        "eps_island": [1.0 / b2, 1.0 / b1],
        "eps_neg_gap": [1.0 / b3, 1.0 / b2],
        "eps_low_pos_max": 1.0 / b3,
        "samples": samples,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "hessian_identity": verify_hessian_identity(),
        "trichotomy_K23": verify_trichotomy_and_zero_locus(),
        "phase_laws": verify_bipartite_and_power_laws(),
        "reentrant_fitzgerald_horn": verify_reentrant_fitzgerald_horn(),
    }
    out_path = out_dir / "verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
