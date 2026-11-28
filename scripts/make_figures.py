"""
Generate publication-grade vector PDF figures for Track F:
  fig1_trichotomy_k23.pdf
  fig2_power_reentrant.pdf
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

mp.mp.dps = 35

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.7,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)


def make_fig1(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"wspace": 0.28})

    # Left panel: S_eps(mu_A, mu_B) on K_{m,n} crossing zero at exact 2 / log((m-1)(n-1))
    eps_vals = np.linspace(0.35, 6.0, 300)
    specs = [
        (2, 2, "#0f766e", "--", r"$K_{2,2} = C_4$ (CND, $\varepsilon_c = \infty$)"),
        (2, 3, "#1d4ed8", "-", r"$K_{2,3}$ ($\varepsilon_c = 2/\log 2 \approx 2.885$)"),
        (2, 4, "#7c3aed", "-.", r"$K_{2,4}$ ($\varepsilon_c = 2/\log 3 \approx 1.820$)"),
        (3, 3, "#dc2626", "-", r"$K_{3,3}$ ($\varepsilon_c = 1/\log 2 \approx 1.443$)"),
        (4, 4, "#b45309", ":", r"$K_{4,4}$ ($\varepsilon_c = 1/\log 3 \approx 0.910$)"),
    ]
    for m, n, col, ls, lbl in specs:
        u = np.exp(-2.0 / eps_vals)
        s = 1.0 + 0.5 * eps_vals * np.log(((1 + (m - 1) * u) / m) * ((1 + (n - 1) * u) / n))
        ax1.plot(eps_vals, s, color=col, ls=ls, lw=1.9, label=lbl)
        if (m - 1) * (n - 1) >= 2:
            ec = 2.0 / math.log((m - 1) * (n - 1))
            ax1.scatter([ec], [0.0], s=34, color="white", edgecolors=col, linewidths=1.6, zorder=6)

    ax1.axhline(0.0, color="#334155", lw=0.9, ls="-")
    ax1.axhspan(-0.55, 0.0, color="#dc2626", alpha=0.06)
    ax1.set_xlim(0.35, 6.0)
    ax1.set_ylim(-0.48, 0.85)
    ax1.set_xlabel(r"Entropic regularization parameter $\varepsilon$")
    ax1.set_ylabel(r"Sinkhorn divergence $S_\varepsilon(\mu_A, \mu_B)$")
    ax1.set_title(r"(a) Exact Positivity Breakdown on $K_{m,n}$")
    ax1.grid(True, ls=":", lw=0.5, alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.4)

    # Right panel: K_{2,3} simultaneous zero crossing of lambda_min(K_eps), lambda_min(S_mu), and diagonal curvature
    C = np.array(
        [[0, 2, 1, 1, 1], [2, 0, 1, 1, 1], [1, 1, 0, 2, 2], [1, 1, 2, 0, 2], [1, 1, 2, 2, 0]],
        dtype=float,
    )
    ec23 = 2.0 / math.log(2.0)
    es = np.linspace(1.2, 5.5, 220)
    lam_K, lam_S, curv_scaled = [], [], []
    for e in es:
        K = np.exp(-C / e)
        ev, ec = np.linalg.eigh(K)
        lam_K.append(float(ev[0]))
        # Use uniform balanced scaling u = (3, 3, 2, 2, 2) which is orthogonal to the K_{2,3} bipartite mode!
        u = np.array([3.0, 3.0, 2.0, 2.0, 2.0])
        u /= math.sqrt(float(u @ (K @ u)))
        P = np.diag(u) @ K @ np.diag(u)
        mu = P.sum(axis=1)
        S_op = np.diag(1.0 / np.sqrt(mu)) @ P @ np.diag(1.0 / np.sqrt(mu))
        ls_min = float(np.min(np.linalg.eigvalsh(S_op)))
        lam_S.append(ls_min)
        curv_scaled.append(ls_min / (1.0 - ls_min ** 2))

    ax2.plot(es, lam_K, color="#1d4ed8", lw=2.0, label=r"$\lambda_{\min}(K_\varepsilon)$ (Gibbs kernel)")
    ax2.plot(es, lam_S, color="#dc2626", lw=2.0, ls="--", label=r"$\lambda_{\min}(S_\mu)$ (Sinkhorn operator)")
    ax2.plot(es, curv_scaled, color="#0f766e", lw=1.6, ls=":", label=r"$\lambda_{\min}(S_\mu)/(1-\lambda_{\min}(S_\mu)^2)$")
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.axvline(ec23, color="#64748b", lw=1.1, ls="-.")
    ax2.scatter([ec23], [0.0], s=44, color="white", edgecolors="#1e293b", linewidths=1.6, zorder=6)
    ax2.axvspan(1.2, ec23, color="#2563eb", alpha=0.05)
    ax2.axvspan(ec23, 5.5, color="#dc2626", alpha=0.05)
    ax2.text(ec23 - 0.14, 0.19, r"$S_\varepsilon > 0$", color="#1d4ed8", ha="right", fontsize=8.8)
    ax2.text(ec23 + 0.14, 0.19, r"$\inf S_\varepsilon < 0$", color="#b91c1c", ha="left", fontsize=8.8)
    ax2.text(ec23 + 0.14, 0.10, r"$\varepsilon_c = \frac{2}{\log 2}$", color="#334155", fontsize=8.6)
    ax2.set_xlim(1.2, 5.5)
    ax2.set_ylim(-0.10, 0.25)
    ax2.set_xlabel(r"Entropic regularization parameter $\varepsilon$")
    ax2.set_ylabel(r"Minimum eigenvalue / normalized curvature")
    ax2.set_title(r"(b) Simultaneous Trichotomy Transition on $K_{2,3}$")
    ax2.grid(True, ls=":", lw=0.5, alpha=0.55)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_fig2(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"wspace": 0.28})

    # Left panel: Super-quadratic |x-y|^p phase curve eps_c(p) on {0,1,2} + two exact asymptotics
    ps = np.concatenate([np.geomspace(2.02, 2.5, 45), np.linspace(2.55, 8.0, 55)])
    ecs = []
    for p in ps:
        a = 2.0 ** p
        lo, hi = 1e-10, 5.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if 1.0 + math.exp(-a * mid) - 2.0 * math.exp(-2.0 * mid) < 0:
                lo = mid
            else:
                hi = mid
        ecs.append(1.0 / (0.5 * (lo + hi)))
    ecs = np.array(ecs)
    asym_lo = 1.0 / ((ps - 2.0) * math.log(2.0)) + 1.5
    lim_hi = 2.0 / math.log(2.0)

    ax1.fill_between(ps, 0.0, ecs, color="#2563eb", alpha=0.08, label=r"Positive phase $S_\varepsilon > 0$ on $\{0,1,2\}$")
    ax1.plot(ps, ecs, color="#1d4ed8", lw=2.1, label=r"Exact threshold $\varepsilon_c(p)$")
    ax1.plot(ps, asym_lo, color="#dc2626", lw=1.6, ls="--", label=r"Asymptotic $\frac{1}{(p-2)\log 2}+\frac{3}{2}$")
    ax1.axhline(lim_hi, color="#0f766e", lw=1.4, ls=":", label=r"Large-$p$ limit $2/\log 2$")
    ax1.set_yscale("log")
    ax1.set_xlim(2.0, 8.0)
    ax1.set_ylim(1.5, 100.0)
    ax1.set_xlabel(r"Cost exponent $p > 2$ in $c(x,y) = |x-y|^p$")
    ax1.set_ylabel(r"Critical regularization $\varepsilon_c(p)$ (log scale)")
    ax1.set_title(r"(a) Super-Quadratic Phase Curve on $\{0, 1, 2\}$")
    ax1.grid(True, which="both", ls=":", lw=0.5, alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.6)

    # Right panel: FitzGerald-Horn re-entrant positivity island on n = 4
    thetas = np.array([0.0, 0.35, 0.75, 1.30])
    A0 = np.cos(thetas[:, None] - thetas[None, :])
    delta = 2e-4
    A = (1.0 - delta) * A0 + delta * np.eye(4)
    C = -np.log(A)
    betas = np.linspace(0.92, 2.25, 360)
    evs = np.array([float(np.min(np.linalg.eigvalsh(np.exp(-b * C)))) for b in betas])

    ax2.plot(betas, evs * 1e3, color="#1d4ed8", lw=2.0, label=r"$10^3\,\lambda_{\min}(K_{1/\beta})$")
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.fill_between(betas, 0.0, evs * 1e3, where=(evs >= 0), color="#16a34a", alpha=0.22, label=r"Positive-definite ($S_{1/\beta} > 0$)")
    ax2.fill_between(betas, 0.0, evs * 1e3, where=(evs < 0), color="#dc2626", alpha=0.16, label=r"Indefinite ($\inf S_{1/\beta} < 0$)")
    ax2.annotate(
        "Re-entrant\nisland",
        xy=(1.025, 0.14),
        xytext=(1.38, 0.68),
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.2},
        fontsize=8.3,
        color="#15803d",
        ha="center",
    )
    ax2.annotate(
        "Negative gap\n(re-entrant failure)",
        xy=(1.50, -0.92),
        xytext=(1.55, -1.85),
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.2},
        fontsize=8.1,
        color="#b91c1c",
        ha="center",
    )
    ax2.set_xlim(0.92, 2.25)
    ax2.set_ylim(-2.4, 2.0)
    ax2.set_xlabel(r"Inverse regularization $\beta = 1/\varepsilon$")
    ax2.set_ylabel(r"Scaled min eigenvalue $10^3\,\lambda_{\min}(K_{1/\beta})$")
    ax2.set_title("(b) FitzGerald\u2013Horn Re-Entrant Positivity Island ($n=4$)")
    ax2.grid(True, ls=":", lw=0.5, alpha=0.55)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    fig_dir = Path(__file__).resolve().parent.parent / "paper" / "figures"
    make_fig1(fig_dir / "fig1_trichotomy_k23.pdf")
    make_fig2(fig_dir / "fig2_power_reentrant.pdf")
    print("Generated figures in", fig_dir)


if __name__ == "__main__":
    main()
