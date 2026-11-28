# The Exact Schoenberg--Feydy Positivity Trichotomy, Flat Zero-Loci, and Critical Regularization Phase Transitions of Sinkhorn Divergences

Reproducible computational companion to:

> **Lluis Eriksson**, *The Exact Schoenberg--Feydy Positivity Trichotomy, Flat Zero-Loci, and Critical Regularization Phase Transitions of Sinkhorn Divergences* (2026).

## Main Results Verified

1. **Exact Diagonal Hessian (Theorem 1):** For every symmetric cost $C = C^\top \in \mathbb{R}^{n\times n}$, $\varepsilon > 0$, $\mu \in \Delta_n^+$, and $\eta \in \mathbf{1}^\perp$,
   $$\left.\frac{d^2}{dt^2}\right|_{t=0} S_\varepsilon(\mu + t\eta, \mu - t\eta) = 4\varepsilon\, \tilde{\eta}^\top \frac{S_\mu}{I - S_\mu^2}\, \tilde{\eta}.$$
2. **Exact Schoenberg--Feydy Positivity Trichotomy (Theorem 2):**
   - $S_\varepsilon(\alpha, \beta) > 0\;\forall\alpha\neq\beta \iff K_\varepsilon \succ 0$;
   - $S_\varepsilon \ge 0$ with non-trivial zero-locus $\{u_\alpha - u_\beta \in \ker K_\varepsilon\} \iff K_\varepsilon \succeq 0$ singular;
   - $\inf S_\varepsilon < 0 \iff \lambda_{\min}(K_\varepsilon) < 0$.
3. **Schoenberg Universal Positivity, Complete Bipartite Thresholds & Continuum Collapse (Theorem 3):** $S_\varepsilon \ge 0\;\forall\varepsilon>0 \iff C$ is conditionally negative definite; $\varepsilon_c(K_{m,n}) = 2 / \log((m-1)(n-1))$; on $[0, L]$ with $|x-y|^p$ ($p > 2$), $S_\varepsilon$ attains strictly negative values for *every* $\varepsilon > 0$.
4. **Additive Positivity Semigroup & FitzGerald--Horn Re-Entrant Islands (Theorem 4):** $\mathcal{B}_+(C) = \{\beta > 0 : S_{1/\beta} \ge 0\}$ is a closed additive subsemigroup of $(0, \infty)$ that can be disconnected for every $n \ge 4$, exhibiting open high-temperature positivity islands separated from the low-temperature positive phase by a re-entrant negative gap.

## Reproduction

```bash
python scripts/verify_sinkhorn.py
python scripts/make_figures.py
pytest -q tests/test_sinkhorn.py
```

## License

- Manuscript: `CC-BY-4.0`
- Code and verification artifacts: `MIT`
