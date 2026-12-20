# Rank Collapse and Global Convergence of the Pavon–Ferrante Spectral Estimation Iteration

Companion code, Lean 4 algebraic certificates, and preprint manuscript for *"Rank Collapse and Global Convergence of the Pavon–Ferrante Spectral Estimation Iteration"* (preprint, not peer reviewed), addressing the global convergence conjectures of Ferrante, Ramponi, and Ticozzi (*IEEE Trans. Autom. Control*, 2011) and Baggio (*IEEE Trans. Autom. Control*, 2018) for the Pavon–Ferrante Kullback–Leibler spectral approximation algorithm (*IEEE Trans. Autom. Control*, 2006).

## Verification Status

| Claim / Result | Status | Scope & Independent Verification |
|---|---|---|
| **Lemma 1** (Exact complex $2\times 2$ closed-form reduction on $\mathcal{S}_2^+$) | `PROVEN BY HAND`, `CHECKED BY COMPUTER`, `CHECKED IN LEAN 4` | Residue integrals for $m_0, m_1$ proved by hand and checked against exact Riccati–Lyapunov updates to $2.3\times 10^{-15}$ on 40 random complex matrices; Cayley–Hamilton square root, $p$-independent complex off-diagonal & diagonal updates, unit trace, determinant product law, and real determinant factorization proved in Lean 4 (`RankCollapseCertificates.lean`). |
| **Theorem 1** (Disproof of FRT 2011 global/almost-global convergence & rank-1 repulsivity conjectures; sharp real threshold $c_{\mathrm{crit}}(a)$; open 3D trapping basin; rational certificate at $a=2/5$) | `PROVEN BY HAND`, `CHECKED BY COMPUTER`, `CHECKED IN LEAN 4` | Full proof by hand in Section 2; exact rational constants and all-$k$ geometric trapping induction (`trap_constants_exact`, `trap_induction_all_k`) proved in Lean 4; numerical basin, `diag(19/20, 1/20)` collapse, and $c_{\mathrm{crit}}(2/5)\approx -0.130230$ checked in `verify_pavon_ferrante.py`. |
| **Lemma 2 & Theorem 2** (Exact Courant–Fischer Schur-complement bound and universal $n$-dimensional rank-1 stability dichotomy) | `PROVEN BY HAND`, `CHECKED BY COMPUTER`, `CHECKED IN LEAN 4` | Full proof by hand in Section 3; scalar Schur quadratic-form identity and $D_\mu$-cancellation identity proved in Lean 4; Courant–Fischer bound checked with 0/600 violations in Python. |
| **Corollary 1** (Existence of attracting suboptimal rank-1 traps in every dimension $n\ge 2$) | `PROVEN BY HAND`, `CHECKED BY COMPUTER` | Full proof by hand via AR(1) priors on the $n$-state shift filter; verified explicitly at $n=3$ ($r=0.8$) and $n=4$ ($r=0.9$) in Python. |
| **Proposition 1** (Collapse from canonical initialization $\Lambda_0 = \frac{1}{3}I_3$ for poles $\{0,-4/5,1/2\}$ and $\Psi_\theta = 1 + \frac{24}{25}\cos\theta$) | `CHECKED BY COMPUTER` | Verified via exact Riccati–Lyapunov updates (`verify_pavon_ferrante.py`, Suite 3): plain iteration collapses to a rank-2 fixed point with $S_{\ker}\approx 0.8101 < 1$, $\|M-I\|_F\approx 0.1901$, and strict dual gap $\Delta J \approx 3.98\times 10^{-5} > 0$, while max-det recentering reaches $\|M-I\|_F < 10^{-12}$. |
| **Lemmas 3–5, Theorem 3 & Corollary 2** (Unconditional global convergence of max-det recentered iteration $\mathcal{R}\circ\Theta$ and periodic recentering $\mathcal{R}\circ\Theta^m$ to $\hat\Lambda_{\mathrm{md}}\in\mathcal{L}_+^\circ$) | `PROVEN BY HAND`, `CHECKED BY COMPUTER`, `CHECKED IN LEAN 4` (algebraic core only) | Full proof by hand in Section 4 (Riccati positivity lower bound on $\mathcal{M}$, Fatou determinant blow-up on $\mathcal{N}$, uniform determinant floor $\gamma_{\min}>0$, compactness, and zero-dissipation lemma); Frobenius expansion of Lemma 5 checked in Lean 4; stress-tested on 36/36 random $n\in\{2,3,4\}$ systems (max $\|M-I\|_F < 10^{-10}$) plus $\varepsilon=10^{-8}$ starts near $\mathcal{N}$ in Python. |

### Explicit Lean 4 Scope
The Lean 4 file [lean/RankCollapseCertificates.lean](lean/RankCollapseCertificates.lean) compiles in pure core Lean 4.36.0 with zero external dependencies, zero `sorry`, and standard axioms `[propext, Classical.choice, Quot.sound]` only. It **does** formalize all 13 algebraic and inductive cores listed above (Cayley–Hamilton square-root identities, complex $2\times 2$ $p$-independent update identities, unit trace, determinant product law, real determinant factorization, exact rational constants and all-$k$ trapping induction at $a=2/5$, scalar Schur quadratic-form and $D_\mu$-cancellation identities, and the Frobenius expansion). It **does not** formalize the analytic steps (Poisson/residue integral evaluations, Fatou's lemma, Riccati spectral factorization, Weyl/Courant–Fischer spectral theory over $\mathbb{C}^n$, or compactness/continuity on $\mathcal{S}_n$), which are proved by hand in [paper/pavon_ferrante_convergence.pdf](paper/pavon_ferrante_convergence.pdf).

## Repository Contents

- [paper/pavon_ferrante_convergence.tex](paper/pavon_ferrante_convergence.tex) & [paper/pavon_ferrante_convergence.pdf](paper/pavon_ferrante_convergence.pdf): Self-contained manuscript (preprint, not peer reviewed).
- [code/verify_pavon_ferrante.py](code/verify_pavon_ferrante.py): Clean-room Python verification suite (exact Newton–Kleinman Riccati + discrete Lyapunov updates, zero frequency-grid discretization for $\Theta$).
- [lean/RankCollapseCertificates.lean](lean/RankCollapseCertificates.lean): Pure core Lean 4.36.0 algebraic and rational-induction certificates.

## Reproducing the Verification

```bash
# Python verification (requires numpy, scipy)
python code/verify_pavon_ferrante.py

# Lean 4.36.0 verification (zero external dependencies)
lean lean/RankCollapseCertificates.lean
```

## Disclosure

AI tools were used to assist with the computations, verification code, and drafting. The author takes full responsibility for the content.

## Author & License

- **Author:** Nathan Orlando Gowda, Digital Business Study Program, Faculty of Economics and Business, Universitas Padjadjaran, Sumedang, Indonesia (`nathan25002@mail.unpad.ac.id`, ORCID: `0009-0008-6953-8905`).
- **License:** MIT (see [LICENSE](LICENSE)).
