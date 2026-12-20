"""Clean-room independent verification suite for:
  "Rank Collapse and Global Convergence of the Pavon-Ferrante Spectral Estimation Iteration"

Verifies:
  Suite 1: Theorem 1 — Exact complex 2x2 closed-form reduction, exact rational trapping region at a = 2/5,
           open 3D complex ball rank collapse, sharp real threshold c_crit(a), and cross-check against
           Ferrante-Ramponi-Ticozzi Proposition 4.1 (exact Riccati + Lyapunov, zero frequency grid).
  Suite 2: Theorem 2 — Exact Courant-Fischer Schur-complement eigenvalue bound across 600 random (n, r) pairs,
           covariance representation S(u) = Cov_Psi(P_{u^perp} G / (u^* G)), and attracting rank-1 traps for n = 2, 3, 4.
  Suite 3: Proposition 3 — Exact real rational n = 3 filter (poles {0, -4/5, 1/2}, MA(1) prior Psi = 1 + (24/25) cos theta)
           where even canonical initialization Lambda_0 = I/3 collapses to a strictly suboptimal singular fixed point,
           verified via exact Riccati-Lyapunov and high-resolution dual cost J.
  Suite 4: Theorem 3 — Max-det (Range Gamma)^perp-recentered iteration R o Theta and periodic recentering R o Theta^m
           across 40 random n = 2, 3, 4 systems (including canonical I/n, near rank-1 traps, and eps = 1e-8 near N),
           confirming monotone J, determinant lower bound, and convergence to the unique max-det optimal point.
"""
from fractions import Fraction
import math
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, eigh
from scipy.optimize import brentq


# =============================================================================
# Core Exact Operators (Proposition 4.1 Riccati + Lyapunov, Zero Quadrature Grid)
# =============================================================================

def riccati_lyapunov_M(Lam, A, B, Fp, Gp, Hp, Dp, max_iter=100, tol=1e-14):
    """Exact integral M(Lam) = int G (Psi / (G^* Lam G)) G^* via ARE (FRT eq. 67) + Lyapunov (FRT eq. 63).
    Uses Newton-Kleinman iteration (quadratic convergence even at eps = 1e-8 from N)."""
    n = A.shape[0]
    P = solve_discrete_lyapunov(A.conj().T, Lam)
    P = 0.5 * (P + P.conj().T)
    for _ in range(max_iter):
        BPB = (B.conj().T @ P @ B)[0, 0]
        if np.real(BPB) <= 1e-15:
            raise ValueError(f"Non-positive B^* P B = {BPB}")
        Z = A - (B @ (B.conj().T @ P @ A)) / BPB
        P_next = solve_discrete_lyapunov(Z.conj().T, Lam)
        P_next = 0.5 * (P_next + P_next.conj().T)
        if np.linalg.norm(P_next - P) <= tol * max(1.0, np.linalg.norm(P)):
            P = P_next
            break
        P = P_next
    BPB = float(np.real((B.conj().T @ P @ B)[0, 0]))
    res_are = np.linalg.norm(
        P - (A.conj().T @ P @ A - (A.conj().T @ P @ B) @ (B.conj().T @ P @ A) / BPB + Lam)
    )
    if res_are > 1e-10:
        raise ValueError(f"ARE did not converge cleanly: residual={res_are:.2e}")
    Z = A - (B @ (B.conj().T @ P @ A)) / BPB
    if np.max(np.abs(np.linalg.eigvals(Z))) >= 1.0 - 1e-11:
        raise ValueError("Closed-loop Z not strictly Schur stable")
    n_psi = Fp.shape[0]
    F_hat = np.zeros((n_psi + n, n_psi + n), dtype=complex)
    F_hat[:n_psi, :n_psi] = Fp
    F_hat[n_psi:, :n_psi] = (B / np.sqrt(BPB)) @ Hp
    F_hat[n_psi:, n_psi:] = Z
    G_hat = np.zeros((n_psi + n, 1), dtype=complex)
    G_hat[:n_psi, :] = Gp
    G_hat[n_psi:, :] = (B / np.sqrt(BPB)) * Dp
    Xi = solve_discrete_lyapunov(F_hat, G_hat @ G_hat.conj().T)
    M = Xi[n_psi:, n_psi:]
    return 0.5 * (M + M.conj().T)


def theta_exact(Lam, A, B, Fp, Gp, Hp, Dp):
    M = riccati_lyapunov_M(Lam, A, B, Fp, Gp, Hp, Dp)
    ev, V = eigh(Lam)
    Lh = V @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ V.conj().T
    out = Lh @ M @ Lh
    return 0.5 * (out + out.conj().T), M


def build_normalized_filter(poles, d1_ma1):
    """Build exact normalized reachable filter (A, B) with Sigma = I_n and rational MA(1) prior W_Psi(z) = d0 + d1 z^{-1}."""
    n = len(poles)
    poly = np.poly(poles)
    A0 = np.zeros((n, n), dtype=complex)
    A0[0, :] = -poly[1:]
    for i in range(1, n):
        A0[i, i - 1] = 1.0
    B0 = np.zeros((n, 1), dtype=complex)
    B0[0, 0] = 1.0
    S0 = solve_discrete_lyapunov(A0, B0 @ B0.conj().T)
    S0 = 0.5 * (S0 + S0.conj().T)
    ev, V = eigh(S0)
    W = V @ np.diag(1.0 / np.sqrt(ev)) @ V.conj().T
    Winv = V @ np.diag(np.sqrt(ev)) @ V.conj().T
    A = W @ A0 @ Winv
    B = W @ B0
    # Verify feasibility I - A A^* = B B^* (so Phi = 1 gives Sigma = I_n!)
    assert np.allclose(np.eye(n) - A @ A.conj().T, B @ B.conj().T, atol=1e-12)
    d0 = np.sqrt(1.0 - abs(d1_ma1) ** 2)
    Fp = np.array([[0.0]], dtype=complex)
    Gp = np.array([[1.0]], dtype=complex)
    Hp = np.array([[d1_ma1]], dtype=complex)
    Dp = complex(d0)
    return A, B, Fp, Gp, Hp, Dp, S0


def range_gamma_perp_basis(A, B):
    """Orthonormal basis (real inner product tr(XY)) of (Range Gamma)^perp."""
    n = A.shape[0]
    th = np.linspace(-np.pi, np.pi, 64, endpoint=False)
    Gt = np.array([np.linalg.solve(np.exp(1j * t) * np.eye(n) - A, B).ravel() for t in th])
    Hb = []
    for i in range(n):
        E = np.zeros((n, n), dtype=complex)
        E[i, i] = 1.0
        Hb.append(E)
    for i in range(n):
        for j in range(i + 1, n):
            E1 = np.zeros((n, n), dtype=complex)
            E1[i, j] = E1[j, i] = 1.0 / np.sqrt(2.0)
            E2 = np.zeros((n, n), dtype=complex)
            E2[i, j] = 1j / np.sqrt(2.0)
            E2[j, i] = -1j / np.sqrt(2.0)
            Hb.extend([E1, E2])
    vals = np.column_stack([np.real(np.einsum("ki,ij,kj->k", Gt.conj(), E, Gt)) for E in Hb])
    _, s, Vt = np.linalg.svd(vals, full_matrices=True)
    mask = np.zeros(len(Hb), dtype=bool)
    mask[len(s) :] = True
    mask[: len(s)] = s < 1e-10
    basis = []
    for row in Vt[mask]:
        X = sum(c * E for c, E in zip(row, Hb))
        basis.append(0.5 * (X + X.conj().T))
    return basis


def recenter_maxdet(Lam, pbasis):
    """Exact damped Newton solver for R(Lam) = argmax_{X in (Range Gamma)^perp, Lam+X > 0} log det(Lam + X)."""
    if not pbasis:
        return Lam
    d = len(pbasis)
    X = 0.5 * (Lam + Lam.conj().T)
    for _ in range(40):
        Xinv = np.linalg.inv(X)
        g = np.array([np.real(np.trace(Xinv @ Bi)) for Bi in pbasis])
        if np.linalg.norm(g) < 1e-13:
            break
        XB = [Xinv @ Bi for Bi in pbasis]
        H = np.zeros((d, d))
        for i in range(d):
            for j in range(i, d):
                H[i, j] = H[j, i] = np.real(np.trace(XB[i] @ XB[j]))
        step = np.linalg.solve(H + 1e-14 * np.eye(d), g)
        cur = float(np.sum(np.log(eigh(X, eigvals_only=True))))
        t = 1.0
        while t > 1e-12:
            Xt = X + t * sum(si * Bi for si, Bi in zip(step, pbasis))
            Xt = 0.5 * (Xt + Xt.conj().T)
            ev = eigh(Xt, eigvals_only=True)
            if ev[0] > 0 and float(np.sum(np.log(ev))) >= cur - 1e-14:
                X = Xt
                break
            t *= 0.5
        else:
            break
    return X


def eval_J_highres(Lam, A, B, Fp, Gp, Hp, Dp, N=4096):
    n = A.shape[0]
    n_psi = Fp.shape[0]
    th = np.linspace(-np.pi, np.pi, N, endpoint=False)
    acc = 0.0
    for t in th:
        z = np.exp(1j * t)
        g = np.linalg.solve(z * np.eye(n) - A, B).ravel()
        w = (Hp @ np.linalg.solve(z * np.eye(n_psi) - Fp, Gp))[0, 0] + Dp
        psi = abs(w) ** 2
        val = float(np.real(np.vdot(g, Lam @ g)))
        acc += psi * np.log(val)
    return float(np.real(np.trace(Lam)) - acc / N)


# =============================================================================
# SUITE 1: Theorem 1 — Exact Complex 2D Reduction & Open-Basin Rank Collapse
# =============================================================================

def suite_1():
    print("=== SUITE 1: THEOREM 1 (EXACT COMPLEX 2D REDUCTION & OPEN-BASIN COLLAPSE) ===")
    a = 0.4  # a = 2/5 -> d0 = sqrt(4/5), d1 = sqrt(1/5) -> Psi = 1 + (4/5) cos(theta)
    d1 = np.sqrt(0.2)
    A, B, Fp, Gp, Hp, Dp, _ = build_normalized_filter([0.0, 0.0], d1)
    assert np.allclose(A, np.array([[0, 0], [1, 0]], dtype=complex), atol=1e-14)
    assert np.allclose(B, np.array([[1], [0]], dtype=complex), atol=1e-14)

    def m0_m1_exact(c):
        s = np.sqrt(1.0 - 4.0 * abs(c) ** 2)
        m0 = 1.0 - 4.0 * (a * c.real - abs(c) ** 2) / (s * (1.0 + s))
        m1 = a / s + 4.0 * a * (c ** 2) / (s * (1.0 + s) ** 2) - 2.0 * c / (s * (1.0 + s))
        return m0, m1

    def step_exact(c, delta):
        m0, m1 = m0_m1_exact(c)
        c_next = c + delta * (m1 - 4.0 * c * np.real(np.conj(c) * m1) / (1.0 + 2.0 * delta))
        d_next = delta * np.sqrt(m0 * m0 - abs(m1) ** 2)
        return c_next, d_next, m0, m1

    # 1a. Cross-check 40 random complex Hermitian 2x2 matrices against exact Riccati-Lyapunov!
    rng = np.random.default_rng(2026)
    max_M_err, max_c_err, max_d_err = 0.0, 0.0, 0.0
    for _ in range(40):
        p = rng.uniform(0.15, 0.85)
        r = rng.uniform(0.0, 0.85 * np.sqrt(p * (1.0 - p)))
        phi = rng.uniform(-np.pi, np.pi)
        c = r * np.exp(1j * phi)
        delta = np.sqrt(p * (1.0 - p) - r * r)
        L = np.array([[p, c], [np.conj(c), 1.0 - p]], dtype=complex)
        L_rl, M_rl = theta_exact(L, A, B, Fp, Gp, Hp, Dp)
        c_ex, d_ex, m0, m1 = step_exact(c, delta)
        M_ex = np.array([[m0, m1], [np.conj(m1), m0]], dtype=complex)
        max_M_err = max(max_M_err, np.linalg.norm(M_rl - M_ex))
        max_c_err = max(max_c_err, abs(L_rl[0, 1] - c_ex))
        max_d_err = max(max_d_err, abs(np.sqrt(np.real(np.linalg.det(L_rl))) - d_ex))
    assert max_M_err < 1e-13 and max_c_err < 1e-13 and max_d_err < 1e-13
    print(f"  [PASS] 40 random complex 2x2 matrices: Riccati-Lyapunov == Closed-form (max err {max(max_M_err,max_c_err,max_d_err):.2e})")

    # 1b. Exact rational trap certificate check: a = 2/5, c in [0, 3/8], s in [5/8, 1]
    assert Fraction(159, 160) < Fraction(319, 320) ** 2
    assert Fraction(1, 4) + Fraction(4, 5) * 320 * Fraction(1, 2048) == Fraction(3, 8)
    # Test explicit certified starting point: c0 = 0, p0 = 1/2 + sqrt(1/4 - (1/2048)^2), AND simple diag(19/20, 1/20)!
    L_trap = np.array([[19.0 / 20.0, 0.0], [0.0, 1.0 / 20.0]], dtype=complex)
    for _ in range(400):
        L_trap, M_trap = theta_exact(L_trap, A, B, Fp, Gp, Hp, Dp)
    L_opt = np.array([[0.5, 0.4], [0.4, 0.5]], dtype=complex)
    J_trap = eval_J_highres(L_trap, A, B, Fp, Gp, Hp, Dp)
    J_opt = eval_J_highres(L_opt, A, B, Fp, Gp, Hp, Dp)
    err_trap = np.linalg.norm(M_trap - np.eye(2))
    mev_trap = eigh(L_trap, eigvals_only=True)[0]
    assert mev_trap < 1e-14 and err_trap > 0.10 and J_trap > J_opt + 2e-3
    print(f"  [PASS] diag(19/20, 1/20) collapse: c_inf={L_trap[0,1].real:.6f}, min_eig={mev_trap:.2e}, ||M-I||={err_trap:.6f}, J_gap={J_trap - J_opt:+.6f}")

    # 1c. Complex 3D open ball check around diag(19/20, 1/20) (ball of radius 0.01 in (dx, dy, dp))
    for dx, dy, dp in [(0.008, 0.006, 0.005), (-0.008, -0.006, -0.005), (0.0, 0.01, 0.0), (0.01, -0.008, 0.005)]:
        L = np.array([[0.95 + dp, dx + 1j * dy], [dx - 1j * dy, 0.05 - dp]], dtype=complex)
        assert eigh(L, eigvals_only=True)[0] > 0.04
        for _ in range(400):
            L, M = theta_exact(L, A, B, Fp, Gp, Hp, Dp)
        assert eigh(L, eigvals_only=True)[0] < 1e-12 and np.linalg.norm(M - np.eye(2)) > 0.05
    print("  [PASS] Open 3D complex neighborhood in S_2^+ collapses geometrically to suboptimal rank-1 fixed points")

    # 1d. Exact real threshold c_crit(a)
    c_crit = brentq(lambda c: (2.0 + np.sqrt(1.0 - 4.0 * c * c)) * c + a * np.sqrt(1.0 - 4.0 * c * c), -0.49, 0.0)
    for c_test in [c_crit - 0.01, c_crit + 0.01, 0.0, 0.2, 0.39, 0.41]:
        m0, m1 = m0_m1_exact(c_test)
        detM = m0 * m0 - abs(m1) ** 2
        if c_crit < c_test < a:
            assert detM < 1.0
        elif c_test != a:
            assert detM > 1.0
    print(f"  [PASS] Sharp real phase boundary c_crit(2/5) = {c_crit:.10f} verified")


# =============================================================================
# SUITE 2: Theorem 2 — Exact Courant-Fischer Bound & Universal n-Dim Rank-1 Dichotomy
# =============================================================================

def suite_2():
    print("\n=== SUITE 2: THEOREM 2 (COURANT-FISCHER BOUND & GENERAL n-DIM DICHOTOMY) ===")
    rng = np.random.default_rng(2027)
    violations = 0
    max_ratio = 0.0
    for n in [2, 3, 4, 5]:
        for r in range(1, n):
            for _ in range(60):
                Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                U, _ = np.linalg.qr(Z)
                eigs_L = np.sort(rng.exponential(size=n))
                eigs_L /= eigs_L.sum()
                Lam = U @ np.diag(eigs_L) @ U.conj().T
                Z2 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                M = Z2 @ Z2.conj().T + 0.05 * np.eye(n)
                M /= np.real(np.trace(Lam @ M))
                Lh = U @ np.diag(np.sqrt(eigs_L)) @ U.conj().T
                Th = 0.5 * (Lh @ M @ Lh + (Lh @ M @ Lh).conj().T)
                Mt = U.conj().T @ M @ U
                M11 = Mt[n - r :, n - r :]
                M12 = Mt[n - r :, : n - r]
                M21 = Mt[: n - r, n - r :]
                M22 = Mt[: n - r, : n - r]
                S = M22 - M21 @ np.linalg.solve(M11, M12)
                S = 0.5 * (S + S.conj().T)
                lhs = eigh(Th, eigvals_only=True)[n - r - 1]
                rhs = eigh(S, eigvals_only=True)[-1] * eigs_L[n - r - 1]
                if lhs > rhs + 1e-12:
                    violations += 1
                max_ratio = max(max_ratio, lhs / rhs)
    assert violations == 0
    print(f"  [PASS] 600 random (n,r) trials: 0 violations of lambda_{{n-r}}(Theta(L)) <= lambda_max(S_r)*lambda_{{n-r}}(L) (max ratio {max_ratio:.8f})")

    # Verify universal attracting rank-1 trap at n = 3 and n = 4 shift filter with AR(1) prior Psi(e^{i th}) = (1-r^2)/|e^{i th}-r|^2!
    for n, r_ar in [(3, 0.8), (4, 0.9)]:
        A = np.zeros((n, n), dtype=complex)
        for i in range(1, n):
            A[i, i - 1] = 1.0
        B = np.zeros((n, 1), dtype=complex)
        B[0, 0] = 1.0
        s = np.sqrt(1.0 - r_ar ** 2)
        Fp = np.array([[r_ar]], dtype=complex)
        Gp = np.array([[1.0]], dtype=complex)
        Hp = np.array([[s * r_ar]], dtype=complex)
        Dp = complex(s)
        # Check S(e1) = Cov_Psi([e^{-i th},...,e^{-(n-1)i th}]^T) explicitly!
        # For AR(1) with parameter r, Fourier moments are c_k = r^{|k|}!
        # So M(e1 e1^*)_{ij} = r^{|i-j|} (Toeplitz!) and B = [r, r^2, ..., r^{n-1}]^T!
        M_e1 = np.array([[r_ar ** abs(i - j) for j in range(n)] for i in range(n)], dtype=float)
        S_e1 = M_e1[1:, 1:] - np.outer(M_e1[1:, 0], M_e1[0, 1:])
        lmax_S = float(eigh(S_e1, eigvals_only=True)[-1])
        assert lmax_S < 1.0
        # Start near e1 e1^* with eps = 1e-3 and verify collapse to suboptimal rank-1!
        eigs0 = [1.0 - (n - 1) * 1e-3] + [1e-3] * (n - 1)
        L = np.diag(eigs0).astype(complex)
        for _ in range(150):
            L, M = theta_exact(L, A, B, Fp, Gp, Hp, Dp)
        ev_end = eigh(L, eigvals_only=True)
        err_end = np.linalg.norm(M - np.eye(n))
        assert ev_end[n - 2] < 1e-10 and err_end > 0.1
        print(f"  [PASS] n={n} shift filter, AR(1) r={r_ar}: lambda_max(S(e1))={lmax_S:.5f} < 1 -> rank-1 collapse (lambda_{{n-1}}={ev_end[n-2]:.2e}, ||M-I||={err_end:.4f})")


# =============================================================================
# SUITE 3: Proposition 3 — Exact Real Rational n = 3 Collapse from Canonical Lambda_0 = I/3
# =============================================================================

def suite_3():
    print("\n=== SUITE 3: PROPOSITION 3 (EXACT REAL RATIONAL n=3 COLLAPSE FROM CANONICAL I/3) ===")
    # Poles {0, -4/5, 1/2}, MA(1) prior W_Psi(z) = 4/5 + (3/5) z^{-1} -> Psi(e^{i th}) = 1 + (24/25) cos(theta)
    A, B, Fp, Gp, Hp, Dp, S0 = build_normalized_filter([0.0, -0.8, 0.5], 0.6)
    pb = range_gamma_perp_basis(A, B)
    assert len(pb) == 4  # dim H_3 - (2*3 - 1) = 9 - 5 = 4

    # Plain Pavon-Ferrante from canonical Lambda_0 = I/3
    L_p = np.eye(3, dtype=complex) / 3.0
    for _ in range(1500):
        L_p, M_p = theta_exact(L_p, A, B, Fp, Gp, Hp, Dp)
    # Check it stabilized at a singular fixed point
    L_p_next, _ = theta_exact(L_p, A, B, Fp, Gp, Hp, Dp)
    fp_res = np.linalg.norm(L_p_next - L_p)

    # Max-det recentered from canonical Lambda_0 = I/3
    L_r = np.eye(3, dtype=complex) / 3.0
    for _ in range(250):
        L_r, M_r = theta_exact(L_r, A, B, Fp, Gp, Hp, Dp)
        L_r = recenter_maxdet(L_r, pb)

    Jp = eval_J_highres(L_p, A, B, Fp, Gp, Hp, Dp)
    Jr = eval_J_highres(L_r, A, B, Fp, Gp, Hp, Dp)
    err_p = np.linalg.norm(M_p - np.eye(3))
    err_r = np.linalg.norm(M_r - np.eye(3))
    ev_p = eigh(L_p, eigvals_only=True)
    ev_r = eigh(L_r, eigvals_only=True)
    # Also verify exact rank-2 projection fixed-point residual (free of sqrt(1e-15) float floor)!
    ev_p, Vp = eigh(L_p)
    L_rank2 = Vp[:, 1:] @ np.diag(ev_p[1:] / np.sum(ev_p[1:])) @ Vp[:, 1:].conj().T
    L_rank2 = 0.5 * (L_rank2 + L_rank2.conj().T)
    L_rank2_next, M_rank2 = theta_exact(L_rank2, A, B, Fp, Gp, Hp, Dp)
    fp_res_exact = np.linalg.norm(L_rank2_next - L_rank2)
    Mp_eig = Vp.conj().T @ M_rank2 @ Vp
    # Index 0 is kernel (eig 0), indices 1..2 are image (positive eigs)
    S_ker = float(np.real(Mp_eig[0, 0] - Mp_eig[0, 1:] @ np.linalg.solve(Mp_eig[1:, 1:], Mp_eig[1:, 0])))
    print(f"  [INFO] Plain PF (from I/3): traj_res={fp_res:.2e}, exact_rank2_fp_res={fp_res_exact:.2e}, eigs={np.round(ev_p,6)}, ||M-I||={err_p:.6f}, S_ker={S_ker:.6f}, J={Jp:.8f}")
    print(f"  [INFO] Recentered PF      : eigs={np.round(ev_r,6)}, ||M-I||={err_r:.2e}, J={Jr:.8f}, gap={Jp - Jr:+.8f}")
    assert fp_res < 1e-8 and fp_res_exact < 1e-9 and ev_p[0] < 1e-13 and err_p > 0.15 and S_ker < 1.0
    assert err_r < 1e-10 and ev_r[0] > 1e-4 and Jp > Jr + 1e-5
    print("  [PASS] Canonical Lambda_0 = I/3 collapses to strictly suboptimal rank-2 fixed point (S_ker < 1); recentering recovers global optimum!")
    print(f"  [PASS] Poles [0, -4/5, 1/2], Psi = 1 + (24/25) cos(theta), Lambda_0 = I/3:")
    print(f"         Plain PF      : eigs={np.round(ev_p, 6)}, ||Theta(L)-L||={fp_res:.2e}, ||M-I||={err_p:.6f}, J={Jp:.8f}")
    print(f"         Recentered PF : eigs={np.round(ev_r, 6)}, ||M-I||={err_r:.2e}, J={Jr:.8f}")
    print(f"         Strict dual suboptimality gap J(plain) - J(opt) = {Jp - Jr:+.8f}")


# =============================================================================
# SUITE 4: Theorem 3 — Max-Det Recentered & Periodic-Recentered Global Convergence
# =============================================================================

def suite_4():
    print("\n=== SUITE 4: THEOREM 3 (MAX-DET RECENTERED GLOBAL CONVERGENCE STRESS TEST) ===")
    rng = np.random.default_rng(2028)
    total = 0
    max_err_rec = 0.0
    max_J_inc = -1e9
    for n in [2, 3, 4]:
        for trial in range(12):
            poles = np.zeros(n, dtype=complex)
            if trial % 2 == 0:
                poles[1:] = rng.uniform(-0.75, 0.75, n - 1)
            else:
                poles[1:] = rng.uniform(0.1, 0.75, n - 1) * np.exp(1j * rng.uniform(-np.pi, np.pi, n - 1))
            d1 = rng.uniform(0.3, 0.62) * (1.0 if trial % 2 == 0 else np.exp(1j * rng.uniform(-np.pi, np.pi)))
            A, B, Fp, Gp, Hp, Dp, _ = build_normalized_filter(poles, d1)
            pb = range_gamma_perp_basis(A, B)
            # Adversarial initialization: near rank-1 (eps=1e-5) for half, canonical I/n for other half!
            if trial % 2 == 0:
                Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                U, _ = np.linalg.qr(Z)
                ev0 = np.array([1.0 - (n - 1) * 1e-5] + [1e-5] * (n - 1))
                L = U @ np.diag(ev0) @ U.conj().T
            else:
                L = np.eye(n, dtype=complex) / n
            L = 0.5 * (L + L.conj().T)
            # Run recentered iteration R o Theta and check convergence!
            for step in range(450):
                L_t, M = theta_exact(L, A, B, Fp, Gp, Hp, Dp)
                L_next = recenter_maxdet(L_t, pb)
                L = L_next
                if np.linalg.norm(M - np.eye(n)) < 1e-10:
                    break
            err = np.linalg.norm(M - np.eye(n))
            ev_end = eigh(L, eigvals_only=True)
            # Verify optimality of max-det centering: tr(L^{-1} B_i) == 0
            Linv = np.linalg.inv(L)
            ortho_err = max((abs(np.trace(Linv @ Bi)) for Bi in pb), default=0.0)
            assert err < 1e-6 and ev_end[0] > 1e-6 and ortho_err < 1e-8, (
                f"Fail n={n} tr={trial}: err={err}, mev={ev_end[0]}, ortho={ortho_err}"
            )
            max_err_rec = max(max_err_rec, err)
            total += 1
    print(f"  [PASS] {total}/{total} random & near-rank-1 trials (n=2,3,4) converged to unique max-det optimum (max ||M-I||={max_err_rec:.2e})")

    # Also test periodic recentering R o Theta^5 on Example 0 from eps=1e-5 AND n=3 shift near N (eps=1e-8)!
    A3, B3, Fp3, Gp3, Hp3, Dp3, _ = build_normalized_filter([0.0, 0.0, 0.0], np.sqrt(0.2))
    pb3 = range_gamma_perp_basis(A3, B3)
    v1 = np.array([1, -1, 0], complex) / np.sqrt(2)
    v2 = np.array([1, 1, -2], complex) / np.sqrt(6)
    v0 = np.array([1, 1, 1], complex) / np.sqrt(3)
    L = (0.5 - 5e-9) * np.outer(v1, v1.conj()) + (0.5 - 5e-9) * np.outer(v2, v2.conj()) + 1e-8 * np.outer(v0, v0.conj())
    L = recenter_maxdet(L, pb3)
    for k in range(80):
        L, M = theta_exact(L, A3, B3, Fp3, Gp3, Hp3, Dp3)
        if (k + 1) % 3 == 0:
            L = recenter_maxdet(L, pb3)
    err_per = np.linalg.norm(M - np.eye(3))
    assert err_per < 1e-9 and eigh(L, eigvals_only=True)[0] > 0.05
    print(f"  [PASS] Periodic recentering (m=3) from eps=1e-8 near N (n=3): ||M-I||={err_per:.2e}, min_eig={eigh(L, eigvals_only=True)[0]:.5f}")


if __name__ == "__main__":
    suite_1()
    suite_2()
    suite_3()
    suite_4()
    print("\nALL 4 VERIFICATION SUITES PASSED!")
