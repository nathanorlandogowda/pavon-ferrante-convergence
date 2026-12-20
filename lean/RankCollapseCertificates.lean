/-
  RankCollapseCertificates.lean
  Pure core Lean 4.36.0 (zero external dependencies, zero sorry, standard axioms only).

  Algebraic identities, exact rational trapping induction, and Schur-complement
  identities accompanying:
    "Rank Collapse and Global Convergence of the Pavon-Ferrante Spectral Estimation Iteration"

  Scope note (explicit):
  This file formally verifies in pure core Lean 4:
    1. Exact 2x2 Cayley-Hamilton square-root identities for real and complex Hermitian
       trace-one matrices.
    2. Exact p-independent complex 2D reduction of the Pavon-Ferrante map Theta(Lambda)
       (unit trace, complex off-diagonal update in real and imaginary parts, and
       determinant product law).
    3. Exact polynomial factorization of det(M(c)) - 1 on the real slice.
    4. Exact rational arithmetic bounds and all-k induction proving the invariant
       rank-collapse trap at a = 2/5 for c in [0, 3/8] and geometric decay
       delta_k <= delta_0 * (319/320)^k.
    5. Exact block Schur-complement quadratic-form identity (Courant-Fischer core)
       and D_mu-cancellation identity for Theorem 2, plus the Frobenius zero-dissipation
       identity for Lemma 3.3.

  Analytic steps (Cauchy residue evaluation of m_0, m_1; Fatou's lemma for
  determinant blow-up on N; compactness/continuity arguments on S_n; Riccati-Lyapunov
  spectral factorization) are proved by hand in the manuscript and independently
  checked in code/verify_pavon_ferrante.py.
-/

namespace PavonFerrante

-- ============================================================================
-- Section 1: Exact 2x2 Cayley-Hamilton Square Root (Complex Hermitian Trace-1)
-- ============================================================================

theorem cayley_hamilton_sqrt_11 (p cr ci d : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci) :
    (p + d) * (p + d) + cr * cr + ci * ci = (1 + 2 * d) * p := by
  grind

theorem cayley_hamilton_sqrt_12 (p cr d : Int) :
    (p + d) * cr + cr * (1 - p + d) = (1 + 2 * d) * cr := by
  grind

theorem cayley_hamilton_sqrt_22 (p cr ci d : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci) :
    cr * cr + ci * ci + (1 - p + d) * (1 - p + d) = (1 + 2 * d) * (1 - p) := by
  grind

-- ============================================================================
-- Section 2: Exact p-Independent Complex 2D Reduction of Theta(Lambda)
-- ============================================================================

def sm_11_r (p cr ci d m0 m1r m1i : Int) : Int := (p + d) * m0 + cr * m1r + ci * m1i
def sm_11_i (cr ci m1r m1i : Int) : Int := ci * m1r - cr * m1i
def sm_12_r (p cr d m0 m1r : Int) : Int := (p + d) * m1r + cr * m0
def sm_12_i (p ci d m0 m1i : Int) : Int := (p + d) * m1i + ci * m0
def sm_21_r (p cr d m0 m1r : Int) : Int := cr * m0 + (1 - p + d) * m1r
def sm_21_i (p ci d m0 m1i : Int) : Int := -ci * m0 - (1 - p + d) * m1i
def sm_22_r (p cr ci d m0 m1r m1i : Int) : Int := cr * m1r + ci * m1i + (1 - p + d) * m0

def w11 (p cr ci d m0 m1r m1i : Int) : Int :=
  sm_11_r p cr ci d m0 m1r m1i * (p + d)
  + sm_12_r p cr d m0 m1r * cr + sm_12_i p ci d m0 m1i * ci

def w22 (p cr ci d m0 m1r m1i : Int) : Int :=
  sm_21_r p cr d m0 m1r * cr - sm_21_i p ci d m0 m1i * ci
  + sm_22_r p cr ci d m0 m1r m1i * (1 - p + d)

def w12_r (p cr ci d m0 m1r m1i : Int) : Int :=
  sm_11_r p cr ci d m0 m1r m1i * cr - sm_11_i cr ci m1r m1i * ci
  + sm_12_r p cr d m0 m1r * (1 - p + d)

def w12_i (p cr ci d m0 m1r m1i : Int) : Int :=
  sm_11_r p cr ci d m0 m1r m1i * ci + sm_11_i cr ci m1r m1i * cr
  + sm_12_i p ci d m0 m1i * (1 - p + d)

/-- Exact complex off-diagonal real-part update (completely independent of p). -/
theorem complex_update_re (p cr ci d m0 m1r m1i : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci)
    (hm0 : m0 = 1 - 2 * (cr * m1r + ci * m1i)) :
    w12_r p cr ci d m0 m1r m1i
      = (1 + 2 * d) * cr + d * ((1 + 2 * d) * m1r - 4 * cr * (cr * m1r + ci * m1i)) := by
  unfold w12_r sm_11_r sm_11_i sm_12_r
  grind

/-- Exact complex off-diagonal imaginary-part update (completely independent of p). -/
theorem complex_update_im (p cr ci d m0 m1r m1i : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci)
    (hm0 : m0 = 1 - 2 * (cr * m1r + ci * m1i)) :
    w12_i p cr ci d m0 m1r m1i
      = (1 + 2 * d) * ci + d * ((1 + 2 * d) * m1i - 4 * ci * (cr * m1r + ci * m1i)) := by
  unfold w12_i sm_11_r sm_11_i sm_12_i
  grind

/-- Exact real-slice specialization: (1 + 2*d)*(c' - c) = d*m1*(1 - 4*c^2 + 2*d). -/
theorem real_update_identity (p c d m0 m1 : Int)
    (hd : d * d = p * (1 - p) - c * c)
    (hm0 : m0 = 1 - 2 * c * m1) :
    w12_r p c 0 d m0 m1 0 = (1 + 2 * d) * c + d * m1 * (1 - 4 * c * c + 2 * d) := by
  unfold w12_r sm_11_r sm_11_i sm_12_r
  grind

/-- Exact diagonal update identity: (1 + 2*d)*(p' - p) = 2*d*(1 - 2*p)*(cr*m1r + ci*m1i). -/
theorem complex_update_diag (p cr ci d m0 m1r m1i : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci)
    (hm0 : m0 = 1 - 2 * (cr * m1r + ci * m1i)) :
    w11 p cr ci d m0 m1r m1i - (1 + 2 * d) * p = 2 * d * (1 - 2 * p) * (cr * m1r + ci * m1i) := by
  unfold w11 sm_11_r sm_12_r sm_12_i
  grind

/-- Unit trace of Theta(Lambda): tr(S * M * S) = 1 + 2*d. -/
theorem unit_trace_2x2 (p cr ci d m0 m1r m1i : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci)
    (hm0 : m0 = 1 - 2 * (cr * m1r + ci * m1i)) :
    w11 p cr ci d m0 m1r m1i + w22 p cr ci d m0 m1r m1i = 1 + 2 * d := by
  unfold w11 w22 sm_11_r sm_12_r sm_12_i sm_21_r sm_21_i sm_22_r
  grind

/-- Exact determinant product law: det(S * M * S) = (1 + 2*d)^2 * d^2 * (m0^2 - m1r^2 - m1i^2). -/
theorem det_product_2x2 (p cr ci d m0 m1r m1i : Int)
    (hd : d * d = p * (1 - p) - cr * cr - ci * ci) :
    w11 p cr ci d m0 m1r m1i * w22 p cr ci d m0 m1r m1i
      - w12_r p cr ci d m0 m1r m1i * w12_r p cr ci d m0 m1r m1i
      - w12_i p cr ci d m0 m1r m1i * w12_i p cr ci d m0 m1r m1i
    = (1 + 2 * d) * (1 + 2 * d) * (d * d) * (m0 * m0 - m1r * m1r - m1i * m1i) := by
  unfold w11 w22 w12_r w12_i sm_11_r sm_11_i sm_12_r sm_12_i sm_21_r sm_21_i sm_22_r
  grind

-- ============================================================================
-- Section 3: Exact Algebraic Factorization of det(M(c)) - 1 on the Real Slice
-- ============================================================================

theorem det_M_exact_factorization (a c s : Int) (hs : s * s = 1 - 4 * c * c) :
    let D := s * (1 + s)
    let M1 := 2 * (a - c)
    let M0 := D - 2 * c * M1
    M0 * M0 - M1 * M1 - D * D = -4 * s * (a - c) * ((2 + s) * c + a * s) := by
  dsimp only
  grind

-- ============================================================================
-- Section 4: Exact Rational Arithmetic & All-k Inductive Trap Certificate
--            at a = 2/5 on c in [0, 3/8] (Theorem 1 Quantitative Core)
-- ============================================================================

theorem trap_constants_exact :
    (5 * 5) * 16 < 7 * (8 * 8) ∧
    256 * 5 < 4 * 325 ∧
    159 * (320 * 320) < (319 * 319) * 160 ∧
    512 + 256 = 768 ∧
    768 * 8 = 3 * 2048 := by
  decide

structure NonNegQ where
  num : Nat
  den : Nat
  den_pos : 0 < den

def NonNegQ.le (x y : NonNegQ) : Prop := x.num * y.den ≤ y.num * x.den

def NonNegQ.add (x y : NonNegQ) : NonNegQ :=
  ⟨x.num * y.den + y.num * x.den, x.den * y.den, Nat.mul_pos x.den_pos y.den_pos⟩

def NonNegQ.mul (x y : NonNegQ) : NonNegQ :=
  ⟨x.num * y.num, x.den * y.den, Nat.mul_pos x.den_pos y.den_pos⟩

def NonNegQ.pow (x : NonNegQ) : Nat → NonNegQ
  | 0 => ⟨1, 1, by omega⟩
  | k + 1 => (x.pow k).mul x

def q319_320 : NonNegQ := ⟨319, 320, by omega⟩
def q4_5 : NonNegQ := ⟨4, 5, by omega⟩
def q1_4 : NonNegQ := ⟨1, 4, by omega⟩
def q3_8 : NonNegQ := ⟨3, 8, by omega⟩
def q1_2048 : NonNegQ := ⟨1, 2048, by omega⟩
def q256 : NonNegQ := ⟨256, 1, by omega⟩

theorem NonNegQ.le_refl (x : NonNegQ) : x.le x := Nat.le_refl _

theorem NonNegQ.le_trans {x y z : NonNegQ} (hxy : x.le y) (hyz : y.le z) : x.le z := by
  unfold NonNegQ.le at *
  have h1 : x.num * z.den * y.den ≤ z.num * x.den * y.den := by
    have a : x.num * z.den * y.den = (x.num * y.den) * z.den := by grind
    have b : (y.num * x.den) * z.den = (y.num * z.den) * x.den := by grind
    have c : (z.num * y.den) * x.den = z.num * x.den * y.den := by grind
    calc x.num * z.den * y.den
        = (x.num * y.den) * z.den := a
      _ ≤ (y.num * x.den) * z.den := Nat.mul_le_mul_right z.den hxy
      _ = (y.num * z.den) * x.den := b
      _ ≤ (z.num * y.den) * x.den := Nat.mul_le_mul_right x.den hyz
      _ = z.num * x.den * y.den := c
  exact Nat.le_of_mul_le_mul_right h1 y.den_pos

theorem NonNegQ.add_le_add {a b c d : NonNegQ} (hab : a.le b) (hcd : c.le d) :
    (a.add c).le (b.add d) := by
  unfold NonNegQ.le NonNegQ.add at *
  dsimp only
  rw [Nat.add_mul, Nat.add_mul]
  apply Nat.add_le_add
  · have t1 : a.num * c.den * (b.den * d.den) = (a.num * b.den) * (c.den * d.den) := by grind
    have t2 : (b.num * a.den) * (c.den * d.den) = b.num * d.den * (a.den * c.den) := by grind
    rw [t1, ← t2]
    exact Nat.mul_le_mul_right _ hab
  · have t1 : c.num * a.den * (b.den * d.den) = (c.num * d.den) * (a.den * b.den) := by grind
    have t2 : (d.num * c.den) * (a.den * b.den) = d.num * b.den * (a.den * c.den) := by grind
    rw [t1, ← t2]
    exact Nat.mul_le_mul_right _ hcd

theorem NonNegQ.mul_le_mul {a b c d : NonNegQ} (hab : a.le b) (hcd : c.le d) :
    (a.mul c).le (b.mul d) := by
  unfold NonNegQ.le NonNegQ.mul at *
  dsimp only
  have t1 : a.num * c.num * (b.den * d.den) = (a.num * b.den) * (c.num * d.den) := by grind
  have t2 : (b.num * a.den) * (d.num * c.den) = b.num * d.num * (a.den * c.den) := by grind
  rw [t1, ← t2]
  exact Nat.mul_le_mul hab hcd

/-- Geometric-series telescoping step: (4/5)*r^k + 256*r^{k+1} = 256*r^k for r = 319/320. -/
theorem geom_step_exact (k : Nat) :
    ((q4_5.mul (q319_320.pow k)).add (q256.mul (q319_320.pow (k + 1)))).le
    (q256.mul (q319_320.pow k)) := by
  unfold NonNegQ.le NonNegQ.add NonNegQ.mul q4_5 q256
  simp only [NonNegQ.pow, NonNegQ.mul, q319_320]
  grind

/--
All-k invariant trapping induction for Theorem 1 (a = 2/5):
If a sequence (c_k, d_k) of nonnegative rationals starts at c_0 <= 1/4, d_0 <= 1/2048
and whenever c_k <= 3/8 obeys
  (i)  d_{k+1} <= (319/320) * d_k
  (ii) c_{k+1} <= c_k + (4/5) * d_k,
then for EVERY k : Nat:
  c_k + 256 * d_0 * (319/320)^k <= 3/8,  c_k <= 3/8,  and  d_k <= d_0 * (319/320)^k.
-/
theorem trap_induction_all_k
    (c d : Nat → NonNegQ)
    (hc0 : (c 0).le q1_4)
    (hd0 : (d 0).le q1_2048)
    (hstep_d : ∀ k, (c k).le q3_8 → (d (k + 1)).le (q319_320.mul (d k)))
    (hstep_c : ∀ k, (c k).le q3_8 → (c (k + 1)).le ((c k).add (q4_5.mul (d k)))) :
    ∀ k : Nat,
      ((c k).add ((q256.mul (d 0)).mul (q319_320.pow k))).le q3_8 ∧
      (c k).le q3_8 ∧
      (d k).le ((d 0).mul (q319_320.pow k)) := by
  intro k
  induction k with
  | zero =>
    have hbudget : ((q256.mul (d 0)).mul (q319_320.pow 0)).le ⟨1, 8, by omega⟩ := by
      have h1 := NonNegQ.mul_le_mul (NonNegQ.le_refl q256) hd0
      have h2 := NonNegQ.mul_le_mul h1 (NonNegQ.le_refl (q319_320.pow 0))
      have h3 : ((q256.mul q1_2048).mul (q319_320.pow 0)).le ⟨1, 8, by omega⟩ := by
        unfold NonNegQ.le NonNegQ.mul NonNegQ.pow q256 q1_2048; decide
      exact NonNegQ.le_trans h2 h3
    have hsum : ((c 0).add ((q256.mul (d 0)).mul (q319_320.pow 0))).le q3_8 := by
      have h1 := NonNegQ.add_le_add hc0 hbudget
      have h2 : (q1_4.add ⟨1, 8, by omega⟩).le q3_8 := by
        unfold NonNegQ.le NonNegQ.add q1_4 q3_8; decide
      exact NonNegQ.le_trans h1 h2
    have hc0_38 : (c 0).le q3_8 := NonNegQ.le_trans hc0 (by unfold NonNegQ.le q1_4 q3_8; decide)
    have hd0_pow : (d 0).le ((d 0).mul (q319_320.pow 0)) := by
      unfold NonNegQ.le NonNegQ.mul NonNegQ.pow; grind
    exact ⟨hsum, hc0_38, hd0_pow⟩
  | succ k ih =>
    rcases ih with ⟨hinv_k, hck, hdk⟩
    have hd_next : (d (k + 1)).le ((d 0).mul (q319_320.pow (k + 1))) := by
      have s1 := hstep_d k hck
      have s2 := NonNegQ.mul_le_mul (NonNegQ.le_refl q319_320) hdk
      have s3 : (q319_320.mul ((d 0).mul (q319_320.pow k))).le ((d 0).mul (q319_320.pow (k + 1))) := by
        unfold NonNegQ.le NonNegQ.mul; simp only [NonNegQ.pow, NonNegQ.mul]; grind
      exact NonNegQ.le_trans (NonNegQ.le_trans s1 s2) s3
    have hinv_next : ((c (k + 1)).add ((q256.mul (d 0)).mul (q319_320.pow (k + 1)))).le q3_8 := by
      have u1 := NonNegQ.add_le_add (hstep_c k hck) (NonNegQ.le_refl ((q256.mul (d 0)).mul (q319_320.pow (k + 1))))
      have u2 : (q4_5.mul (d k)).le ((d 0).mul (q4_5.mul (q319_320.pow k))) := by
        have a := NonNegQ.mul_le_mul (NonNegQ.le_refl q4_5) hdk
        have b : (q4_5.mul ((d 0).mul (q319_320.pow k))).le ((d 0).mul (q4_5.mul (q319_320.pow k))) := by
          unfold NonNegQ.le NonNegQ.mul; dsimp only; grind
        exact NonNegQ.le_trans a b
      have u3 : ((q256.mul (d 0)).mul (q319_320.pow (k + 1))).le ((d 0).mul (q256.mul (q319_320.pow (k + 1)))) := by
        unfold NonNegQ.le NonNegQ.mul; dsimp only; grind
      have hdist : ∀ (X Y : NonNegQ),
          (((c k).add ((d 0).mul X)).add ((d 0).mul Y)).le ((c k).add ((d 0).mul (X.add Y))) := by
        intro X Y
        unfold NonNegQ.le NonNegQ.add NonNegQ.mul; dsimp only; grind
      have v1 := NonNegQ.add_le_add (NonNegQ.add_le_add (NonNegQ.le_refl (c k)) u2) u3
      have v2 := hdist (q4_5.mul (q319_320.pow k)) (q256.mul (q319_320.pow (k + 1)))
      have v3 := NonNegQ.add_le_add (NonNegQ.le_refl (c k))
                   (NonNegQ.mul_le_mul (NonNegQ.le_refl (d 0)) (geom_step_exact k))
      have v4 : ((c k).add ((d 0).mul (q256.mul (q319_320.pow k)))).le
                ((c k).add ((q256.mul (d 0)).mul (q319_320.pow k))) := by
        apply NonNegQ.add_le_add (NonNegQ.le_refl _)
        unfold NonNegQ.le NonNegQ.mul; dsimp only; grind
      exact NonNegQ.le_trans u1 (NonNegQ.le_trans v1 (NonNegQ.le_trans v2 (NonNegQ.le_trans v3 (NonNegQ.le_trans v4 hinv_k))))
    have hc_next : (c (k + 1)).le q3_8 := by
      have hle_sum : (c (k + 1)).le ((c (k + 1)).add ((q256.mul (d 0)).mul (q319_320.pow (k + 1)))) := by
        unfold NonNegQ.le NonNegQ.add; dsimp only; grind
      exact NonNegQ.le_trans hle_sum hinv_next
    exact ⟨hinv_next, hc_next, hd_next⟩

-- ============================================================================
-- Section 5: Schur-Complement Congruence & Cauchy-Schwarz Zero-Dissipation Core
-- ============================================================================

theorem schur_quadratic_form_identity (a x y v : Int) :
    let w1 := -(x * v)
    let w2 := a * v
    a * w1 * w1 + 2 * x * w1 * w2 + y * w2 * w2 = a * (a * y - x * x) * (v * v) := by
  dsimp only
  grind

theorem schur_dmu_cancellation (dm de m11 m12 m22 : Int) :
    (dm * m11) * (de * m22) - (dm * de) * (m12 * m12) = dm * de * (m11 * m22 - m12 * m12) := by
  grind

theorem frobenius_zero_dissipation_step (a b : Int) :
    (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by
  grind

end PavonFerrante

#print axioms PavonFerrante.cayley_hamilton_sqrt_11
#print axioms PavonFerrante.complex_update_re
#print axioms PavonFerrante.complex_update_im
#print axioms PavonFerrante.complex_update_diag
#print axioms PavonFerrante.real_update_identity
#print axioms PavonFerrante.unit_trace_2x2
#print axioms PavonFerrante.det_product_2x2
#print axioms PavonFerrante.det_M_exact_factorization
#print axioms PavonFerrante.trap_constants_exact
#print axioms PavonFerrante.trap_induction_all_k
#print axioms PavonFerrante.schur_quadratic_form_identity
#print axioms PavonFerrante.schur_dmu_cancellation
#print axioms PavonFerrante.frobenius_zero_dissipation_step
