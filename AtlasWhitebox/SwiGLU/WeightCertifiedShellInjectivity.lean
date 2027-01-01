import AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-! # Weight certificates for injectivity of a pre-RMSNorm SwiGLU block on an exterior shell

The normalized input to the sublayer lies in a bounded ball. The Khatri–Rao
weight bound controls its Jacobian there even for maps that grow quadratically
outside that ball. This gives an injectivity test and a quantitative lower bound
on distances for inputs in the specified exterior shell. -/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.WeightCertifiedShellInjectivity

open scoped BigOperators
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-- Coordinate bridge: the package's `vecL2` on coordinates is the `EuclideanSpace` norm. -/
private theorem c2_vecL2_ofLp_eq_norm {n : ℕ} (a : EuclideanSpace ℝ (Fin n)) :
    vecL2 a.ofLp = ‖a‖ := by
  rw [EuclideanSpace.norm_eq]
  unfold vecL2
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Real.norm_eq_abs, sq_abs]

section ShellBallLip

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exterior-shell pre-norm bi-Lipschitz law with the sublayer Lipschitz only on the closed
`√D`-ball (the image of `normVec`): on `{x | R ≤ ‖x‖}`,
`(1 - M/√(ε+R²/D)) ‖x-y‖ ≤ ‖B x - B y‖ ≤ (1 + M/√(ε+R²/D)) ‖x-y‖`. -/
theorem prenormResBlock_shell_bilipschitz_of_ball_lip {D eps R M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R) (hM0 : 0 ≤ M)
    (hLip : ∀ a b : E, ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖)
    {x y : E} (hx : R ≤ ‖x‖) (hy : R ≤ ‖y‖) :
    (1 - M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ ≤
        ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ∧
      ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ≤
        (1 + M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by
  have hrad : 0 < eps + R ^ 2 / D := by positivity
  have hsqrt_pos : 0 < Real.sqrt (eps + R ^ 2 / D) := Real.sqrt_pos.mpr hrad
  have hmin : Real.sqrt (eps + R ^ 2 / D) ≤ min (normScale D eps x) (normScale D eps y) := by
    apply le_min
    · unfold normScale
      exact Real.sqrt_le_sqrt (add_le_add_right
        (div_le_div_of_nonneg_right (pow_le_pow_left₀ hR hx 2) hD.le) eps)
    · unfold normScale
      exact Real.sqrt_le_sqrt (add_le_add_right
        (div_le_div_of_nonneg_right (pow_le_pow_left₀ hR hy 2) hD.le) eps)
  have hnv : ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / Real.sqrt (eps + R ^ 2 / D) :=
    le_trans (normVec_two_point_lipschitz hD heps x y)
      (div_le_div_of_nonneg_left (norm_nonneg _) hsqrt_pos hmin)
  have hbr : ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤
      (M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by
    calc ‖h (normVec D eps x) - h (normVec D eps y)‖
        ≤ M * ‖normVec D eps x - normVec D eps y‖ :=
          hLip _ _ (norm_normVec_le_sqrt hD heps x) (norm_normVec_le_sqrt hD heps y)
      _ ≤ M * (‖x - y‖ / Real.sqrt (eps + R ^ 2 / D)) := mul_le_mul_of_nonneg_left hnv hM0
      _ = (M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by ring
  have hdiff : prenormResBlock D eps h x - prenormResBlock D eps h y =
      (x - y) + (h (normVec D eps x) - h (normVec D eps y)) := by
    unfold prenormResBlock resBlock
    abel
  rw [hdiff]
  constructor
  · have htri : ‖x - y‖ - ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤
        ‖(x - y) + (h (normVec D eps x) - h (normVec D eps y))‖ := by
      have h' := norm_sub_norm_le (x - y) (-(h (normVec D eps x) - h (normVec D eps y)))
      rw [sub_neg_eq_add, norm_neg] at h'
      exact h'
    linarith
  · have htri : ‖(x - y) + (h (normVec D eps x) - h (normVec D eps y))‖ ≤
        ‖x - y‖ + ‖h (normVec D eps x) - h (normVec D eps y)‖ := norm_add_le _ _
    linarith

/-- Exterior-shell injectivity with the sublayer Lipschitz only on the closed `√D`-ball. -/
theorem prenormResBlock_shell_injOn_of_ball_lip {D eps R M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R) (hM0 : 0 ≤ M)
    (hM : M < Real.sqrt (eps + R ^ 2 / D))
    (hLip : ∀ a b : E, ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖) :
    Set.InjOn (prenormResBlock D eps h) {x : E | R ≤ ‖x‖} := by
  intro x hx y hy heq
  have hlo := (prenormResBlock_shell_bilipschitz_of_ball_lip hD heps hR hM0 hLip hx hy).1
  rw [heq, sub_self, norm_zero] at hlo
  have hsqrt_pos : 0 < Real.sqrt (eps + R ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
  have hpos : 0 < 1 - M / Real.sqrt (eps + R ^ 2 / D) :=
    sub_pos.mpr ((div_lt_one hsqrt_pos).mpr hM)
  have hnorm0 : ‖x - y‖ ≤ 0 := nonpos_of_mul_nonpos_right hlo hpos
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hnorm0 (norm_nonneg _)))

end ShellBallLip

/-- The SwiGLU map `a ↦ Wd (silu (Wg a) ⊙ Wu a)` on `EuclideanSpace` is
`3 R √(λ_d λ_kr)`-Lipschitz on the closed `R`-ball (norm form of the Khatri-Rao Jacobian bound). -/
private theorem c2_swigluEuclid_ball_lipschitz {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin m) (Fin p) ℝ)
    (lam_kr lam_d R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (a b : EuclideanSpace ℝ (Fin n)) (ha : ‖a‖ ≤ R) (hb : ‖b‖ ≤ R) :
    ‖(WithLp.toLp 2 (fun k => ∑ i : Fin p, Wd k i *
        (siluReal (∑ j : Fin n, Wg i j * a.ofLp j) * (∑ j : Fin n, Wu i j * a.ofLp j))) :
          EuclideanSpace ℝ (Fin m)) -
      WithLp.toLp 2 (fun k => ∑ i : Fin p, Wd k i *
        (siluReal (∑ j : Fin n, Wg i j * b.ofLp j) * (∑ j : Fin n, Wu i j * b.ofLp j)))‖ ≤
      3 * R * Real.sqrt (lam_d * lam_kr) * ‖a - b‖ := by
  have key := swiglu_khatriRao_jacobian_lipschitz_bound Wg Wu Wd lam_kr lam_d R hlkr hld hR
    hkr_gram hd_op b.ofLp a.ofLp (by rw [c2_vecL2_ofLp_eq_norm]; exact hb)
    (by rw [c2_vecL2_ofLp_eq_norm]; exact ha)
  rw [← c2_vecL2_ofLp_eq_norm, ← c2_vecL2_ofLp_eq_norm (a - b)]
  exact key

/-- C2: spectral (Khatri-Rao) exterior-shell injectivity certificate for a pre-RMSNorm SwiGLU block. -/
theorem swiglu_prenorm_shell_injective_of_khatriRao {p n : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin p) ℝ)
    (lam_kr lam_d D eps R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d)
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin n, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (hcert : 3 * Real.sqrt D * Real.sqrt (lam_d * lam_kr) < Real.sqrt (eps + R ^ 2 / D)) :
    let F : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) := fun a =>
      WithLp.toLp 2 (fun k => ∑ i : Fin p, Wd k i *
        (AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning.siluReal
            (∑ j : Fin n, Wg i j * a.ofLp j) * (∑ j : Fin n, Wu i j * a.ofLp j)))
    Set.InjOn (AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility.prenormResBlock D eps F)
      {x : EuclideanSpace ℝ (Fin n) | R ≤ ‖x‖} := by
  intro F
  have hM0 : 0 ≤ 3 * Real.sqrt D * Real.sqrt (lam_d * lam_kr) :=
    mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg D)) (Real.sqrt_nonneg _)
  exact prenormResBlock_shell_injOn_of_ball_lip hD heps hR hM0 hcert
    (fun a b ha hb => c2_swigluEuclid_ball_lipschitz Wg Wu Wd lam_kr lam_d (Real.sqrt D)
      hlkr hld (Real.sqrt_nonneg D) hkr_gram hd_op a b ha hb)

#print axioms swiglu_prenorm_shell_injective_of_khatriRao

/-- On the shell `{x | R ≤ ‖x‖}` the pre-RMSNorm SwiGLU block is
bi-Lipschitz with the explicit weights-only constants `1 ∓ 3√D √(λ_d λ_kr) / √(ε + R²/D)`
(no certificate inequality needed for the two-sided envelope itself). -/
theorem swiglu_prenorm_shell_bilipschitz_of_khatriRao {p n : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin p) ℝ)
    (lam_kr lam_d D eps R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d)
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin n, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x y : EuclideanSpace ℝ (Fin n)) (hx : R ≤ ‖x‖) (hy : R ≤ ‖y‖) :
    let F : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) := fun a =>
      WithLp.toLp 2 (fun k => ∑ i : Fin p, Wd k i *
        (siluReal (∑ j : Fin n, Wg i j * a.ofLp j) * (∑ j : Fin n, Wu i j * a.ofLp j)))
    (1 - 3 * Real.sqrt D * Real.sqrt (lam_d * lam_kr) / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ ≤
        ‖prenormResBlock D eps F x - prenormResBlock D eps F y‖ ∧
      ‖prenormResBlock D eps F x - prenormResBlock D eps F y‖ ≤
        (1 + 3 * Real.sqrt D * Real.sqrt (lam_d * lam_kr) / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by
  intro F
  have hM0 : 0 ≤ 3 * Real.sqrt D * Real.sqrt (lam_d * lam_kr) :=
    mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg D)) (Real.sqrt_nonneg _)
  exact prenormResBlock_shell_bilipschitz_of_ball_lip hD heps hR hM0
    (fun a b ha hb => c2_swigluEuclid_ball_lipschitz Wg Wu Wd lam_kr lam_d (Real.sqrt D)
      hlkr hld (Real.sqrt_nonneg D) hkr_gram hd_op a b ha hb) hx hy

#print axioms swiglu_prenorm_shell_bilipschitz_of_khatriRao

/-- Non-vacuity: `p = n = 1`, `Wg = Wu = Wd = (1)`, `λ_kr = λ_d = 1`, `D = ε = 1`, `R = 3`.
Here `3√D√(λ_dλ_kr) = 3 < √10 = √(ε + R²/D)` holds while the global certificate `3 < √ε = 1`
fails, so the shell certificate is genuinely wider than the global one. -/
example :
    Set.InjOn (prenormResBlock (1 : ℝ) 1
        (fun a : EuclideanSpace ℝ (Fin 1) =>
          (WithLp.toLp 2 (fun k => ∑ i : Fin 1, (1 : Matrix (Fin 1) (Fin 1) ℝ) k i *
            (siluReal (∑ j : Fin 1, (1 : Matrix (Fin 1) (Fin 1) ℝ) i j * a.ofLp j) *
              (∑ j : Fin 1, (1 : Matrix (Fin 1) (Fin 1) ℝ) i j * a.ofLp j))) :
            EuclideanSpace ℝ (Fin 1))))
      {x : EuclideanSpace ℝ (Fin 1) | (3 : ℝ) ≤ ‖x‖} := by
  refine swiglu_prenorm_shell_injective_of_khatriRao (1 : Matrix (Fin 1) (Fin 1) ℝ) 1 1
    1 1 1 1 3 zero_le_one zero_le_one one_pos one_pos (by norm_num) ?_ ?_ ?_
  · intro z
    simp
    exact le_of_eq (by ring)
  · intro v
    simp
  · have h10 : (3 : ℝ) < Real.sqrt (1 + 3 ^ 2 / 1) := by
      rw [Real.lt_sqrt (by norm_num)]
      norm_num
    simpa using h10

end AtlasWhitebox.SwiGLU.WeightCertifiedShellInjectivity
