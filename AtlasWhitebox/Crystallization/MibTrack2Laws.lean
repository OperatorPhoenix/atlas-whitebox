import Mathlib
import AtlasWhitebox.Crystallization.MibAlgebra

/-!
# MIB Track 2 Residual-Zero Algebraic Laws (`MibTrack2Laws`)

Machine-checked, `0 sorry` formalization of all fourteen cleared Track 2 residual-zero families
(Sec. 17–30, plus general matrix-gradient symmetrization, batch-minimum prefix cutoff, and GQA
factored OV contraction), resting solely on `[Classical.choice, Quot.sound, propext]`:

1. **Multi-token teacher-forced Grassmann gradient & first-token blindness (`MultiTokenGrassmann`):**
   - `multiTokenGrassmannOp`, `multiTokenGrassmannOp_isSymm`, `trace_projector_multiTokenGrassmannOp`,
     `first_token_blindness_separation_witness`.
2. **RoPE-invariant Key-routing pullback & recursive 2-hop Kraus conservation (`RoPEKeyAndMultiHopKraus`):**
   - `krausPullback`, `krausPullback_isSymm`, `krausPullback_twoHop_quadForm`,
     `krausPullback_twoHop_zero_leakage_iff`, `ovPullbackOp_left_orth_invariant`,
     `rope_invariant_key_zero_leakage_iff`, `gqa_ov_factored_contraction`.
3. **Exact Dinkelbach orthogonal trace-ratio law (`DinkelbachTraceRatio`):**
   - `dinkelbach_trace_ratio_monotone`, `dinkelbach_trace_ratio_global_opt_iff`,
     `dinkelbach_strict_separation_over_additive`.
4. **Orthogonal geometric residual floor & exact oblique biorthogonal closure (`OrthogonalFloorAndObliqueClosure`):**
   - `symm_projector_disentangle_implies_orth`, `obliqueBiorthProj`,
     `obliqueBiorthProj_exact_cause_and_zero_isolate`, `obliqueBiorthProj_idem`,
     `orthogonal_projector_residual_floor`.
5. **Second-order Grassmann geodesic curvature & discrete Saunders–Hillier trust-region ascent (`GrassmannWeingartenAndDiscreteSCF`):**
   - `grassmann_tangent_anticomm`, `grassmann_tangent_sq_comm`, `grassmann_geodesic_second_deriv`,
     `grassmann_weingarten_diagonal`, `rank_k_projector_frobSq`, `discrete_level_shifted_scf_ascent`.
6. **Weighted coupled product-manifold ascent, batch prefix cutoff, & IOI sign-inversion (`WeightedCoupledAndSignInversion`):**
   - `trace_symm_mul_eq_symmetrized`, `product_weighted_coupled_ascent_eq_frobSq`,
     `product_weighted_coupled_stationary_iff`, `batch_prefix_cutoff_invariance_layers`,
     `ioiTokGradOp`, `ioiTokGradOp_homotopy_quadForm`, `ioi_homotopy_sign_inversion_iff`,
     `ioi_deflated_homotopy_strictly_positive`.
7. **Multi-dimensional principal-angle orthogonal superposition impossibility floor (`MultiDimOrthogonalSuperpositionFloor`):**
   - `orthonormal_frame_proj_le`, `multidim_orthogonal_superposition_frob_floor`.
8. **Quantum-channel (Kraus) adjoint duality & `L`-hop trace contraction (`KrausQuantumChannelDuality`):**
   - `krausPushforward`, `kraus_hilbert_schmidt_duality`, `krausPullbackChain`,
     `krausPushforwardChain`, `kraus_lhop_duality`, `kraus_cptp_trace_preserving`,
     `kraus_subunital_trace_contraction`.
9. **Fractional Grassmann (Dinkelbach) contraction & superlinear convergence (`DinkelbachQuadraticConvergence`):**
   - `dinkelbach_gap_contraction`, `dinkelbach_superlinear_diff_bound`.
10. **Spectral-gap Grassmann distance & cross-layer Dinkelbach transport (`SpectralGapGrassmannTransport`):**
    - `spectral_gap_grassmann_distance_bound`, `dinkelbach_trace_ratio_perturbation_bound`.
11. **Convex-shrinkage Dinkelbach nullspace guard & global linear contraction (`ConvexShrinkageDinkelbach`):**
    - `convexShrinkageMetric`, `convexShrinkage_metric_sandwich`,
      `convexShrinkage_nullspace_dominance`, `dinkelbach_global_linear_contraction`,
      `dinkelbach_convexShrinkage_contraction`.
12. **Sylvester positive-inertia cap for empirical Grassmann gradients (`SylvesterPositiveInertiaCap`):**
    - `symmOuterGrad_polarization_decomp`, `symmOuterGrad_ker_nonpos`,
      `symmOuterGrad_positive_subspace_dim_le`.
13. **Excess-rank nuisance leakage lower bound (`ExcessRankNuisanceLeakage`):**
    - `excessRank_nuisance_leakage_lower_bound`.
14. **Spectral-norm trust-region gap for level-shifted SCF (`SpectralNormTrustRegionGap`):**
    - `levelShift_spectral_gap_lower_bound`.
-/

namespace AtlasWhitebox.Crystallization.MibTrack2Laws

open scoped BigOperators Matrix
open AtlasWhitebox.Crystallization.MibAlgebra

/-!
## 1. Multi-Token Teacher-Forced Grassmann Gradient & First-Token Blindness
-/

section MultiTokenGrassmann

/-- Multi-token teacher-forced symmetric Grassmann sensitivity operator
`S_MT = ∑ m, w m • symmOuterGrad dx (g m)`. -/
noncomputable def multiTokenGrassmannOp {n ι : Type*} [Fintype n] [Fintype ι]
    (dx : n → ℝ) (g : ι → n → ℝ) (w : ι → ℝ) : Matrix n n ℝ :=
  ∑ m : ι, w m • symmOuterGrad dx (g m)

theorem multiTokenGrassmannOp_isSymm {n ι : Type*} [Fintype n] [Fintype ι]
    (dx : n → ℝ) (g : ι → n → ℝ) (w : ι → ℝ) :
    (multiTokenGrassmannOp dx g w).IsSymm := by
  ext i j
  simp only [multiTokenGrassmannOp, Matrix.transpose_apply, Matrix.sum_apply,
    Matrix.smul_apply, symmOuterGrad, Matrix.of_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun m _ => by ring

/-- **Exact Multi-Token Grassmann Linearity:** for any symmetric projector `P = Pᵀ`,
`tr(P * S_MT) = ∑ m, w m * ⟨g m, P dx⟩`. -/
theorem trace_projector_multiTokenGrassmannOp {n ι : Type*} [Fintype n] [DecidableEq n] [Fintype ι]
    (P : Matrix n n ℝ) (hP : P.IsSymm) (dx : n → ℝ) (g : ι → n → ℝ) (w : ι → ℝ) :
    (P * multiTokenGrassmannOp dx g w).trace =
      ∑ m : ι, w m * ∑ i : n, g m i * (P.mulVec dx) i := by
  unfold multiTokenGrassmannOp
  rw [Matrix.mul_sum, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, trace_projector_symmOuterGrad P hP dx (g m)]

/-- **First-Token Blindness Separation Witness (`ℝ²`):** when token `0` is invariant (`g 0 = 0`)
while token `1` carries the causal flip, the single-token operator vanishes identically (`0`),
whereas the 2-token teacher-forced operator achieves strictly positive trace on `P`. -/
theorem first_token_blindness_separation_witness :
    ∃ (dx : Fin 2 → ℝ) (g : Fin 2 → Fin 2 → ℝ) (P : Matrix (Fin 2) (Fin 2) ℝ),
      P.IsSymm ∧ P * P = P ∧
      symmOuterGrad dx (g 0) = 0 ∧
      0 < (P * multiTokenGrassmannOp dx g (fun _ => (1 : ℝ))).trace := by
  refine ⟨![1, 0], ![![0, 0], ![1, 0]], Matrix.diagonal ![1, 0], ?_, ?_, ?_, ?_⟩
  · change (Matrix.diagonal ![1, 0])ᵀ = Matrix.diagonal ![1, 0]
    rw [Matrix.diagonal_transpose]
  · rw [Matrix.diagonal_mul_diagonal]
    congr 1; ext i; fin_cases i <;> norm_num
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [symmOuterGrad]
  · have hP : (Matrix.diagonal ![(1 : ℝ), 0]).IsSymm := by
      change (Matrix.diagonal ![(1 : ℝ), 0])ᵀ = Matrix.diagonal ![(1 : ℝ), 0]
      rw [Matrix.diagonal_transpose]
    rw [trace_projector_multiTokenGrassmannOp _ hP]
    simp [Fin.sum_univ_two, Matrix.mulVec_diagonal]

end MultiTokenGrassmann

/-!
## 2. RoPE-Invariant Key-Routing Pullback & Recursive Multi-Hop Kraus Conservation
-/

section RoPEKeyAndMultiHopKraus

/-- Completely positive (Kraus) static pullback operator `Φ_M(E) = ∑ k, (M k)ᵀ * E * (M k)`. -/
def krausPullback {ι m n : Type*} [Fintype ι] [Fintype m]
    (M : ι → Matrix m n ℝ) (E : Matrix m m ℝ) : Matrix n n ℝ :=
  ∑ k : ι, (M k)ᵀ * E * M k

theorem krausPullback_isSymm {ι m n : Type*} [Fintype ι] [Fintype m]
    (M : ι → Matrix m n ℝ) (E : Matrix m m ℝ) (hE : E.IsSymm) :
    (krausPullback M E).IsSymm := by
  unfold krausPullback Matrix.IsSymm
  rw [Matrix.transpose_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hE.eq, Matrix.mul_assoc]

private lemma krausPullback_twoHop_eq_sum {ι₁ ι₂ r m n : Type*}
    [Fintype ι₁] [Fintype ι₂] [Fintype r] [Fintype m]
    (B : Matrix r m ℝ) (M₂ : ι₂ → Matrix m m ℝ) (M₁ : ι₁ → Matrix m n ℝ) :
    krausPullback M₁ (krausPullback M₂ (Bᵀ * B)) =
      ∑ k₁ : ι₁, ∑ k₂ : ι₂, (B * M₂ k₂ * M₁ k₁)ᵀ * (B * M₂ k₂ * M₁ k₁) := by
  unfold krausPullback
  refine Finset.sum_congr rfl fun k₁ _ => ?_
  rw [Matrix.mul_sum, Matrix.sum_mul]
  refine Finset.sum_congr rfl fun k₂ _ => ?_
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-- **Exact 2-Hop Recursive Kraus Pullback Quadratic Form:**
`vᵀ Φ₁(Φ₂(Bᵀ B)) v = ∑_{k₁, k₂} ‖B M₂(k₂) M₁(k₁) v‖₂² ≥ 0`. -/
theorem krausPullback_twoHop_quadForm {ι₁ ι₂ r m n : Type*}
    [Fintype ι₁] [Fintype ι₂] [Fintype r] [Fintype m] [Fintype n]
    (B : Matrix r m ℝ) (M₂ : ι₂ → Matrix m m ℝ) (M₁ : ι₁ → Matrix m n ℝ) (v : n → ℝ) :
    v ⬝ᵥ (krausPullback M₁ (krausPullback M₂ (Bᵀ * B))).mulVec v =
      ∑ k₁ : ι₁, ∑ k₂ : ι₂, ∑ a : r, ((B * M₂ k₂ * M₁ k₁).mulVec v a) ^ 2 := by
  rw [krausPullback_twoHop_eq_sum, Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun k₁ _ => ?_
  rw [Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun k₂ _ => ?_
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  simp only [dotProduct, sq]

/-- **Exact 2-Hop Recursive Kraus Zero-Leakage Conservation:** for any orthogonal projector `P`
(`Pᵀ = P`, `P * P = P`), `tr(Φ₁(Φ₂(Bᵀ B)) * P) = 0 ↔ ∀ k₁ k₂, B M₂(k₂) M₁(k₁) P = 0`. -/
theorem krausPullback_twoHop_zero_leakage_iff {ι₁ ι₂ r m n : Type*}
    [Fintype ι₁] [Fintype ι₂] [Fintype r] [Fintype m] [Fintype n] [DecidableEq n]
    (B : Matrix r m ℝ) (M₂ : ι₂ → Matrix m m ℝ) (M₁ : ι₁ → Matrix m n ℝ)
    (P : Matrix n n ℝ) (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (krausPullback M₁ (krausPullback M₂ (Bᵀ * B)) * P).trace = 0 ↔
      ∀ k₁ : ι₁, ∀ k₂ : ι₂, B * M₂ k₂ * M₁ k₁ * P = 0 := by
  rw [krausPullback_twoHop_eq_sum, Matrix.sum_mul, Matrix.trace_sum]
  have hinner : ∀ k₁ : ι₁,
      ((∑ k₂ : ι₂, (B * M₂ k₂ * M₁ k₁)ᵀ * (B * M₂ k₂ * M₁ k₁)) * P).trace =
        ∑ k₂ : ι₂, ∑ a : r, ∑ j : n, ((B * M₂ k₂ * M₁ k₁ * P) a j) ^ 2 := by
    intro k₁
    rw [Matrix.sum_mul, Matrix.trace_sum]
    refine Finset.sum_congr rfl fun k₂ _ =>
      circuit_key_trace_eq_frobSq (B * M₂ k₂ * M₁ k₁) P hPsym hPidem
  simp_rw [hinner]
  constructor
  · intro hsum k₁ k₂
    have hk1 : ∑ k₂' : ι₂, ∑ a : r, ∑ j : n, ((B * M₂ k₂' * M₁ k₁ * P) a j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
          Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hsum k₁ (Finset.mem_univ k₁)
    have hk2 : ∑ a : r, ∑ j : n, ((B * M₂ k₂ * M₁ k₁ * P) a j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).mp
        hk1 k₂ (Finset.mem_univ k₂)
    exact (circuit_key_zero_leakage_iff_trace_zero (B * M₂ k₂ * M₁ k₁) P hPsym hPidem).mp
      (by rw [circuit_key_trace_eq_frobSq _ P hPsym hPidem, hk2])
  · intro hall
    refine Finset.sum_eq_zero fun k₁ _ => Finset.sum_eq_zero fun k₂ _ => ?_
    have hz := (circuit_key_zero_leakage_iff_trace_zero (B * M₂ k₂ * M₁ k₁) P hPsym hPidem).mpr
      (hall k₁ k₂)
    rw [← circuit_key_trace_eq_frobSq _ P hPsym hPidem, hz]

/-- **Exact RoPE Orthogonal Left-Invariance of Static Key/OV Pullback:** for any head-wise
orthogonal rotary family `R h` (`(R h)ᵀ * R h = 1`), `ovPullbackOp (fun h => R h * M h) = ovPullbackOp M`. -/
theorem ovPullbackOp_left_orth_invariant {ι r n : Type*} [Fintype ι] [Fintype r] [DecidableEq r]
    (M : ι → Matrix r n ℝ) (R : ι → Matrix r r ℝ) (hR : ∀ h : ι, (R h)ᵀ * R h = 1) :
    ovPullbackOp (fun h => R h * M h) = ovPullbackOp M := by
  unfold ovPullbackOp
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (R h)ᵀ (R h) (M h),
    hR h, Matrix.one_mul]

/-- **RoPE-Invariant Key-Routing Zero-Leakage Conservation:** for any fixed orthogonal rotary
family `R h` (`(R h)ᵀ * R h = 1`) and orthogonal projector `P`,
`tr(G_Key * P) = 0 ↔ ∀ h, R h * M h * P = 0`. -/
theorem rope_invariant_key_zero_leakage_iff {ι r n : Type*}
    [Fintype ι] [Fintype r] [Fintype n] [DecidableEq r] [DecidableEq n]
    (M : ι → Matrix r n ℝ) (R : ι → Matrix r r ℝ) (hR : ∀ h : ι, (R h)ᵀ * R h = 1)
    (P : Matrix n n ℝ) (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (ovPullbackOp M * P).trace = 0 ↔ ∀ h : ι, R h * M h * P = 0 := by
  rw [← ovPullbackOp_left_orth_invariant M R hR]
  exact ovPullbackOp_zero_leakage_iff (fun h => R h * M h) P hPsym hPidem

/-- **Exact GQA Factored Contraction Identity:** factoring shared KV-group value projections
`W_V g` outside the grouped query-head sum `∑_r (B g r)ᵀ * (B g r)` equals the full
multi-head OV pullback `∑_{g, r} (B g r * W_V g)ᵀ * (B g r * W_V g)` identically. -/
theorem gqa_ov_factored_contraction {G Rep r dh n : Type*}
    [Fintype G] [Fintype Rep] [Fintype r] [Fintype dh]
    (B : G → Rep → Matrix r dh ℝ) (WV : G → Matrix dh n ℝ) :
    (∑ g : G, (WV g)ᵀ * (∑ q : Rep, (B g q)ᵀ * B g q) * WV g) =
      ∑ g : G, ∑ q : Rep, (B g q * WV g)ᵀ * (B g q * WV g) := by
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Matrix.mul_sum, Matrix.sum_mul]
  refine Finset.sum_congr rfl fun q _ => ?_
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

end RoPEKeyAndMultiHopKraus

/-!
## 3. Exact Dinkelbach Orthogonal Trace-Ratio Law
-/

section DinkelbachTraceRatio

/-- **Exact Dinkelbach Monotonicity:** if `P_next` achieves at least as large a value of
`tr(Q * (A - ρ • M))` as `P` at `ρ = tr(P A) / tr(P M)` (with positive denominators),
then the trace-ratio increases monotonically: `tr(P A)/tr(P M) ≤ tr(P_next A)/tr(P_next M)`. -/
theorem dinkelbach_trace_ratio_monotone {n : Type*} [Fintype n] [DecidableEq n]
    (A M P P_next : Matrix n n ℝ)
    (hPM : 0 < (P * M).trace) (hPnM : 0 < (P_next * M).trace)
    (hmax : (P * (A - ((P * A).trace / (P * M).trace) • M)).trace ≤
            (P_next * (A - ((P * A).trace / (P * M).trace) • M)).trace) :
    (P * A).trace / (P * M).trace ≤ (P_next * A).trace / (P_next * M).trace := by
  set ρ := (P * A).trace / (P * M).trace
  have hP0 : (P * (A - ρ • M)).trace = 0 := by
    rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
    have hne : (P * M).trace ≠ 0 := ne_of_gt hPM
    dsimp [ρ]
    field_simp [hne]
    ring
  have hPn_nonneg : 0 ≤ (P_next * A).trace - ρ * (P_next * M).trace := by
    have h1 : 0 ≤ (P_next * (A - ρ • M)).trace := by linarith
    rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul] at h1
    exact h1
  rw [le_div_iff₀ hPnM]
  linarith

/-- **Exact Dinkelbach Global Optimality Certificate:** over any family `C` of matrices with
strictly positive denominator `tr(Q M) > 0`, `P_star ∈ C` globally maximizes `tr(Q A) / tr(Q M)`
if and only if `tr(Q (A - ρ* • M)) ≤ 0` for all `Q ∈ C` (attaining `0` at `P_star`). -/
theorem dinkelbach_trace_ratio_global_opt_iff {n : Type*} [Fintype n] [DecidableEq n]
    (A M P_star : Matrix n n ℝ) (C : Set (Matrix n n ℝ))
    (hPstar_mem : P_star ∈ C) (hpos : ∀ Q ∈ C, 0 < (Q * M).trace) :
    (∀ Q ∈ C, (Q * A).trace / (Q * M).trace ≤ (P_star * A).trace / (P_star * M).trace) ↔
      ((∀ Q ∈ C, (Q * (A - ((P_star * A).trace / (P_star * M).trace) • M)).trace ≤ 0) ∧
        (P_star * (A - ((P_star * A).trace / (P_star * M).trace) • M)).trace = 0) := by
  set ρ := (P_star * A).trace / (P_star * M).trace
  have hP0 : (P_star * (A - ρ • M)).trace = 0 := by
    rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
    have hne : (P_star * M).trace ≠ 0 := ne_of_gt (hpos P_star hPstar_mem)
    dsimp [ρ]
    field_simp [hne]
    ring
  constructor
  · intro hopt
    refine ⟨fun Q hQ => ?_, hP0⟩
    have hQpos : 0 < (Q * M).trace := hpos Q hQ
    have hle : (Q * A).trace ≤ ρ * (Q * M).trace := (div_le_iff₀ hQpos).mp (hopt Q hQ)
    rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]
    linarith
  · rintro ⟨hle, _⟩ Q hQ
    have hQpos : 0 < (Q * M).trace := hpos Q hQ
    have h1 := hle Q hQ
    rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul] at h1
    rw [div_le_iff₀ hQpos]
    linarith

/-- **Strict Matrix Separation over Fixed-`γ` Additive Subtraction (`ℝ²`):**
on `A = diag(10, 1)`, `B = diag(1, 0)` with orthogonal rank-1 projectors `P₀ = diag(1, 0)`
(leaking) and `P₁ = diag(0, 1)` (zero-leakage), EVERY fixed `γ ∈ [0, 9)` strictly prefers
leaking `P₀`, whereas Dinkelbach trace-ratio with `M = B + ε I` strictly prefers zero-leakage
`P₁` for EVERY `ε ∈ (0, 1/10)`. -/
theorem dinkelbach_strict_separation_over_additive :
    let A : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![10, 1]
    let B : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
    let P₀ : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
    let P₁ : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![0, 1]
    P₀.IsSymm ∧ P₀ * P₀ = P₀ ∧ P₁.IsSymm ∧ P₁ * P₁ = P₁ ∧
    (∀ γ : ℝ, 0 ≤ γ → γ < 9 → (P₁ * (A - γ • B)).trace < (P₀ * (A - γ • B)).trace) ∧
    (∀ ε : ℝ, 0 < ε → ε < (1 / 10 : ℝ) →
      (P₀ * A).trace / (P₀ * (B + ε • (1 : Matrix (Fin 2) (Fin 2) ℝ))).trace <
      (P₁ * A).trace / (P₁ * (B + ε • (1 : Matrix (Fin 2) (Fin 2) ℝ))).trace) := by
  intro A B P₀ P₁
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · change (Matrix.diagonal ![(1 : ℝ), 0])ᵀ = Matrix.diagonal ![1, 0]
    rw [Matrix.diagonal_transpose]
  · change Matrix.diagonal ![(1 : ℝ), 0] * Matrix.diagonal ![1, 0] = Matrix.diagonal ![1, 0]
    rw [Matrix.diagonal_mul_diagonal]; congr 1; ext i; fin_cases i <;> norm_num
  · change (Matrix.diagonal ![(0 : ℝ), 1])ᵀ = Matrix.diagonal ![0, 1]
    rw [Matrix.diagonal_transpose]
  · change Matrix.diagonal ![(0 : ℝ), 1] * Matrix.diagonal ![0, 1] = Matrix.diagonal ![0, 1]
    rw [Matrix.diagonal_mul_diagonal]; congr 1; ext i; fin_cases i <;> norm_num
  · intro γ _ hγ
    have h0 : (P₀ * (A - γ • B)).trace = 10 - γ := by
      simp [P₀, A, B, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    have h1 : (P₁ * (A - γ • B)).trace = 1 := by
      simp [P₁, A, B, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    linarith
  · intro ε hε0 hε1
    have h0A : (P₀ * A).trace = 10 := by
      simp [P₀, A, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    have h1A : (P₁ * A).trace = 1 := by
      simp [P₁, A, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    have h0M : (P₀ * (B + ε • (1 : Matrix (Fin 2) (Fin 2) ℝ))).trace = 1 + ε := by
      simp [P₀, B, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    have h1M : (P₁ * (B + ε • (1 : Matrix (Fin 2) (Fin 2) ℝ))).trace = ε := by
      simp [P₁, B, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two]
    rw [h0A, h1A, h0M, h1M, div_lt_div_iff₀ (by linarith : 0 < 1 + ε) hε0]
    linarith

end DinkelbachTraceRatio

/-!
## 4. Orthogonal Geometric Floor & Exact Oblique Biorthogonal Zero-Residual Theorem
-/

section OrthogonalFloorAndObliqueClosure

/-- **Orthogonal-Projector Disentanglement Impossibility:** no symmetric operator `P = Pᵀ`
can satisfy `P a = a` and `P b = 0` unless `a ⬝ᵥ b = 0`. -/
theorem symm_projector_disentangle_implies_orth {n : Type*} [Fintype n]
    (P : Matrix n n ℝ) (hP : P.IsSymm) (a b : n → ℝ)
    (ha : P.mulVec a = a) (hb : P.mulVec b = 0) :
    a ⬝ᵥ b = 0 := by
  calc
    a ⬝ᵥ b = (P.mulVec a) ⬝ᵥ b := by rw [ha]
    _ = a ⬝ᵥ (Pᵀ.mulVec b) := by
      rw [← Matrix.vecMul_transpose P a, Matrix.dotProduct_mulVec]
    _ = a ⬝ᵥ (P.mulVec b) := by rw [hP.eq]
    _ = 0 := by rw [hb, dotProduct_zero]

/-- Exact rank-1 oblique biorthogonal projector `P_obl = a a_tildeᵀ` where
`a_tilde = (a - (a · b) b) / (1 - (a · b)²)`. -/
noncomputable def obliqueBiorthProj {n : Type*} [Fintype n] (a b : n → ℝ) : Matrix n n ℝ :=
  let ρ := a ⬝ᵥ b
  Matrix.of fun i j => a i * ((a j - ρ * b j) / (1 - ρ ^ 2))

theorem obliqueBiorthProj_exact_cause_and_zero_isolate {n : Type*} [Fintype n]
    (a b : n → ℝ) (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hρ : 1 - (a ⬝ᵥ b) ^ 2 ≠ 0) :
    (obliqueBiorthProj a b).mulVec a = a ∧ (obliqueBiorthProj a b).mulVec b = 0 := by
  set ρ := a ⬝ᵥ b
  have hba : b ⬝ᵥ a = ρ := dotProduct_comm b a
  have hlin : ∀ c : n → ℝ, ∀ i : n,
      (obliqueBiorthProj a b).mulVec c i =
        a i * ((a ⬝ᵥ c - ρ * (b ⬝ᵥ c)) / (1 - ρ ^ 2)) := by
    intro c i
    change ∑ j : n, a i * ((a j - ρ * b j) / (1 - ρ ^ 2)) * c j =
      a i * (((∑ j : n, a j * c j) - ρ * (∑ j : n, b j * c j)) / (1 - ρ ^ 2))
    rw [sub_div, mul_sub, Finset.mul_sum, Finset.sum_div, Finset.sum_div,
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  constructor
  · ext i
    rw [hlin a i, ha, hba]
    field_simp [hρ]
  · ext i
    rw [hlin b i, hb]
    simp [ρ]

theorem obliqueBiorthProj_idem {n : Type*} [Fintype n]
    (a b : n → ℝ) (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hρ : 1 - (a ⬝ᵥ b) ^ 2 ≠ 0) :
    obliqueBiorthProj a b * obliqueBiorthProj a b = obliqueBiorthProj a b := by
  have hca := (obliqueBiorthProj_exact_cause_and_zero_isolate a b ha hb hρ).1
  ext i j
  simp only [Matrix.mul_apply]
  have hrow :
      (∑ k : n, obliqueBiorthProj a b i k * obliqueBiorthProj a b k j) =
      ((obliqueBiorthProj a b).mulVec a i) * ((a j - (a ⬝ᵥ b) * b j) / (1 - (a ⬝ᵥ b) ^ 2)) := by
    simp only [Matrix.mulVec, dotProduct, obliqueBiorthProj, Matrix.of_apply, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hrow, hca]
  rfl

/-- **Exact Tight Orthogonal-Projector Residual Floor:** for EVERY symmetric idempotent
projector `P` (`Pᵀ = P`, `P * P = P`, any rank `k`) and unit vectors `a, b`,
`1 - √(1 - (a · b)²) ≤ ‖(I - P) a‖² + ‖P b‖²`. -/
theorem orthogonal_projector_residual_floor {n : Type*} [Fintype n] [DecidableEq n]
    (P : Matrix n n ℝ) (hPsym : P.IsSymm) (hPidem : P * P = P)
    (a b : n → ℝ) (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) :
    1 - Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) ≤
      (a - P.mulVec a) ⬝ᵥ (a - P.mulVec a) + (P.mulVec b) ⬝ᵥ (P.mulVec b) := by
  set u := P.mulVec a
  set v := P.mulVec b
  set u' := ((1 : Matrix n n ℝ) - P).mulVec a
  set v' := ((1 : Matrix n n ℝ) - P).mulVec b
  have hu'_eq : u' = a - u := by
    simp [u', u, Matrix.sub_mulVec, Matrix.one_mulVec]
  have hv'_eq : v' = b - v := by
    simp [v', v, Matrix.sub_mulVec, Matrix.one_mulVec]
  have ha_split : 1 = u ⬝ᵥ u + u' ⬝ᵥ u' := by
    rw [← ha]
    exact pythagorean_normSq_split P hPsym hPidem a
  have hb_split : 1 = v ⬝ᵥ v + v' ⬝ᵥ v' := by
    rw [← hb]
    exact pythagorean_normSq_split P hPsym hPidem b
  have hnn : ∀ w : n → ℝ, 0 ≤ w ⬝ᵥ w := fun w => by
    simpa [dotProduct, sq] using Finset.sum_nonneg fun i _ => sq_nonneg (w i)
  have hu_nn : 0 ≤ u ⬝ᵥ u := hnn u
  have hv_nn : 0 ≤ v ⬝ᵥ v := hnn v
  have hu'_nn : 0 ≤ u' ⬝ᵥ u' := hnn u'
  have hv'_nn : 0 ≤ v' ⬝ᵥ v' := hnn v'
  have horth_uv' : u ⬝ᵥ v' = 0 := by
    have hstep : u ⬝ᵥ v' = a ⬝ᵥ (Pᵀ * ((1 : Matrix n n ℝ) - P)).mulVec b := by
      simp only [u, v']
      rw [← Matrix.vecMul_transpose P a, ← Matrix.dotProduct_mulVec, ← Matrix.mulVec_mulVec]
    rw [hstep, hPsym.eq, Matrix.mul_sub, Matrix.mul_one, hPidem, sub_self, Matrix.zero_mulVec,
      dotProduct_zero]
  have horth_u'v : u' ⬝ᵥ v = 0 := by
    have hstep : u' ⬝ᵥ v = a ⬝ᵥ (((1 : Matrix n n ℝ) - P)ᵀ * P).mulVec b := by
      simp only [u', v]
      rw [← Matrix.vecMul_transpose ((1 : Matrix n n ℝ) - P) a, ← Matrix.dotProduct_mulVec,
        ← Matrix.mulVec_mulVec]
    rw [hstep, Matrix.transpose_sub, Matrix.transpose_one, hPsym.eq, Matrix.sub_mul,
      Matrix.one_mul, hPidem, sub_self, Matrix.zero_mulVec, dotProduct_zero]
  have hab_split : a ⬝ᵥ b = u ⬝ᵥ v + u' ⬝ᵥ v' := by
    have ha_sum : a = u + u' := by rw [hu'_eq]; abel
    have hb_sum : b = v + v' := by rw [hv'_eq]; abel
    conv_lhs => rw [ha_sum, hb_sum]
    rw [add_dotProduct, dotProduct_add, dotProduct_add, horth_uv', horth_u'v]
    ring
  have hcs : ∀ p q : n → ℝ, |p ⬝ᵥ q| ≤ Real.sqrt (p ⬝ᵥ p) * Real.sqrt (q ⬝ᵥ q) := by
    intro p q
    have hsq : (p ⬝ᵥ q) ^ 2 ≤ (p ⬝ᵥ p) * (q ⬝ᵥ q) := by
      simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset n) p q
    have h1 : |p ⬝ᵥ q| ≤ Real.sqrt ((p ⬝ᵥ p) * (q ⬝ᵥ q)) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_mul (hnn p)] at h1
  set x := Real.sqrt (u ⬝ᵥ u)
  set y := Real.sqrt (v ⬝ᵥ v)
  set x' := Real.sqrt (u' ⬝ᵥ u')
  set y' := Real.sqrt (v' ⬝ᵥ v')
  have hx2 : x ^ 2 = u ⬝ᵥ u := Real.sq_sqrt hu_nn
  have hy2 : y ^ 2 = v ⬝ᵥ v := Real.sq_sqrt hv_nn
  have hx'2 : x' ^ 2 = u' ⬝ᵥ u' := Real.sq_sqrt hu'_nn
  have hy'2 : y' ^ 2 = v' ⬝ᵥ v' := Real.sq_sqrt hv'_nn
  have hrho_le : |a ⬝ᵥ b| ≤ x * y + x' * y' := by
    calc
      |a ⬝ᵥ b| = |u ⬝ᵥ v + u' ⬝ᵥ v'| := by rw [hab_split]
      _ ≤ |u ⬝ᵥ v| + |u' ⬝ᵥ v'| := abs_add_le _ _
      _ ≤ x * y + x' * y' := add_le_add (hcs u v) (hcs u' v')
  have hrho_sq : (a ⬝ᵥ b) ^ 2 ≤ (x * y + x' * y') ^ 2 := by
    have h0 : 0 ≤ |a ⬝ᵥ b| := abs_nonneg _
    have h1 : |a ⬝ᵥ b| ^ 2 ≤ (x * y + x' * y') ^ 2 := by nlinarith
    simpa [sq_abs] using h1
  have hsum_x : x ^ 2 + x' ^ 2 = 1 := by linarith
  have hsum_y : y ^ 2 + y' ^ 2 = 1 := by linarith
  have hlag1 : (x * y + x' * y') ^ 2 + (x * y' - y * x') ^ 2 = 1 := by
    calc
      (x * y + x' * y') ^ 2 + (x * y' - y * x') ^ 2 = (x ^ 2 + x' ^ 2) * (y ^ 2 + y' ^ 2) := by ring
      _ = 1 := by rw [hsum_x, hsum_y]; norm_num
  have hlag2 : (x * y' + y * x') ^ 2 + (x * y - x' * y') ^ 2 = 1 := by
    calc
      (x * y' + y * x') ^ 2 + (x * y - x' * y') ^ 2 = (x ^ 2 + x' ^ 2) * (y ^ 2 + y' ^ 2) := by ring
      _ = 1 := by rw [hsum_x, hsum_y]; norm_num
  have hfac : x ^ 2 - y ^ 2 = (x * y' - y * x') * (x * y' + y * x') := by
    have hx' : x' ^ 2 = 1 - x ^ 2 := by linarith
    have hy' : y' ^ 2 = 1 - y ^ 2 := by linarith
    symm
    calc
      (x * y' - y * x') * (x * y' + y * x') = x ^ 2 * y' ^ 2 - y ^ 2 * x' ^ 2 := by ring
      _ = x ^ 2 * (1 - y ^ 2) - y ^ 2 * (1 - x ^ 2) := by rw [hy', hx']
      _ = x ^ 2 - y ^ 2 := by ring
  have hsq_le : (x ^ 2 - y ^ 2) ^ 2 ≤ 1 - (a ⬝ᵥ b) ^ 2 := by
    have hle1 : (x * y' + y * x') ^ 2 ≤ 1 := by
      have hnn2 : 0 ≤ (x * y - x' * y') ^ 2 := sq_nonneg _
      linarith
    have hstep1 : (x ^ 2 - y ^ 2) ^ 2 ≤ (x * y' - y * x') ^ 2 := by
      rw [hfac, mul_pow]
      have hnn1 : 0 ≤ (x * y' - y * x') ^ 2 := sq_nonneg _
      calc
        (x * y' - y * x') ^ 2 * (x * y' + y * x') ^ 2
          ≤ (x * y' - y * x') ^ 2 * 1 := mul_le_mul_of_nonneg_left hle1 hnn1
        _ = (x * y' - y * x') ^ 2 := mul_one _
    linarith
  have hdiff_le : x ^ 2 - y ^ 2 ≤ Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) := by
    calc
      x ^ 2 - y ^ 2 ≤ |x ^ 2 - y ^ 2| := le_abs_self _
      _ = Real.sqrt ((x ^ 2 - y ^ 2) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) := Real.sqrt_le_sqrt hsq_le
  rw [← hu'_eq]
  linarith

end OrthogonalFloorAndObliqueClosure

/-!
## 5. Second-Order Grassmann Geodesic Curvature & Discrete Level-Shifted SCF Trust Region
-/

section GrassmannWeingartenAndDiscreteSCF

/-- **Grassmann Tangent Anticommutation:** any tangent `Δ` (`P Δ + Δ P = Δ`) anticommutes with
the reflection `J = 2 P - 1`. -/
theorem grassmann_tangent_anticomm {n : Type*} [Fintype n] [DecidableEq n]
    (P Δ : Matrix n n ℝ) (hT : P * Δ + Δ * P = Δ) :
    Δ * ((2 : ℝ) • P - 1) = -(((2 : ℝ) • P - 1) * Δ) := by
  have h2 : (2 : ℝ) • (P * Δ) + (2 : ℝ) • (Δ * P) = (2 : ℝ) • Δ := by
    rw [← smul_add, hT]
  rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one,
    Matrix.one_mul, neg_sub]
  rw [eq_sub_iff_add_eq]
  calc
    (2 : ℝ) • (Δ * P) - Δ + (2 : ℝ) • (P * Δ)
      = ((2 : ℝ) • (P * Δ) + (2 : ℝ) • (Δ * P)) - Δ := by abel
    _ = (2 : ℝ) • Δ - Δ := by rw [h2]
    _ = Δ := by
      rw [two_smul]
      abel

/-- **Grassmann Tangent Block-Diagonal Square:** `Δ²` commutes with `P` whenever `P Δ + Δ P = Δ`. -/
theorem grassmann_tangent_sq_comm {n : Type*} [Fintype n] [DecidableEq n]
    (P Δ : Matrix n n ℝ) (hT : P * Δ + Δ * P = Δ) :
    (Δ * Δ) * P = P * (Δ * Δ) := by
  have hDP : Δ * P = Δ - P * Δ := eq_sub_of_add_eq' hT
  calc
    (Δ * Δ) * P = Δ * (Δ * P) := Matrix.mul_assoc Δ Δ P
    _ = Δ * (Δ - P * Δ) := by rw [hDP]
    _ = Δ * Δ - (Δ * P) * Δ := by rw [Matrix.mul_sub, Matrix.mul_assoc]
    _ = Δ * Δ - (Δ - P * Δ) * Δ := by rw [hDP]
    _ = P * (Δ * Δ) := by rw [Matrix.sub_mul, Matrix.mul_assoc]; abel

/-- **Exact Grassmann Geodesic Second Derivative:** along `P(t) = e^{t Ω} P e^{-t Ω}` with
`Ω = [Δ, P]`, `P''(0) = [Ω, Δ] = 2 (I - 2 P) Δ²`. -/
theorem grassmann_geodesic_second_deriv {n : Type*} [Fintype n] [DecidableEq n]
    (P Δ : Matrix n n ℝ) (hT : P * Δ + Δ * P = Δ) :
    let Ω := Δ * P - P * Δ
    Ω * Δ - Δ * Ω = (2 : ℝ) • ((1 - (2 : ℝ) • P) * (Δ * Δ)) := by
  intro Ω
  have hDP : Δ * P = Δ - P * Δ := eq_sub_of_add_eq' hT
  have hcomm := grassmann_tangent_sq_comm P Δ hT
  have hDPD : (Δ * P) * Δ = Δ * Δ - P * (Δ * Δ) := by
    rw [hDP, Matrix.sub_mul, Matrix.mul_assoc]
  have h1 : Ω * Δ - Δ * Ω = (2 : ℝ) • ((Δ * P) * Δ) - P * (Δ * Δ) - (Δ * Δ) * P := by
    dsimp [Ω]
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc, Matrix.mul_assoc, Matrix.mul_assoc,
      two_smul]
    abel
  rw [h1, hDPD, hcomm, Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul]
  module

/-- **Exact Weingarten Curvature in Spectral Eigenbasis:** for `S = diag(lam)` and spectral
projector `P = diag(1_I)`, `2 tr(S (2P - I) Δ²) = 2 ∑_{i ∈ I} ∑_{j ∉ I} (lam i - lam j) (Δ i j)²`. -/
theorem grassmann_weingarten_diagonal {n : Type*} [Fintype n] [DecidableEq n]
    (lam : n → ℝ) (I : Finset n) (Δ : Matrix n n ℝ) (hΔsym : Δ.IsSymm)
    (hT : Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0) * Δ +
          Δ * Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0) = Δ) :
    let P := Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0)
    (2 : ℝ) * (Matrix.diagonal lam * ((2 : ℝ) • P - 1) * (Δ * Δ)).trace =
      (2 : ℝ) * ∑ i ∈ I, ∑ j ∈ Iᶜ, (lam i - lam j) * (Δ i j) ^ 2 := by
  intro P
  have hΔ_off : ∀ i j : n, (i ∈ I ∧ j ∈ I) ∨ (i ∉ I ∧ j ∉ I) → Δ i j = 0 := by
    intro i j h
    have hij := congrFun (congrFun hT i) j
    simp only [Matrix.add_apply, Matrix.diagonal_mul, Matrix.mul_diagonal] at hij
    rcases h with ⟨hi, hj⟩ | ⟨hi, hj⟩
    · simp only [hi, hj, ↓reduceIte, one_mul, mul_one] at hij
      linarith
    · simp only [hi, hj, ↓reduceIte, zero_mul, mul_zero, add_zero] at hij
      exact hij.symm
  have hsym : ∀ i j : n, Δ j i = Δ i j := fun i j => by
    have h := congrFun (congrFun hΔsym.eq i) j
    simpa [Matrix.transpose_apply] using h
  have hdiag : (Matrix.diagonal lam * ((2 : ℝ) • P - 1) * (Δ * Δ)).trace =
      ∑ i : n, lam i * (if i ∈ I then (1 : ℝ) else -1) * ∑ j : n, (Δ i j) ^ 2 := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_assoc, Matrix.diagonal_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hrow : (((2 : ℝ) • P - 1) * (Δ * Δ)) i i =
        (if i ∈ I then (1 : ℝ) else -1) * ∑ j : n, (Δ i j) ^ 2 := by
      rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, Matrix.sub_apply, Matrix.smul_apply,
        smul_eq_mul]
      dsimp only [P]
      rw [Matrix.diagonal_mul]
      have hsq : (Δ * Δ) i i = ∑ j : n, (Δ i j) ^ 2 := by
        simp only [Matrix.mul_apply]
        refine Finset.sum_congr rfl fun j _ => by rw [hsym i j, sq]
      rw [hsq]
      split_ifs <;> ring
    rw [hrow]
    ring
  rw [hdiag]
  congr 1
  rw [← Finset.sum_add_sum_compl I]
  have hpos :
      (∑ i ∈ I, lam i * (if i ∈ I then (1 : ℝ) else -1) * ∑ j : n, (Δ i j) ^ 2) =
      ∑ i ∈ I, ∑ j ∈ Iᶜ, lam i * (Δ i j) ^ 2 := by
    refine Finset.sum_congr rfl fun i hi => ?_
    simp only [hi, ↓reduceIte, mul_one, Finset.mul_sum]
    rw [← Finset.sum_add_sum_compl I]
    have hz : (∑ j ∈ I, lam i * (Δ i j) ^ 2) = 0 :=
      Finset.sum_eq_zero fun j hj => by rw [hΔ_off i j (Or.inl ⟨hi, hj⟩)]; ring
    rw [hz, zero_add]
  have hneg :
      (∑ i ∈ Iᶜ, lam i * (if i ∈ I then (1 : ℝ) else -1) * ∑ j : n, (Δ i j) ^ 2) =
      -(∑ i ∈ I, ∑ j ∈ Iᶜ, lam j * (Δ i j) ^ 2) := by
    have h1 :
        (∑ i ∈ Iᶜ, lam i * (if i ∈ I then (1 : ℝ) else -1) * ∑ j : n, (Δ i j) ^ 2) =
        ∑ i ∈ Iᶜ, ∑ j ∈ I, -(lam i * (Δ j i) ^ 2) := by
      refine Finset.sum_congr rfl fun i hi => ?_
      have hni : i ∉ I := Finset.mem_compl.mp hi
      simp only [hni, ↓reduceIte]
      rw [← Finset.sum_add_sum_compl I]
      have hz : (∑ j ∈ Iᶜ, (Δ i j) ^ 2) = 0 :=
        Finset.sum_eq_zero fun j hj => by
          rw [hΔ_off i j (Or.inr ⟨hni, Finset.mem_compl.mp hj⟩)]; ring
      rw [hz, add_zero, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by rw [hsym j i]; ring
    rw [h1, Finset.sum_comm, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_neg_distrib]
  rw [hpos, hneg, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- **General Rank-`k` Grassmann Projector Frobenius Distance:** for any two symmetric idempotent
projectors `P, P'` of equal trace `k`, `‖P' - P‖_F² = 2 (k - tr(P' P))`. -/
theorem rank_k_projector_frobSq {n : Type*} [Fintype n] [DecidableEq n]
    (P P' : Matrix n n ℝ) (k : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) (hPtr : P.trace = k)
    (hP'sym : P'.IsSymm) (hP'idem : P' * P' = P') (hP'tr : P'.trace = k) :
    ∑ i : n, ∑ j : n, ((P' - P) i j) ^ 2 = 2 * (k - (P' * P).trace) := by
  have htr_frob :
      ∑ i : n, ∑ j : n, ((P' - P) i j) ^ 2 = ((P' - P)ᵀ * (P' - P)).trace := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [htr_frob, Matrix.transpose_sub, hP'sym.eq, hPsym.eq, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.mul_sub, hP'idem, hPidem, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub,
    hP'tr, hPtr, Matrix.trace_mul_comm P P']
  ring

/-- **Discrete Saunders–Hillier Level-Shifted SCF Trust-Region Ascent:**
for any symmetric idempotent rank-`k` projectors `P, P'` and shift `μ`, maximizing
`tr(Q * (μ P + S))` yields exact finite-step ascent bounded below by `(μ / 2) ‖P' - P‖_F²`. -/
theorem discrete_level_shifted_scf_ascent {n : Type*} [Fintype n] [DecidableEq n]
    (S P P' : Matrix n n ℝ) (k μ : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) (hPtr : P.trace = k)
    (hP'sym : P'.IsSymm) (hP'idem : P' * P' = P') (hP'tr : P'.trace = k)
    (hopt : (P * (μ • P + S)).trace ≤ (P' * (μ • P + S)).trace) :
    (μ / 2) * (∑ i : n, ∑ j : n, ((P' - P) i j) ^ 2) ≤ (P' * S).trace - (P * S).trace := by
  rw [rank_k_projector_frobSq P P' k hPsym hPidem hPtr hP'sym hP'idem hP'tr]
  rw [Matrix.mul_add, Matrix.mul_add, Matrix.trace_add, Matrix.trace_add,
    Matrix.mul_smul, Matrix.mul_smul, Matrix.trace_smul, Matrix.trace_smul,
    smul_eq_mul, smul_eq_mul, hPidem, hPtr] at hopt
  linarith

end GrassmannWeingartenAndDiscreteSCF

/-!
## 6. Weighted Coupled Product-Manifold Ascent, Batch Prefix Cutoff, & IOI Sign-Inversion
-/

section WeightedCoupledAndSignInversion

/-- **General Matrix-Gradient Symmetrization:** for any symmetric `P = Pᵀ` and arbitrary
matrix gradient `G`, `tr(P * G) = tr(P * ½(G + Gᵀ))`. -/
theorem trace_symm_mul_eq_symmetrized {n : Type*} [Fintype n] [DecidableEq n]
    (P G : Matrix n n ℝ) (hP : P.IsSymm) :
    (P * G).trace = (P * ((1 / 2 : ℝ) • (G + Gᵀ))).trace := by
  have hGt : (P * Gᵀ).trace = (P * G).trace := by
    calc
      (P * Gᵀ).trace = ((P * Gᵀ)ᵀ).trace := (Matrix.trace_transpose (P * Gᵀ)).symm
      _ = (G * Pᵀ).trace := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
      _ = (G * P).trace := by rw [hP.eq]
      _ = (P * G).trace := Matrix.trace_mul_comm G P
  rw [Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, Matrix.mul_add, Matrix.trace_add, hGt]
  ring

/-- **Product-Manifold Weighted Coupled Grassmann Ascent:** across a finite head family `ι` with
weights `w₁, w₂`, the joint weighted complementary tangent ascent equals the sum of squared
Frobenius commutators `∑ h, ‖[w₁ S₁(h) - w₂ S₂(h), P(h)]‖_F² ≥ 0`. -/
theorem product_weighted_coupled_ascent_eq_frobSq {ι n : Type*} [Fintype ι] [Fintype n] [DecidableEq n]
    (w₁ w₂ : ℝ) (P S₁ S₂ : ι → Matrix n n ℝ)
    (hP : ∀ h, (P h).IsSymm) (hS₁ : ∀ h, (S₁ h).IsSymm) (hS₂ : ∀ h, (S₂ h).IsSymm) :
    let Seff := fun h => w₁ • S₁ h - w₂ • S₂ h
    let Ω := fun h => Seff h * P h - P h * Seff h
    let dP := fun h => Ω h * P h - P h * Ω h
    (∑ h : ι, (w₁ * (dP h * S₁ h).trace - w₂ * (dP h * S₂ h).trace)) =
      ∑ h : ι, ∑ i : n, ∑ j : n, (Ω h i j) ^ 2 := by
  intro Seff Ω dP
  refine Finset.sum_congr rfl fun h _ => ?_
  have hSeff : (Seff h).IsSymm := by
    change (w₁ • S₁ h - w₂ • S₂ h)ᵀ = w₁ • S₁ h - w₂ • S₂ h
    rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_smul, (hS₁ h).eq, (hS₂ h).eq]
  have hred : w₁ * (dP h * S₁ h).trace - w₂ * (dP h * S₂ h).trace = (Seff h * dP h).trace := by
    conv_rhs =>
      dsimp [Seff]
      rw [Matrix.sub_mul, Matrix.trace_sub, Matrix.smul_mul, Matrix.smul_mul, Matrix.trace_smul,
        Matrix.trace_smul, smul_eq_mul, smul_eq_mul, Matrix.trace_mul_comm (S₁ h) (dP h),
        Matrix.trace_mul_comm (S₂ h) (dP h)]
  rw [hred]
  exact grassmann_first_order_ascent_eq_frobSq (Seff h) (P h) hSeff (hP h)

/-- **Product-Manifold Weighted Coupled Stationarity:** joint ascent vanishes iff every head
simultaneously commutes with its weighted difference operator `w₁ S₁(h) - w₂ S₂(h)`. -/
theorem product_weighted_coupled_stationary_iff {ι n : Type*} [Fintype ι] [Fintype n] [DecidableEq n]
    (w₁ w₂ : ℝ) (P S₁ S₂ : ι → Matrix n n ℝ)
    (hP : ∀ h, (P h).IsSymm) (hS₁ : ∀ h, (S₁ h).IsSymm) (hS₂ : ∀ h, (S₂ h).IsSymm) :
    let Seff := fun h => w₁ • S₁ h - w₂ • S₂ h
    let Ω := fun h => Seff h * P h - P h * Seff h
    let dP := fun h => Ω h * P h - P h * Ω h
    (∑ h : ι, (w₁ * (dP h * S₁ h).trace - w₂ * (dP h * S₂ h).trace)) = 0 ↔
      ∀ h : ι, Seff h * P h = P h * Seff h := by
  intro Seff Ω dP
  rw [product_weighted_coupled_ascent_eq_frobSq w₁ w₂ P S₁ S₂ hP hS₁ hS₂]
  constructor
  · intro hsum h
    have hh : ∑ i : n, ∑ j : n, (Ω h i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).mp
        hsum h (Finset.mem_univ h)
    have hSeff : (Seff h).IsSymm := by
      change (w₁ • S₁ h - w₂ • S₂ h)ᵀ = w₁ • S₁ h - w₂ • S₂ h
      rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_smul, (hS₁ h).eq, (hS₂ h).eq]
    have htr0 : (Seff h * dP h).trace = 0 := by
      rw [grassmann_first_order_ascent_eq_frobSq (Seff h) (P h) hSeff (hP h)]
      exact hh
    exact (grassmann_ascent_eq_zero_iff_commutes (Seff h) (P h) hSeff (hP h)).mp htr0
  · intro hall
    refine Finset.sum_eq_zero fun h _ => ?_
    have hcomm : (w₁ • S₁ h - w₂ • S₂ h) * P h = P h * (w₁ • S₁ h - w₂ • S₂ h) := hall h
    simp [hcomm]

/-- **Batch-Minimum Causal Prefix KV-Cache Cutoff:** for any batch of sequences `x b` with
heterogeneous intervention positions `ip b` and shared cutoff `p_cut ≤ ip b`, intervening at
`ip b` leaves every shared prefix position `j < p_cut` identical across all downstream layers `k`. -/
theorem batch_prefix_cutoff_invariance_layers {B T : ℕ} {V : Type*}
    (block : ℕ → (Fin T → V) → (Fin T → V))
    (hcausal : ∀ m : ℕ, IsCausalBlock (block m))
    (p_cut : Fin T) (ip : Fin B → Fin T) (hcut : ∀ b : Fin B, p_cut ≤ ip b)
    (x : Fin B → Fin T → V) (v : Fin B → V) :
    ∀ (b : Fin B) (k : ℕ) (j : Fin T), j < p_cut →
      applyLayers block k (Function.update (x b) (ip b) (v b)) j = applyLayers block k (x b) j := by
  intro b k j hj
  exact single_pos_intervention_kv_prefix_exact block hcausal (ip b) (x b) (v b) k j
    (lt_of_lt_of_le hj (hcut b))

/-- Exact 3-counterfactual IOI `output_token` MSE `symmOuterGrad` operator at projector `P`
for linear logit-difference readout `y(x) = b + c₁ (v₁ · x) + c₂ (v₂ · x)`:
sums `symmOuterGrad dx_k (r_k • (c₁ v₁ + c₂ v₂))` over `s1_io_flip`, `s2_io_flip`, and
`s1_ioi_flip_s2_ioi_flip`. -/
noncomputable def ioiTokGradOp {n : Type*} [Fintype n]
    (c₁ c₂ : ℝ) (v₁ v₂ : n → ℝ) (P : Matrix n n ℝ) : Matrix n n ℝ :=
  let g_dir : n → ℝ := c₁ • v₁ + c₂ • v₂
  let dx₁ : n → ℝ := (-2 : ℝ) • v₁
  let dx₂ : n → ℝ := (-2 : ℝ) • v₁ + (-2 : ℝ) • v₂
  let dx₃ : n → ℝ := (-2 : ℝ) • v₂
  let r₁ : ℝ := -(g_dir ⬝ᵥ P.mulVec dx₁)
  let r₂ : ℝ := -2 * c₂ - g_dir ⬝ᵥ P.mulVec dx₂
  let r₃ : ℝ := -2 * c₂ - g_dir ⬝ᵥ P.mulVec dx₃
  symmOuterGrad dx₁ (r₁ • g_dir) + symmOuterGrad dx₂ (r₂ • g_dir) + symmOuterGrad dx₃ (r₃ • g_dir)

private lemma symmOuterGrad_quadForm {n : Type*} [Fintype n] (u v w : n → ℝ) :
    w ⬝ᵥ (symmOuterGrad u v).mulVec w = (u ⬝ᵥ w) * (v ⬝ᵥ w) := by
  simp only [symmOuterGrad, Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.of_apply,
    smul_eq_mul]
  have h1 :
      (∑ i : n, w i * ∑ j : n, (1 / 2 : ℝ) * (u i * v j + v i * u j) * w j) =
      (1 / 2 : ℝ) * ((∑ i : n, u i * w i) * (∑ j : n, v j * w j) +
        (∑ i : n, v i * w i) * (∑ j : n, u j * w j)) := by
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [h1]
  ring

/-- **Exact IOI Un-Deflated Homotopy Quadratic Sensitivity (`P = t I`):**
for orthonormal causal directions `v₁ ⊥ v₂`, `v₂ᵀ S_tok(t I) v₂ = 2 c₂ (4 (1 - t) c₂ - 2 t c₁)`. -/
theorem ioiTokGradOp_homotopy_quadForm {n : Type*} [Fintype n] [DecidableEq n]
    (c₁ c₂ t : ℝ) (v₁ v₂ : n → ℝ)
    (hv₁ : v₁ ⬝ᵥ v₁ = 1) (hv₂ : v₂ ⬝ᵥ v₂ = 1) (horth : v₁ ⬝ᵥ v₂ = 0) :
    v₂ ⬝ᵥ (ioiTokGradOp c₁ c₂ v₁ v₂ (t • (1 : Matrix n n ℝ))).mulVec v₂ =
      2 * c₂ * (4 * (1 - t) * c₂ - 2 * t * c₁) := by
  have horth' : v₂ ⬝ᵥ v₁ = 0 := by rw [dotProduct_comm, horth]
  unfold ioiTokGradOp
  simp only [Matrix.add_mulVec, dotProduct_add, symmOuterGrad_quadForm,
    Matrix.smul_mulVec, Matrix.one_mulVec, smul_dotProduct, dotProduct_smul,
    add_dotProduct, dotProduct_add, smul_eq_mul, hv₁, hv₂, horth, horth']
  ring

/-- **Cross-Variable Residual Sign-Inversion Theorem (`IOI` `P = t I`):**
for `c₁, c₂ > 0` and orthonormal `v₁ ⊥ v₂`, the `output_token` sensitivity along `v₂` in the
3-CF MSE `symmOuterGrad` operator `S_tok(t I)` flips STRICTLY NEGATIVE iff `t > 2 c₂ / (c₁ + 2 c₂)`. -/
theorem ioi_homotopy_sign_inversion_iff {n : Type*} [Fintype n] [DecidableEq n]
    (c₁ c₂ t : ℝ) (hc₁ : 0 < c₁) (hc₂ : 0 < c₂) (v₁ v₂ : n → ℝ)
    (hv₁ : v₁ ⬝ᵥ v₁ = 1) (hv₂ : v₂ ⬝ᵥ v₂ = 1) (horth : v₁ ⬝ᵥ v₂ = 0) :
    v₂ ⬝ᵥ (ioiTokGradOp c₁ c₂ v₁ v₂ (t • (1 : Matrix n n ℝ))).mulVec v₂ < 0 ↔
      2 * c₂ / (c₁ + 2 * c₂) < t := by
  rw [ioiTokGradOp_homotopy_quadForm c₁ c₂ t v₁ v₂ hv₁ hv₂ horth]
  have hden : 0 < c₁ + 2 * c₂ := by linarith
  have h2c : 0 < 2 * c₂ := by linarith
  constructor
  · intro hlt
    have hfac : 4 * (1 - t) * c₂ - 2 * t * c₁ < 0 := by nlinarith
    rw [div_lt_iff₀ hden]
    linarith
  · intro ht
    rw [div_lt_iff₀ hden] at ht
    nlinarith

/-- **Deflated Homotopy Positivity (`P = t (I - v₁ v₁ᵀ)`):**
deflating out the `output_position` rank-1 projector `v₁ v₁ᵀ` eliminates `c₁` cross-variable
contamination identically, yielding strictly positive sensitivity `8 (1 - t) c₂² > 0` for all `t < 1`. -/
theorem ioi_deflated_homotopy_strictly_positive {n : Type*} [Fintype n] [DecidableEq n]
    (c₁ c₂ t : ℝ) (hc₂ : 0 < c₂) (ht : t < 1) (v₁ v₂ : n → ℝ)
    (hv₁ : v₁ ⬝ᵥ v₁ = 1) (hv₂ : v₂ ⬝ᵥ v₂ = 1) (horth : v₁ ⬝ᵥ v₂ = 0) :
    let P₁ : Matrix n n ℝ := Matrix.of fun i j => v₁ i * v₁ j
    0 < v₂ ⬝ᵥ (ioiTokGradOp c₁ c₂ v₁ v₂ (t • ((1 : Matrix n n ℝ) - P₁))).mulVec v₂ := by
  intro P₁
  have horth' : v₂ ⬝ᵥ v₁ = 0 := by rw [dotProduct_comm, horth]
  have hP₁v₁ : P₁.mulVec v₁ = v₁ := by
    ext i
    simp only [P₁, Matrix.mulVec, dotProduct, Matrix.of_apply]
    have h : (∑ j : n, v₁ i * v₁ j * v₁ j) = v₁ i * (v₁ ⬝ᵥ v₁) := by
      simp only [dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [h, hv₁, mul_one]
  have hP₁v₂ : P₁.mulVec v₂ = 0 := by
    ext i
    simp only [P₁, Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.zero_apply]
    have h : (∑ j : n, v₁ i * v₁ j * v₂ j) = v₁ i * (v₁ ⬝ᵥ v₂) := by
      simp only [dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [h, horth, mul_zero]
  have hval :
      v₂ ⬝ᵥ (ioiTokGradOp c₁ c₂ v₁ v₂ (t • ((1 : Matrix n n ℝ) - P₁))).mulVec v₂ =
        8 * (1 - t) * c₂ ^ 2 := by
    unfold ioiTokGradOp
    simp only [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec,
      Matrix.mulVec_add, Matrix.mulVec_smul, dotProduct_add, symmOuterGrad_quadForm,
      hP₁v₁, hP₁v₂, smul_dotProduct, dotProduct_smul, add_dotProduct, dotProduct_sub,
      dotProduct_zero, smul_eq_mul, hv₁, hv₂, horth, horth']
    ring
  rw [hval]
  have h1t : 0 < 1 - t := by linarith
  have hc2sq : 0 < c₂ ^ 2 := sq_pos_of_pos hc₂
  nlinarith

end WeightedCoupledAndSignInversion

/-!
## 7. Multi-Dimensional Principal-Angle Orthogonal Superposition Impossibility Floor
-/

section MultiDimOrthogonalSuperpositionFloor

/-- **Orthonormal Frame Projection Contraction:** for any orthonormal frame `U` (`Uᵀ * U = 1`),
`‖Uᵀ v‖₂² ≤ ‖v‖₂²` (elementary zero-spectral-theory proof via `0 ≤ ‖v - U Uᵀ v‖²`). -/
theorem orthonormal_frame_proj_le {n r : Type*} [Fintype n] [Fintype r] [DecidableEq r]
    (U : Matrix n r ℝ) (hU : Uᵀ * U = 1) (v : n → ℝ) :
    (Uᵀ.mulVec v) ⬝ᵥ (Uᵀ.mulVec v) ≤ v ⬝ᵥ v := by
  set y := Uᵀ.mulVec v
  set w := v - U.mulVec y
  have hnn : 0 ≤ w ⬝ᵥ w := by
    simpa [dotProduct, sq] using Finset.sum_nonneg fun i _ => sq_nonneg (w i)
  have hvy : v ⬝ᵥ U.mulVec y = y ⬝ᵥ y := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
  have hyy : (U.mulVec y) ⬝ᵥ (U.mulVec y) = y ⬝ᵥ y := by
    calc
      (U.mulVec y) ⬝ᵥ (U.mulVec y) = (y ᵥ* Uᵀ) ⬝ᵥ (U.mulVec y) := by rw [Matrix.vecMul_transpose]
      _ = y ⬝ᵥ (Uᵀ.mulVec (U.mulVec y)) := (Matrix.dotProduct_mulVec y Uᵀ (U.mulVec y)).symm
      _ = y ⬝ᵥ ((Uᵀ * U).mulVec y) := by rw [Matrix.mulVec_mulVec]
      _ = y ⬝ᵥ y := by rw [hU, Matrix.one_mulVec]
  have hw : w ⬝ᵥ w = v ⬝ᵥ v - y ⬝ᵥ y := by
    simp only [w, sub_dotProduct, dotProduct_sub, hvy, hyy, dotProduct_comm (U.mulVec y) v]
    ring
  linarith

/-- **Universal Multi-Dimensional Orthogonal Superposition Impossibility Floor:**
for ANY orthonormal frames `Ua : Matrix n ra ℝ` (`Uaᵀ Ua = 1`), `Ub : Matrix n rb ℝ` (`Ubᵀ Ub = 1`)
of arbitrary unequal ranks `(ra, rb)` and ANY symmetric operator `P = Pᵀ`:
`(1/2) ‖Uaᵀ Ub‖_F² ≤ ‖(I - P) Ua‖_F² + ‖P Ub‖_F²`. -/
theorem multidim_orthogonal_superposition_frob_floor {n ra rb : Type*}
    [Fintype n] [Fintype ra] [Fintype rb] [DecidableEq n] [DecidableEq ra] [DecidableEq rb]
    (Ua : Matrix n ra ℝ) (Ub : Matrix n rb ℝ) (P : Matrix n n ℝ)
    (hUa : Uaᵀ * Ua = 1) (hUb : Ubᵀ * Ub = 1) (hPsym : P.IsSymm) :
    (1 / 2 : ℝ) * ∑ i : ra, ∑ j : rb, ((Uaᵀ * Ub) i j) ^ 2 ≤
      (∑ k : n, ∑ i : ra, ((((1 : Matrix n n ℝ) - P) * Ua) k i) ^ 2) +
      (∑ k : n, ∑ j : rb, ((P * Ub) k j) ^ 2) := by
  have hsplit : Uaᵀ * Ub = (((1 : Matrix n n ℝ) - P) * Ua)ᵀ * Ub + Uaᵀ * (P * Ub) := by
    rw [Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one, hPsym.eq,
      Matrix.mul_assoc, ← Matrix.mul_add, ← Matrix.add_mul, sub_add_cancel, Matrix.one_mul]
  have h2sq :
      (∑ i : ra, ∑ j : rb, ((Uaᵀ * Ub) i j) ^ 2) ≤
        2 * (∑ i : ra, ∑ j : rb, (((((1 : Matrix n n ℝ) - P) * Ua)ᵀ * Ub) i j) ^ 2) +
        2 * (∑ i : ra, ∑ j : rb, ((Uaᵀ * (P * Ub)) i j) ^ 2) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have hij : (Uaᵀ * Ub) i j =
        ((((1 : Matrix n n ℝ) - P) * Ua)ᵀ * Ub) i j + (Uaᵀ * (P * Ub)) i j := by
      rw [hsplit, Matrix.add_apply]
    rw [hij]
    nlinarith [sq_nonneg (((((1 : Matrix n n ℝ) - P) * Ua)ᵀ * Ub) i j - (Uaᵀ * (P * Ub)) i j)]
  have hterm1 :
      (∑ i : ra, ∑ j : rb, (((((1 : Matrix n n ℝ) - P) * Ua)ᵀ * Ub) i j) ^ 2) ≤
        ∑ k : n, ∑ i : ra, ((((1 : Matrix n n ℝ) - P) * Ua) k i) ^ 2 := by
    set A : Matrix n ra ℝ := ((1 : Matrix n n ℝ) - P) * Ua
    rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun k i => (A k i) ^ 2)]
    refine Finset.sum_le_sum fun i _ => ?_
    set vi : n → ℝ := fun k => A k i
    have hlhs :
        (∑ j : rb, ((Aᵀ * Ub) i j) ^ 2) = (Ubᵀ.mulVec vi) ⬝ᵥ (Ubᵀ.mulVec vi) := by
      simp only [dotProduct, Matrix.mulVec, Matrix.mul_apply, Matrix.transpose_apply, vi, sq]
      refine Finset.sum_congr rfl fun j _ => ?_
      have heq : (∑ k : n, A k i * Ub k j) = ∑ k : n, Ub k j * A k i :=
        Finset.sum_congr rfl fun k _ => mul_comm _ _
      rw [heq]
    have hrhs : (∑ k : n, (A k i) ^ 2) = vi ⬝ᵥ vi := by
      simp only [dotProduct, vi, sq]
    rw [hlhs, hrhs]
    exact orthonormal_frame_proj_le Ub hUb vi
  have hterm2 :
      (∑ i : ra, ∑ j : rb, ((Uaᵀ * (P * Ub)) i j) ^ 2) ≤
        ∑ k : n, ∑ j : rb, ((P * Ub) k j) ^ 2 := by
    rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
      (f := fun i j => ((Uaᵀ * (P * Ub)) i j) ^ 2)]
    rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
      (f := fun k j => ((P * Ub) k j) ^ 2)]
    refine Finset.sum_le_sum fun j _ => ?_
    set wj : n → ℝ := fun k => (P * Ub) k j
    have hlhs :
        (∑ i : ra, ((Uaᵀ * (P * Ub)) i j) ^ 2) = (Uaᵀ.mulVec wj) ⬝ᵥ (Uaᵀ.mulVec wj) := by
      simp only [dotProduct, Matrix.mulVec, Matrix.mul_apply, Matrix.transpose_apply, wj, sq]
    have hrhs : (∑ k : n, ((P * Ub) k j) ^ 2) = wj ⬝ᵥ wj := by
      simp only [dotProduct, wj, sq]
    rw [hlhs, hrhs]
    exact orthonormal_frame_proj_le Ua hUa wj
  linarith

end MultiDimOrthogonalSuperpositionFloor

/-!
## 8. Quantum-Channel (Kraus) Adjoint Duality & L-Hop Trace Contraction
-/

section KrausQuantumChannelDuality

/-- Schrödinger (pushforward) completely positive Kraus channel `Φ_M†(Sig) = ∑ k, M_k Sig M_kᵀ`. -/
def krausPushforward {ι m n : Type*} [Fintype ι] [Fintype n]
    (M : ι → Matrix m n ℝ) (Sig : Matrix n n ℝ) : Matrix m m ℝ :=
  ∑ k : ι, M k * Sig * (M k)ᵀ

/-- **Exact 1-Hop Schrödinger–Heisenberg Hilbert–Schmidt Duality:**
`tr(Sig * Φ_M(E)) = tr(Φ_M†(Sig) * E)`. -/
theorem kraus_hilbert_schmidt_duality {ι m n : Type*}
    [Fintype ι] [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : ι → Matrix m n ℝ) (Sig : Matrix n n ℝ) (E : Matrix m m ℝ) :
    (Sig * krausPullback M E).trace = (krausPushforward M Sig * E).trace := by
  unfold krausPullback krausPushforward
  rw [Matrix.mul_sum, Matrix.sum_mul, Matrix.trace_sum, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  calc
    (Sig * ((M k)ᵀ * E * M k)).trace = ((Sig * (M k)ᵀ) * (E * M k)).trace := by
      simp only [Matrix.mul_assoc]
    _ = ((E * M k) * (Sig * (M k)ᵀ)).trace := Matrix.trace_mul_comm _ _
    _ = (E * (M k * Sig * (M k)ᵀ)).trace := by simp only [Matrix.mul_assoc]
    _ = (M k * Sig * (M k)ᵀ * E).trace := Matrix.trace_mul_comm _ _

/-- `L`-hop backward Heisenberg Kraus pullback chain. -/
def krausPullbackChain {ι n : Type*} [Fintype ι] [Fintype n] :
    List (ι → Matrix n n ℝ) → Matrix n n ℝ → Matrix n n ℝ
  | [], E => E
  | M :: rest, E => krausPullback M (krausPullbackChain rest E)

/-- `L`-hop forward Schrödinger Kraus pushforward chain. -/
def krausPushforwardChain {ι n : Type*} [Fintype ι] [Fintype n] :
    List (ι → Matrix n n ℝ) → Matrix n n ℝ → Matrix n n ℝ
  | [], Sig => Sig
  | M :: rest, Sig => krausPushforwardChain rest (krausPushforward M Sig)

/-- **Exact `L`-Hop Iterated Schrödinger–Heisenberg Duality:**
`tr(Sig * Φ^[L](E)) = tr((Φ†)^[L](Sig) * E)`. -/
theorem kraus_lhop_duality {ι n : Type*} [Fintype ι] [Fintype n] [DecidableEq n] :
    ∀ (Ms : List (ι → Matrix n n ℝ)) (Sig E : Matrix n n ℝ),
      (Sig * krausPullbackChain Ms E).trace = (krausPushforwardChain Ms Sig * E).trace
  | [], _, _ => rfl
  | M :: rest, Sig, E => by
    simp only [krausPullbackChain, krausPushforwardChain]
    rw [kraus_hilbert_schmidt_duality M Sig (krausPullbackChain rest E)]
    exact kraus_lhop_duality rest (krausPushforward M Sig) E

/-- **Exact CPTP Trace Preservation:** whenever the Heisenberg pullback is unital
(`∑ k, M_kᵀ M_k = 1`), the Schrödinger pushforward preserves trace identically:
`tr(Φ_M†(Sig)) = tr(Sig)`. -/
theorem kraus_cptp_trace_preserving {ι m n : Type*}
    [Fintype ι] [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
    (M : ι → Matrix m n ℝ) (Sig : Matrix n n ℝ)
    (hunital : ∑ k : ι, (M k)ᵀ * M k = 1) :
    (krausPushforward M Sig).trace = Sig.trace := by
  have h1 := kraus_hilbert_schmidt_duality M Sig (1 : Matrix m m ℝ)
  rw [Matrix.mul_one] at h1
  rw [← h1]
  have hpb : krausPullback M (1 : Matrix m m ℝ) = 1 := by
    unfold krausPullback
    simp only [Matrix.mul_one]
    exact hunital
  rw [hpb, Matrix.mul_one]

/-- **Sub-Unital Kraus Trace Contraction:** whenever `∑ k, M_kᵀ M_k ⪯ c I`, for every PSD
covariance `Sig = X * Xᵀ`, `tr(Φ_M†(X Xᵀ)) ≤ c * tr(X Xᵀ)`. -/
theorem kraus_subunital_trace_contraction {ι m n r : Type*}
    [Fintype ι] [Fintype m] [Fintype n] [Fintype r] [DecidableEq m] [DecidableEq n]
    (M : ι → Matrix m n ℝ) (X : Matrix n r ℝ) (c : ℝ)
    (hsub : ∀ v : n → ℝ, v ⬝ᵥ (∑ k : ι, (M k)ᵀ * M k).mulVec v ≤ c * (v ⬝ᵥ v)) :
    (krausPushforward M (X * Xᵀ)).trace ≤ c * (X * Xᵀ).trace := by
  have h1 := kraus_hilbert_schmidt_duality M (X * Xᵀ) (1 : Matrix m m ℝ)
  rw [Matrix.mul_one] at h1
  rw [← h1]
  set G : Matrix n n ℝ := ∑ k : ι, (M k)ᵀ * M k
  have hpb : krausPullback M (1 : Matrix m m ℝ) = G := by
    unfold krausPullback
    simp only [Matrix.mul_one]
    rfl
  rw [hpb]
  have htr_G : (X * Xᵀ * G).trace = ∑ j : r, (fun i => X i j) ⬝ᵥ G.mulVec (fun i => X i j) := by
    have hcyc : (X * Xᵀ * G).trace = (Xᵀ * G * X).trace := by
      calc
        (X * Xᵀ * G).trace = (X * (Xᵀ * G)).trace := by simp only [Matrix.mul_assoc]
        _ = ((Xᵀ * G) * X).trace := Matrix.trace_mul_comm _ _
    rw [hcyc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  have htr_I : (X * Xᵀ).trace = ∑ j : r, (fun i => X i j) ⬝ᵥ (fun i => X i j) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, dotProduct]
    rw [Finset.sum_comm]
  rw [htr_G, htr_I, Finset.mul_sum]
  exact Finset.sum_le_sum fun j _ => hsub (fun i => X i j)

end KrausQuantumChannelDuality

/-!
## 9. Fractional Grassmann (Dinkelbach) Contraction & Superlinear Convergence
-/

section DinkelbachQuadraticConvergence

/-- **Exact 1-Step Dinkelbach Gap Contraction:** if `P_next` achieves at least as large a
value of `tr(Q (A - ρ_t M))` as `P_star`, then
`ρ_star - ρ_next ≤ (ρ_star - ρ_t) * (1 - tr(P_star M) / tr(P_next M))`. -/
theorem dinkelbach_gap_contraction {n : Type*} [Fintype n] [DecidableEq n]
    (A M P_star P_next : Matrix n n ℝ) (ρ_t : ℝ)
    (hPsM : 0 < (P_star * M).trace) (hPnM : 0 < (P_next * M).trace)
    (hmax : (P_star * (A - ρ_t • M)).trace ≤ (P_next * (A - ρ_t • M)).trace) :
    let ρ_star := (P_star * A).trace / (P_star * M).trace
    let ρ_next := (P_next * A).trace / (P_next * M).trace
    ρ_star - ρ_next ≤ (ρ_star - ρ_t) * (1 - (P_star * M).trace / (P_next * M).trace) := by
  intro ρ_star ρ_next
  rw [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul,
    Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul] at hmax
  have hPsA : (P_star * A).trace = ρ_star * (P_star * M).trace := by
    dsimp [ρ_star]; field_simp [ne_of_gt hPsM]
  have hPnA : (P_next * A).trace = ρ_next * (P_next * M).trace := by
    dsimp [ρ_next]; field_simp [ne_of_gt hPnM]
  rw [hPsA, hPnA] at hmax
  have hstep : (ρ_star - ρ_next) * (P_next * M).trace ≤
      (ρ_star - ρ_t) * ((P_next * M).trace - (P_star * M).trace) := by
    linarith
  have hdiv : ρ_star - ρ_next ≤
      ((ρ_star - ρ_t) * ((P_next * M).trace - (P_star * M).trace)) / (P_next * M).trace :=
    (le_div_iff₀ hPnM).mpr hstep
  have hrhs :
      ((ρ_star - ρ_t) * ((P_next * M).trace - (P_star * M).trace)) / (P_next * M).trace =
      (ρ_star - ρ_t) * (1 - (P_star * M).trace / (P_next * M).trace) := by
    have hne : (P_next * M).trace ≠ 0 := ne_of_gt hPnM
    field_simp [hne]
  linarith

/-- **Superlinear / Quadratic Difference Form of Dinkelbach Contraction:**
`ρ_star - ρ_next ≤ ((ρ_star - ρ_t) / tr(P_next M)) * tr((P_next - P_star) M)`. -/
theorem dinkelbach_superlinear_diff_bound {n : Type*} [Fintype n] [DecidableEq n]
    (A M P_star P_next : Matrix n n ℝ) (ρ_t : ℝ)
    (hPsM : 0 < (P_star * M).trace) (hPnM : 0 < (P_next * M).trace)
    (hmax : (P_star * (A - ρ_t • M)).trace ≤ (P_next * (A - ρ_t • M)).trace) :
    let ρ_star := (P_star * A).trace / (P_star * M).trace
    let ρ_next := (P_next * A).trace / (P_next * M).trace
    ρ_star - ρ_next ≤ ((ρ_star - ρ_t) / (P_next * M).trace) * ((P_next - P_star) * M).trace := by
  intro ρ_star ρ_next
  have hgc := dinkelbach_gap_contraction A M P_star P_next ρ_t hPsM hPnM hmax
  dsimp only at hgc
  have heq :
      (ρ_star - ρ_t) * (1 - (P_star * M).trace / (P_next * M).trace) =
      ((ρ_star - ρ_t) / (P_next * M).trace) * ((P_next - P_star) * M).trace := by
    rw [Matrix.sub_mul, Matrix.trace_sub]
    have hne : (P_next * M).trace ≠ 0 := ne_of_gt hPnM
    field_simp [hne]
  linarith

end DinkelbachQuadraticConvergence

/-!
## 10. Spectral-Gap Grassmann Distance & Cross-Layer Dinkelbach Transport
-/

section SpectralGapGrassmannTransport

/-- **Exact Rank-`k` Spectral-Gap Grassmann Distance Inequality:**
for `H = diag(lam)` with top-`k` set `I` (`∀ i ∈ I, lam_in ≤ lam i`; `∀ j ∉ I, lam j ≤ lam_out`)
and ANY symmetric idempotent rank-`k` projector `Q`,
`((lam_in - lam_out) / 2) * ‖P_I - Q‖_F² ≤ tr((P_I - Q) * diag(lam))`. -/
theorem spectral_gap_grassmann_distance_bound {n : Type*} [Fintype n] [DecidableEq n]
    (lam : n → ℝ) (I : Finset n) (lam_in lam_out : ℝ) (Q : Matrix n n ℝ)
    (hin : ∀ i ∈ I, lam_in ≤ lam i) (hout : ∀ j ∈ Iᶜ, lam j ≤ lam_out)
    (hQsym : Q.IsSymm) (hQidem : Q * Q = Q) (hQtr : Q.trace = (I.card : ℝ)) :
    let P_I : Matrix n n ℝ := Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0)
    ((lam_in - lam_out) / 2) * (∑ i : n, ∑ j : n, ((P_I - Q) i j) ^ 2) ≤
      ((P_I - Q) * Matrix.diagonal lam).trace := by
  intro P_I
  have hP_sym : P_I.IsSymm := by
    change (Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0))ᵀ =
      Matrix.diagonal (fun i => if i ∈ I then (1 : ℝ) else 0)
    rw [Matrix.diagonal_transpose]
  have hP_idem : P_I * P_I = P_I := by
    dsimp only [P_I]
    rw [Matrix.diagonal_mul_diagonal]
    congr 1; ext i; split_ifs <;> ring
  have hP_tr : P_I.trace = (I.card : ℝ) := by
    simp [P_I, Matrix.trace_diagonal]
  have hfrob := rank_k_projector_frobSq Q P_I (I.card : ℝ) hQsym hQidem hQtr hP_sym hP_idem hP_tr
  rw [hfrob]
  have hPIQ_tr : (P_I * Q).trace = ∑ i ∈ I, Q i i := by
    simp only [P_I, Matrix.trace, Matrix.diag, Matrix.diagonal_mul]
    rw [← Finset.sum_add_sum_compl I]
    have h1 : (∑ i ∈ I, (if i ∈ I then (1 : ℝ) else 0) * Q i i) = ∑ i ∈ I, Q i i :=
      Finset.sum_congr rfl fun i hi => by simp [hi]
    have h2 : (∑ i ∈ Iᶜ, (if i ∈ I then (1 : ℝ) else 0) * Q i i) = 0 :=
      Finset.sum_eq_zero fun i hi => by simp [Finset.mem_compl.mp hi]
    rw [h1, h2, add_zero]
  have hgap_in : (I.card : ℝ) - (P_I * Q).trace = ∑ i ∈ I, (1 - Q i i) := by
    rw [hPIQ_tr, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one]
  have hgap_out : (I.card : ℝ) - (P_I * Q).trace = ∑ j ∈ Iᶜ, Q j j := by
    rw [hPIQ_tr, ← hQtr]
    simp only [Matrix.trace, Matrix.diag]
    rw [← Finset.sum_add_sum_compl I]
    ring
  have hobj : ((P_I - Q) * Matrix.diagonal lam).trace =
      (∑ i ∈ I, (1 - Q i i) * lam i) - (∑ j ∈ Iᶜ, Q j j * lam j) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_diagonal, Matrix.sub_apply, P_I,
      Matrix.diagonal_apply_eq]
    rw [← Finset.sum_add_sum_compl I]
    have h1 : (∑ i ∈ I, ((if i ∈ I then (1 : ℝ) else 0) - Q i i) * lam i) =
        ∑ i ∈ I, (1 - Q i i) * lam i :=
      Finset.sum_congr rfl fun i hi => by simp [hi]
    have h2 : (∑ j ∈ Iᶜ, ((if j ∈ I then (1 : ℝ) else 0) - Q j j) * lam j) =
        -(∑ j ∈ Iᶜ, Q j j * lam j) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j hj => by simp [Finset.mem_compl.mp hj]
    rw [h1, h2, sub_eq_add_neg]
  have hlb_in : lam_in * (∑ i ∈ I, (1 - Q i i)) ≤ ∑ i ∈ I, (1 - Q i i) * lam i := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have h1m : 0 ≤ 1 - Q i i := sub_nonneg.mpr (projector_diag_bounds Q hQsym hQidem i).2
    have := mul_le_mul_of_nonneg_left (hin i hi) h1m
    linarith
  have hub_out : (∑ j ∈ Iᶜ, Q j j * lam j) ≤ lam_out * (∑ j ∈ Iᶜ, Q j j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j hj => ?_
    have hq0 : 0 ≤ Q j j := (projector_diag_bounds Q hQsym hQidem j).1
    have := mul_le_mul_of_nonneg_left (hout j hj) hq0
    linarith
  rw [hobj]
  have hstep : (lam_in - lam_out) * ((I.card : ℝ) - (P_I * Q).trace) ≤
      (∑ i ∈ I, (1 - Q i i) * lam i) - (∑ j ∈ Iᶜ, Q j j * lam j) := by
    calc
      (lam_in - lam_out) * ((I.card : ℝ) - (P_I * Q).trace)
        = lam_in * ((I.card : ℝ) - (P_I * Q).trace) - lam_out * ((I.card : ℝ) - (P_I * Q).trace) :=
          sub_mul _ _ _
      _ = lam_in * (∑ i ∈ I, (1 - Q i i)) - lam_out * (∑ j ∈ Iᶜ, Q j j) := by
          congr 1
          · rw [hgap_in]
          · rw [hgap_out]
      _ ≤ (∑ i ∈ I, (1 - Q i i) * lam i) - (∑ j ∈ Iᶜ, Q j j * lam j) := by linarith
  linarith

/-- **Cross-Layer Trace-Ratio Perturbation Lipschitz Bound:**
`|tr(Q A₂)/tr(Q M₂) - tr(Q A₁)/tr(Q M₁)| ≤ (δ_A + |tr(Q A₁)/tr(Q M₁)| * δ_M) / m_min`. -/
theorem dinkelbach_trace_ratio_perturbation_bound {n : Type*} [Fintype n] [DecidableEq n]
    (A₁ M₁ A₂ M₂ Q : Matrix n n ℝ) (δ_A δ_M m_min : ℝ)
    (hm : 0 < m_min) (hM1 : m_min ≤ (Q * M₁).trace) (hM2 : m_min ≤ (Q * M₂).trace)
    (hA : |(Q * (A₂ - A₁)).trace| ≤ δ_A) (hM : |(Q * (M₂ - M₁)).trace| ≤ δ_M) :
    |(Q * A₂).trace / (Q * M₂).trace - (Q * A₁).trace / (Q * M₁).trace| ≤
      (δ_A + |(Q * A₁).trace / (Q * M₁).trace| * δ_M) / m_min := by
  set a₁ := (Q * A₁).trace
  set m₁ := (Q * M₁).trace
  set a₂ := (Q * A₂).trace
  set m₂ := (Q * M₂).trace
  have hm1_pos : 0 < m₁ := lt_of_lt_of_le hm hM1
  have hm2_pos : 0 < m₂ := lt_of_lt_of_le hm hM2
  have hda : |a₂ - a₁| ≤ δ_A := by
    have heq : (Q * (A₂ - A₁)).trace = a₂ - a₁ := by
      rw [Matrix.mul_sub, Matrix.trace_sub]
    rwa [heq] at hA
  have hdm : |m₂ - m₁| ≤ δ_M := by
    have heq : (Q * (M₂ - M₁)).trace = m₂ - m₁ := by
      rw [Matrix.mul_sub, Matrix.trace_sub]
    rwa [heq] at hM
  have hdiff : a₂ / m₂ - a₁ / m₁ = ((a₂ - a₁) - (a₁ / m₁) * (m₂ - m₁)) / m₂ := by
    have h1 : m₁ ≠ 0 := ne_of_gt hm1_pos
    have h2 : m₂ ≠ 0 := ne_of_gt hm2_pos
    field_simp [h1, h2]
    ring
  rw [hdiff, abs_div, abs_of_pos hm2_pos]
  have hnum : |(a₂ - a₁) - (a₁ / m₁) * (m₂ - m₁)| ≤ δ_A + |a₁ / m₁| * δ_M := by
    calc
      |(a₂ - a₁) - (a₁ / m₁) * (m₂ - m₁)|
        ≤ |a₂ - a₁| + |(a₁ / m₁) * (m₂ - m₁)| := abs_sub _ _
      _ = |a₂ - a₁| + |a₁ / m₁| * |m₂ - m₁| := by rw [abs_mul]
      _ ≤ δ_A + |a₁ / m₁| * δ_M :=
        add_le_add hda (mul_le_mul_of_nonneg_left hdm (abs_nonneg _))
  have hnum_nn : 0 ≤ δ_A + |a₁ / m₁| * δ_M :=
    le_trans (abs_nonneg _) hnum
  calc
    |(a₂ - a₁) - (a₁ / m₁) * (m₂ - m₁)| / m₂
      ≤ (δ_A + |a₁ / m₁| * δ_M) / m₂ := div_le_div_of_nonneg_right hnum (le_of_lt hm2_pos)
    _ ≤ (δ_A + |a₁ / m₁| * δ_M) / m_min := div_le_div_of_nonneg_left hnum_nn hm hM2

end SpectralGapGrassmannTransport

/-!
## 11. Convex-Shrinkage Dinkelbach Nullspace Guard & Global Linear Contraction
-/

section ConvexShrinkageDinkelbach

/-- Dimension-free convex-shrinkage denominator metric `M_α = (1 - α) I + α M`. -/
def convexShrinkageMetric {n : Type*} [DecidableEq n]
    (α : ℝ) (M : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 - α) • (1 : Matrix n n ℝ) + α • M

/-- **Convex-Shrinkage Metric Trace Sandwich:** for `0 ≤ α`, any operator `M` satisfying
`0 ≤ vᵀ M v ≤ ‖v‖²`, and any orthogonal projector `P` (`Pᵀ = P`, `P² = P`),
`(1 - α) tr(P) ≤ tr(P M_α) ≤ tr(P)`. -/
theorem convexShrinkage_metric_sandwich {n : Type*} [Fintype n] [DecidableEq n]
    (M P : Matrix n n ℝ) (α : ℝ) (hα0 : 0 ≤ α)
    (hM0 : ∀ v : n → ℝ, 0 ≤ v ⬝ᵥ M.mulVec v)
    (hM1 : ∀ v : n → ℝ, v ⬝ᵥ M.mulVec v ≤ v ⬝ᵥ v)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (1 - α) * P.trace ≤ (P * convexShrinkageMetric α M).trace ∧
    (P * convexShrinkageMetric α M).trace ≤ P.trace := by
  have htr_col : (P * M).trace = ∑ j : n, (fun i => P i j) ⬝ᵥ M.mulVec (fun i => P i j) := by
    have hcyc : (P * M).trace = (Pᵀ * M * P).trace := by
      calc
        (P * M).trace = (P * P * M).trace := by rw [hPidem]
        _ = (P * (P * M)).trace := by simp only [Matrix.mul_assoc]
        _ = ((P * M) * P).trace := Matrix.trace_mul_comm _ _
        _ = (Pᵀ * M * P).trace := by rw [hPsym.eq]
    rw [hcyc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  have hP_col : P.trace = ∑ j : n, (fun i => P i j) ⬝ᵥ (fun i => P i j) := by
    have hcyc : P.trace = (Pᵀ * P).trace := by rw [hPsym.eq, hPidem]
    rw [hcyc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, dotProduct]
  have hPM_lo : 0 ≤ (P * M).trace := by
    rw [htr_col]
    exact Finset.sum_nonneg fun j _ => hM0 (fun i => P i j)
  have hPM_hi : (P * M).trace ≤ P.trace := by
    rw [htr_col, hP_col]
    exact Finset.sum_le_sum fun j _ => hM1 (fun i => P i j)
  have hexp : (P * convexShrinkageMetric α M).trace = (1 - α) * P.trace + α * (P * M).trace := by
    unfold convexShrinkageMetric
    rw [Matrix.mul_add, Matrix.trace_add, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul,
      Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul]
  rw [hexp]
  constructor <;> nlinarith

/-- **Exact Nullspace-Immunity Dominance Threshold:** under `0 ≤ α < 1` and `0 ≤ β`, for unit
vectors `u, v` with `uᵀ M u = 0` and `vᵀ M v = β`, the convex-shrinkage Rayleigh quotient beats
the nullspace direction `u` if and only if `vᵀ A v > (1 + (α / (1 - α)) * β) * (uᵀ A u)`. -/
theorem convexShrinkage_nullspace_dominance {n : Type*} [Fintype n] [DecidableEq n]
    (A M : Matrix n n ℝ) (u v : n → ℝ) (α β : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α < 1) (hβ : 0 ≤ β)
    (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1)
    (huM : u ⬝ᵥ M.mulVec u = 0) (hvM : v ⬝ᵥ M.mulVec v = β) :
    (u ⬝ᵥ A.mulVec u) / (u ⬝ᵥ (convexShrinkageMetric α M).mulVec u) <
      (v ⬝ᵥ A.mulVec v) / (v ⬝ᵥ (convexShrinkageMetric α M).mulVec v) ↔
    (1 + (α / (1 - α)) * β) * (u ⬝ᵥ A.mulVec u) < v ⬝ᵥ A.mulVec v := by
  have h1α : 0 < 1 - α := sub_pos.mpr hα1
  have hu_den : u ⬝ᵥ (convexShrinkageMetric α M).mulVec u = 1 - α := by
    unfold convexShrinkageMetric
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec,
      dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, hu, huM]
    ring
  have hv_den : v ⬝ᵥ (convexShrinkageMetric α M).mulVec v = (1 - α) + α * β := by
    unfold convexShrinkageMetric
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec,
      dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, hv, hvM]
    ring
  have hv_pos : 0 < (1 - α) + α * β := by nlinarith
  rw [hu_den, hv_den, div_lt_div_iff₀ h1α hv_pos]
  have hfac : 1 + (α / (1 - α)) * β = ((1 - α) + α * β) / (1 - α) := by
    have hne : 1 - α ≠ 0 := ne_of_gt h1α
    field_simp [hne]
  rw [hfac]
  constructor
  · intro h
    have hmul : (((1 - α) + α * β) / (1 - α)) * (u ⬝ᵥ A.mulVec u) * (1 - α) <
        (v ⬝ᵥ A.mulVec v) * (1 - α) := by
      have hne : 1 - α ≠ 0 := ne_of_gt h1α
      have hlhs : (((1 - α) + α * β) / (1 - α)) * (u ⬝ᵥ A.mulVec u) * (1 - α) =
          (u ⬝ᵥ A.mulVec u) * ((1 - α) + α * β) := by
        field_simp [hne]
      linarith
    exact lt_of_mul_lt_mul_right hmul (le_of_lt h1α)
  · intro h
    have hmul := mul_lt_mul_of_pos_right h h1α
    have hne : 1 - α ≠ 0 := ne_of_gt h1α
    have hlhs : (((1 - α) + α * β) / (1 - α)) * (u ⬝ᵥ A.mulVec u) * (1 - α) =
        (u ⬝ᵥ A.mulVec u) * ((1 - α) + α * β) := by
      field_simp [hne]
    linarith

/-- **Global Linear Contraction of Dinkelbach Trace-Ratio Iteration:** whenever the denominator
traces lie in `[m_min, m_max]` with `0 < m_min` and `ρ_t ≤ ρ_star`, a single Dinkelbach step
contracts the optimality gap by at least `(1 - m_min / m_max)`. -/
theorem dinkelbach_global_linear_contraction {n : Type*} [Fintype n] [DecidableEq n]
    (A M P_star P_next : Matrix n n ℝ) (ρ_t m_min m_max : ℝ)
    (hm : 0 < m_min) (hPsM : m_min ≤ (P_star * M).trace)
    (hPnPos : 0 < (P_next * M).trace) (hPnM : (P_next * M).trace ≤ m_max)
    (hopt : ρ_t ≤ (P_star * A).trace / (P_star * M).trace)
    (hmax : (P_star * (A - ρ_t • M)).trace ≤ (P_next * (A - ρ_t • M)).trace) :
    let ρ_star := (P_star * A).trace / (P_star * M).trace
    let ρ_next := (P_next * A).trace / (P_next * M).trace
    ρ_star - ρ_next ≤ (1 - m_min / m_max) * (ρ_star - ρ_t) := by
  intro ρ_star ρ_next
  have hPsPos : 0 < (P_star * M).trace := lt_of_lt_of_le hm hPsM
  have hgc := dinkelbach_gap_contraction A M P_star P_next ρ_t hPsPos hPnPos hmax
  dsimp only at hgc
  have hratio : m_min / m_max ≤ (P_star * M).trace / (P_next * M).trace := by
    calc
      m_min / m_max ≤ m_min / (P_next * M).trace :=
        div_le_div_of_nonneg_left (le_of_lt hm) hPnPos hPnM
      _ ≤ (P_star * M).trace / (P_next * M).trace :=
        div_le_div_of_nonneg_right hPsM (le_of_lt hPnPos)
  have hgap_nn : 0 ≤ ρ_star - ρ_t := sub_nonneg.mpr hopt
  have hmono : (ρ_star - ρ_t) * (1 - (P_star * M).trace / (P_next * M).trace) ≤
      (1 - m_min / m_max) * (ρ_star - ρ_t) := by
    have := mul_le_mul_of_nonneg_left (show 1 - (P_star * M).trace / (P_next * M).trace ≤
        1 - m_min / m_max by linarith) hgap_nn
    linarith
  linarith

/-- **Dimension-Free `α`-Contraction of Convex-Shrinkage Dinkelbach:** instantiating
`M_α = convexShrinkageMetric α M` on equal-rank projectors (`tr(P) = k > 0`) gives universal
linear contraction `ρ_star - ρ_next ≤ α * (ρ_star - ρ_t)` independent of ambient dimension `d`. -/
theorem dinkelbach_convexShrinkage_contraction {n : Type*} [Fintype n] [DecidableEq n]
    (A M P_star P_next : Matrix n n ℝ) (ρ_t α k : ℝ)
    (hk : 0 < k) (hα0 : 0 ≤ α) (hα1 : α < 1)
    (hM0 : ∀ v : n → ℝ, 0 ≤ v ⬝ᵥ M.mulVec v)
    (hM1 : ∀ v : n → ℝ, v ⬝ᵥ M.mulVec v ≤ v ⬝ᵥ v)
    (hPs_sym : P_star.IsSymm) (hPs_idem : P_star * P_star = P_star) (hPs_tr : P_star.trace = k)
    (hPn_sym : P_next.IsSymm) (hPn_idem : P_next * P_next = P_next) (hPn_tr : P_next.trace = k)
    (hopt : ρ_t ≤ (P_star * A).trace / (P_star * convexShrinkageMetric α M).trace)
    (hmax : (P_star * (A - ρ_t • convexShrinkageMetric α M)).trace ≤
      (P_next * (A - ρ_t • convexShrinkageMetric α M)).trace) :
    let Mα := convexShrinkageMetric α M
    let ρ_star := (P_star * A).trace / (P_star * Mα).trace
    let ρ_next := (P_next * A).trace / (P_next * Mα).trace
    ρ_star - ρ_next ≤ α * (ρ_star - ρ_t) := by
  intro Mα ρ_star ρ_next
  have h1α : 0 < 1 - α := sub_pos.mpr hα1
  have hm_pos : 0 < (1 - α) * k := mul_pos h1α hk
  have hPs_sw := convexShrinkage_metric_sandwich M P_star α hα0 hM0 hM1 hPs_sym hPs_idem
  have hPn_sw := convexShrinkage_metric_sandwich M P_next α hα0 hM0 hM1 hPn_sym hPn_idem
  rw [hPs_tr] at hPs_sw
  rw [hPn_tr] at hPn_sw
  have hPnPos : 0 < (P_next * Mα).trace := lt_of_lt_of_le hm_pos hPn_sw.1
  have hlin := dinkelbach_global_linear_contraction A Mα P_star P_next ρ_t ((1 - α) * k) k
    hm_pos hPs_sw.1 hPnPos hPn_sw.2 hopt hmax
  dsimp only at hlin
  have hrate : 1 - ((1 - α) * k) / k = α := by
    have hkne : k ≠ 0 := ne_of_gt hk
    field_simp [hkne]
    ring
  rw [hrate] at hlin
  exact hlin

end ConvexShrinkageDinkelbach

/-!
## 12. Sylvester Positive-Inertia Cap for Empirical Grassmann Gradients
-/

section SylvesterPositiveInertiaCap

/-- **Exact Polarization Decomposition of Empirical Grassmann Gradients:**
`∑ i, w_i symmOuterGrad u_i v_i = ∑ i, p_i p_iᵀ - ∑ i, q_i q_iᵀ` where
`p_i = (√w_i / 2)(u_i + v_i)` and `q_i = (√w_i / 2)(u_i - v_i)`. -/
theorem symmOuterGrad_polarization_decomp {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i : ι, w i • symmOuterGrad (u i) (v i)) =
      (∑ i : ι, Matrix.vecMulVec
        (fun k => (Real.sqrt (w i) / 2) * (u i k + v i k))
        (fun k => (Real.sqrt (w i) / 2) * (u i k + v i k))) -
      (∑ i : ι, Matrix.vecMulVec
        (fun k => (Real.sqrt (w i) / 2) * (u i k - v i k))
        (fun k => (Real.sqrt (w i) / 2) * (u i k - v i k))) := by
  ext a b
  simp only [Matrix.sub_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
    symmOuterGrad, Matrix.of_apply, Matrix.vecMulVec_apply]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsq : Real.sqrt (w i) * Real.sqrt (w i) = w i := Real.mul_self_sqrt (hw i)
  calc
    w i * (1 / 2 * (u i a * v i b + v i a * u i b))
      = (Real.sqrt (w i) * Real.sqrt (w i)) * (1 / 2 * (u i a * v i b + v i a * u i b)) := by
          rw [hsq]
    _ = (Real.sqrt (w i) / 2 * (u i a + v i a)) * (Real.sqrt (w i) / 2 * (u i b + v i b)) -
        (Real.sqrt (w i) / 2 * (u i a - v i a)) * (Real.sqrt (w i) / 2 * (u i b - v i b)) := by
          ring

/-- **Nullspace Non-Positivity on `ker(P_+)`:** for any vector `x` orthogonal to every positive
polarization factor `p_i = (√w_i / 2)(u_i + v_i)`, the empirical Grassmann gradient satisfies
`xᵀ S_N x = -∑ i (q_i · x)² ≤ 0`. -/
theorem symmOuterGrad_ker_nonpos {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (x : n → ℝ)
    (hker : ∀ i : ι, (fun k => (Real.sqrt (w i) / 2) * (u i k + v i k)) ⬝ᵥ x = 0) :
    x ⬝ᵥ (∑ i : ι, w i • symmOuterGrad (u i) (v i)).mulVec x =
      -(∑ i : ι, ((fun k => (Real.sqrt (w i) / 2) * (u i k - v i k)) ⬝ᵥ x) ^ 2) ∧
    x ⬝ᵥ (∑ i : ι, w i • symmOuterGrad (u i) (v i)).mulVec x ≤ 0 := by
  have hquad_rank1 : ∀ (a : n → ℝ), x ⬝ᵥ (Matrix.vecMulVec a a).mulVec x = (a ⬝ᵥ x) ^ 2 := by
    intro a
    simp only [dotProduct, Matrix.mulVec, Matrix.vecMulVec_apply, sq]
    have hmul : (∑ j : n, x j * ∑ k : n, a j * a k * x k) =
        (∑ j : n, a j * x j) * (∑ k : n, a k * x k) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => by ring
    exact hmul
  have hdecomp := symmOuterGrad_polarization_decomp u v w hw
  have hsum_mv : ∀ (f : ι → Matrix n n ℝ),
      x ⬝ᵥ (∑ i : ι, f i).mulVec x = ∑ i : ι, x ⬝ᵥ (f i).mulVec x := by
    intro f
    classical
    have hgen : ∀ (s : Finset ι),
        x ⬝ᵥ (∑ i ∈ s, f i).mulVec x = ∑ i ∈ s, x ⬝ᵥ (f i).mulVec x := by
      intro s
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha, Matrix.add_mulVec, dotProduct_add, ih]
    exact hgen Finset.univ
  have heq : x ⬝ᵥ (∑ i : ι, w i • symmOuterGrad (u i) (v i)).mulVec x =
      -(∑ i : ι, ((fun k => (Real.sqrt (w i) / 2) * (u i k - v i k)) ⬝ᵥ x) ^ 2) := by
    rw [hdecomp, Matrix.sub_mulVec, dotProduct_sub, hsum_mv, hsum_mv]
    have hp0 : (∑ i : ι, x ⬝ᵥ (Matrix.vecMulVec
        (fun k => (Real.sqrt (w i) / 2) * (u i k + v i k))
        (fun k => (Real.sqrt (w i) / 2) * (u i k + v i k))).mulVec x) = 0 := by
      refine Finset.sum_eq_zero fun i _ => ?_
      rw [hquad_rank1, hker i, zero_pow (by norm_num)]
    have hqeq : (∑ i : ι, x ⬝ᵥ (Matrix.vecMulVec
        (fun k => (Real.sqrt (w i) / 2) * (u i k - v i k))
        (fun k => (Real.sqrt (w i) / 2) * (u i k - v i k))).mulVec x) =
        ∑ i : ι, ((fun k => (Real.sqrt (w i) / 2) * (u i k - v i k)) ⬝ᵥ x) ^ 2 :=
      Finset.sum_congr rfl fun i _ => hquad_rank1 _
    rw [hp0, hqeq, zero_sub]
  refine ⟨heq, ?_⟩
  rw [heq]
  exact neg_nonpos.mpr (Finset.sum_nonneg fun i _ => sq_nonneg _)

/-- **Sylvester Positive-Inertia Dimension Cap:** any linear subspace `V ⊆ ℝⁿ` on which an
`N`-sample nonnegatively weighted empirical Grassmann gradient `S_N` is strictly positive
definite has dimension `finrank ℝ V ≤ N` (`Fintype.card ι`), proving formally why `N < k`
forces at least `k - N` non-positive eigenvalues inside any top-`k` Grassmann eigenspace. -/
theorem symmOuterGrad_positive_subspace_dim_le {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i)
    (V : Submodule ℝ (n → ℝ))
    (hpos : ∀ x ∈ V, x ≠ 0 → 0 < x ⬝ᵥ (∑ i : ι, w i • symmOuterGrad (u i) (v i)).mulVec x) :
    Module.finrank ℝ V ≤ Fintype.card ι := by
  let p : ι → n → ℝ := fun i k => (Real.sqrt (w i) / 2) * (u i k + v i k)
  let L : V →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => p i ⬝ᵥ x.1
      map_add' := fun x y => by ext i; exact dotProduct_add (p i) x.1 y.1
      map_smul' := fun c x => by ext i; exact dotProduct_smul c (p i) x.1 }
  have hinj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    have hker : ∀ i : ι, p i ⬝ᵥ x.1 = 0 := fun i => congr_fun hx i
    have hle : x.1 ⬝ᵥ (∑ i : ι, w i • symmOuterGrad (u i) (v i)).mulVec x.1 ≤ 0 :=
      (symmOuterGrad_ker_nonpos u v w hw x.1 hker).2
    by_contra hxne
    have hx1ne : x.1 ≠ 0 := fun h => hxne (Subtype.ext h)
    have hlt := hpos x.1 x.2 hx1ne
    linarith
  have hdim := LinearMap.finrank_le_finrank_of_injective hinj
  simpa [Module.finrank_fintype_fun_eq_card] using hdim

end SylvesterPositiveInertiaCap

/-!
## 13. Excess-Rank Nuisance Leakage Lower Bound
-/

section ExcessRankNuisanceLeakage

/-- **Excess-Rank Nuisance Leakage Floor:** for orthogonal projectors `P_star, P_ex` with
`P_star * P_ex = 0`, clean signal isolation `P_star * Sig = 0`, and nuisance floor
`∀ x ∈ ker(P_star), σ² ‖x‖² ≤ xᵀ Sig x`, augmenting `P_star` with `P_ex` incurs exact
leakage `tr((P_star + P_ex) Sig) = tr(P_ex Sig) ≥ σ² * tr(P_ex)`. -/
theorem excessRank_nuisance_leakage_lower_bound {n : Type*} [Fintype n] [DecidableEq n]
    (Sig P_star P_ex : Matrix n n ℝ) (σ : ℝ)
    (hPex_sym : P_ex.IsSymm) (hPex_idem : P_ex * P_ex = P_ex)
    (hdisj : P_star * P_ex = 0) (hnull : P_star * Sig = 0)
    (hfloor : ∀ x : n → ℝ, P_star.mulVec x = 0 → σ ^ 2 * (x ⬝ᵥ x) ≤ x ⬝ᵥ Sig.mulVec x) :
    ((P_star + P_ex) * Sig).trace = (P_ex * Sig).trace ∧
    σ ^ 2 * P_ex.trace ≤ ((P_star + P_ex) * Sig).trace := by
  have heq : ((P_star + P_ex) * Sig).trace = (P_ex * Sig).trace := by
    rw [Matrix.add_mul, hnull, zero_add]
  refine ⟨heq, ?_⟩
  rw [heq]
  have htr_col : (P_ex * Sig).trace =
      ∑ j : n, (fun i => P_ex i j) ⬝ᵥ Sig.mulVec (fun i => P_ex i j) := by
    have hcyc : (P_ex * Sig).trace = (P_exᵀ * Sig * P_ex).trace := by
      calc
        (P_ex * Sig).trace = (P_ex * P_ex * Sig).trace := by rw [hPex_idem]
        _ = (P_ex * (P_ex * Sig)).trace := by simp only [Matrix.mul_assoc]
        _ = ((P_ex * Sig) * P_ex).trace := Matrix.trace_mul_comm _ _
        _ = (P_exᵀ * Sig * P_ex).trace := by rw [hPex_sym.eq]
    rw [hcyc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.mulVec, dotProduct]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  have hP_col : P_ex.trace = ∑ j : n, (fun i => P_ex i j) ⬝ᵥ (fun i => P_ex i j) := by
    have hcyc : P_ex.trace = (P_exᵀ * P_ex).trace := by rw [hPex_sym.eq, hPex_idem]
    rw [hcyc]
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, dotProduct]
  rw [htr_col, hP_col, Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  have hcol_ker : P_star.mulVec (fun i => P_ex i j) = 0 := by
    ext r
    have hentry := congr_fun (congr_fun hdisj r) j
    simpa [Matrix.mulVec, dotProduct, Matrix.mul_apply] using hentry
  exact hfloor (fun i => P_ex i j) hcol_ker

end ExcessRankNuisanceLeakage

/-!
## 14. Spectral-Norm Trust-Region Gap for Level-Shifted SCF
-/

section SpectralNormTrustRegionGap

/-- **Exact Block-Diagonal Spectral Gap for Level-Shifted SCF:** if `|xᵀ S x| ≤ s ‖x‖²` for
all `x`, then for every unit `u ∈ im(P)` (`P u = u`) and unit `v ∈ ker(P)` (`P v = 0`),
`uᵀ (μ P + S) u - vᵀ (μ P + S) v ≥ μ - 2 s`. Under Weyl perturbation this yields the perturbed
Davis–Kahan denominator `μ - 3 ‖S‖₂`, certifying spectral-norm calibration `μ₀ = O(‖S‖₂)`
over Frobenius-bloated `O(√r_eff ‖S‖₂)`. -/
theorem levelShift_spectral_gap_lower_bound {n : Type*} [Fintype n] [DecidableEq n]
    (S P : Matrix n n ℝ) (u v : n → ℝ) (μ s : ℝ)
    (hPu : P.mulVec u = u) (hPv : P.mulVec v = 0)
    (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1)
    (hS : ∀ x : n → ℝ, |x ⬝ᵥ S.mulVec x| ≤ s * (x ⬝ᵥ x)) :
    μ - 2 * s ≤ u ⬝ᵥ (μ • P + S).mulVec u - v ⬝ᵥ (μ • P + S).mulVec v := by
  have hu_exp : u ⬝ᵥ (μ • P + S).mulVec u = μ + u ⬝ᵥ S.mulVec u := by
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, hPu, dotProduct_add, dotProduct_smul,
      smul_eq_mul, hu, mul_one]
  have hv_exp : v ⬝ᵥ (μ • P + S).mulVec v = v ⬝ᵥ S.mulVec v := by
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, hPv, smul_zero, zero_add]
  have huS : -s ≤ u ⬝ᵥ S.mulVec u := by
    have h := hS u
    rw [hu, mul_one] at h
    exact (abs_le.mp h).1
  have hvS : v ⬝ᵥ S.mulVec v ≤ s := by
    have h := hS v
    rw [hv, mul_one] at h
    exact (abs_le.mp h).2
  rw [hu_exp, hv_exp]
  linarith

end SpectralNormTrustRegionGap

end AtlasWhitebox.Crystallization.MibTrack2Laws
