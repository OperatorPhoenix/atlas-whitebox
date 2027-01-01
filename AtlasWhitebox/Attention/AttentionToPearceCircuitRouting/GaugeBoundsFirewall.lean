import AtlasWhitebox.Attention.AttentionToPearceCircuitRouting.CrossTokenExpansion

namespace AtlasWhitebox.Attention.AttentionToPearceCircuitRouting

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-! ## 2. Exact `GL(d_v)` & SwiGLU Gauge Invariance, Spectral/Frobenius Bounds & Head-Routing Firewall -/

section GaugeBoundsFirewall

variable {N d dv : Type*} [Fintype N] [Fintype d] [Fintype dv]

omit [Fintype d] in
/-- Exact `GL(d_v)` gauge invariance of column-convention factored `W_OV = W_O * W_V`:
`(W_O * Ginv) * (G * W_V) = W_O * W_V` whenever `Ginv * G = 1`. -/
theorem factoredOV_gl_gauge_invariant [DecidableEq dv]
    (W_O : Matrix d dv ℝ) (W_V : Matrix dv d ℝ)
    (G Ginv : Matrix dv dv ℝ) (hG : Ginv * G = 1) :
    (W_O * Ginv) * (G * W_V) = W_O * W_V := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Ginv G W_V, hG, Matrix.one_mul]

omit [Fintype d] in
/-- Exact transpose bridge between column-convention `W_O * W_V` and row-convention
`AttentionCircuitCompositionAlgebra.ovCircuit`. -/
theorem factoredOV_eq_ovCircuit_transpose (W_O : Matrix d dv ℝ) (W_V : Matrix dv d ℝ) :
    W_O * W_V = (ovCircuit W_Vᵀ W_Oᵀ)ᵀ := by
  unfold ovCircuit
  rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]

/-- **Exact `GL(d_v)` Gauge Invariance of `M_v = W_OVᵀ H W_OV` & Full Attention→Pearce Readout:**
Replacing `(W_O, W_V)` by `(W_O G⁻¹, G W_V)` (`G⁻¹ G = 1`) leaves both `routedPearce` and the
entire cross-token Pearce readout identically unchanged. -/
theorem routedPearce_gl_dv_gauge_invariant [DecidableEq dv]
    (A : Matrix N N ℝ) (W_O : Matrix d dv ℝ) (W_V : Matrix dv d ℝ)
    (G Ginv : Matrix dv dv ℝ) (hG : Ginv * G = 1)
    (H : Matrix d d ℝ) (x : N → (d → ℝ)) (i : N) :
    routedPearce ((W_O * Ginv) * (G * W_V)) H = routedPearce (W_O * W_V) H ∧
      attnPearceReadout A ((W_O * Ginv) * (G * W_V)) H x i =
        attnPearceReadout A (W_O * W_V) H x i := by
  rw [factoredOV_gl_gauge_invariant W_O W_V G Ginv hG]
  exact ⟨rfl, rfl⟩

/-- **Exact SwiGLU Hidden-Neuron Gauge Invariance of `pearceMatrix` & `routedPearce`:**
Rescaling each MLP hidden neuron `(Wu_i, Wd_{·i}) ↦ (α_i Wu_i, α_i⁻¹ Wd_{·i})` (`α_i ≠ 0`)
leaves `pearceMatrix`, `routedPearce W_OV H_v`, and `attnPearceReadout` identically invariant. -/
theorem routedPearce_swiglu_gauge_invariant {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (α : Fin m → ℝ) (hα : ∀ j : Fin m, α j ≠ 0) (v : Fin p → ℝ)
    (A : Matrix N N ℝ) (W_OV : Matrix (Fin n) (Fin n) ℝ)
    (x : N → (Fin n → ℝ)) (i : N) :
    let Wu' : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun j c => α j * Wu j c
    let Wd' : Matrix (Fin p) (Fin m) ℝ := Matrix.of fun r j => (α j)⁻¹ * Wd r j
    pearceMatrix Wg Wu' Wd' v = pearceMatrix Wg Wu Wd v ∧
      routedPearce W_OV (pearceMatrix Wg Wu' Wd' v) =
        routedPearce W_OV (pearceMatrix Wg Wu Wd v) ∧
      attnPearceReadout A W_OV (pearceMatrix Wg Wu' Wd' v) x i =
        attnPearceReadout A W_OV (pearceMatrix Wg Wu Wd v) x i := by
  intro Wu' Wd'
  have hP : pearceMatrix Wg Wu' Wd' v = pearceMatrix Wg Wu Wd v := by
    ext a b
    simp only [pearceMatrix, Matrix.of_apply, Wu', Wd']
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    have hpull : (∑ r : Fin p, v r * ((α j)⁻¹ * Wd r j)) = (α j)⁻¹ * ∑ r : Fin p, v r * Wd r j := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun r _ => by ring
    rw [hpull]
    have hcancel := inv_mul_cancel₀ (hα j)
    linear_combination (∑ r : Fin p, v r * Wd r j) * (Wg j a * Wu j b + Wu j a * Wg j b) * hcancel
  rw [hP]
  exact ⟨rfl, rfl, rfl⟩

/-- **Exact Operator-Norm Bilinear Bound for `M_v = W_OVᵀ H W_OV`:**
If `‖W_OV u‖₂ ≤ L_OV ‖u‖₂` and `‖H u‖₂ ≤ L_H ‖u‖₂`, then
`|uᵀ M_v v| ≤ L_OV² * L_H * ‖u‖₂ * ‖v‖₂`. -/
theorem routedPearce_bilinear_op_bound (W_OV H : Matrix d d ℝ) {L_OV L_H : ℝ}
    (hLH_nn : 0 ≤ L_H)
    (hOV : ∀ u : d → ℝ, ‖WithLp.toLp 2 (W_OV.mulVec u)‖ ≤ L_OV * ‖WithLp.toLp 2 u‖)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (u v : d → ℝ) :
    |u ⬝ᵥ (routedPearce W_OV H).mulVec v| ≤
      L_OV ^ 2 * L_H * ‖WithLp.toLp 2 u‖ * ‖WithLp.toLp 2 v‖ := by
  rw [← dotProduct_routedPearce_eq]
  have hinner : (W_OV.mulVec u) ⬝ᵥ H.mulVec (W_OV.mulVec v) =
      inner ℝ (WithLp.toLp 2 (W_OV.mulVec u)) (WithLp.toLp 2 (H.mulVec (W_OV.mulVec v))) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]; simp [star_trivial]
  rw [hinner]
  have hcs := abs_real_inner_le_norm (WithLp.toLp 2 (W_OV.mulVec u))
    (WithLp.toLp 2 (H.mulVec (W_OV.mulVec v)))
  have h2 := (hH_op (W_OV.mulVec v)).trans (mul_le_mul_of_nonneg_left (hOV v) hLH_nn)
  have hprod := mul_le_mul (hOV u) h2 (norm_nonneg _) ((norm_nonneg _).trans (hOV u))
  linarith

/-- Squared Frobenius norm `‖M‖_F² = ∑_{r,c} M_{rc}²`. -/
def frobNormSq {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) : ℝ :=
  ∑ a : r, ∑ b : c, (M a b) ^ 2

/-- Frobenius norm `‖M‖_F = √(∑_{r,c} M_{rc}²)`. -/
noncomputable def frobNorm {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) : ℝ :=
  Real.sqrt (frobNormSq M)

theorem frobNormSq_nonneg {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) :
    0 ≤ frobNormSq M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobNormSq_transpose {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) :
    frobNormSq Mᵀ = frobNormSq M := by
  unfold frobNormSq; rw [Finset.sum_comm]; rfl

theorem frobNormSq_mul_le {r k c : Type*} [Fintype r] [Fintype k] [Fintype c]
    (A : Matrix r k ℝ) (B : Matrix k c ℝ) :
    frobNormSq (A * B) ≤ frobNormSq A * frobNormSq B := by
  unfold frobNormSq
  calc ∑ a : r, ∑ b : c, ((A * B) a b) ^ 2
      ≤ ∑ a : r, ∑ b : c, (∑ j : k, (A a j) ^ 2) * (∑ j : k, (B j b) ^ 2) :=
        Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ => by
          simpa only [Matrix.mul_apply] using
            Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => A a j) (fun j => B j b)
    _ = (∑ a : r, ∑ j : k, (A a j) ^ 2) * (∑ b : c, ∑ j : k, (B j b) ^ 2) := by
        simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    _ = (∑ a : r, ∑ j : k, (A a j) ^ 2) * (∑ j : k, ∑ b : c, (B j b) ^ 2) := by
        congr 1; exact Finset.sum_comm

/-- **Frobenius Spectral Bound for `M_v = W_OVᵀ H W_OV`:**
`‖W_OVᵀ H W_OV‖_F ≤ ‖W_OV‖_F² * ‖H‖_F`. -/
theorem routedPearce_frobenius_bound (W_OV H : Matrix d d ℝ) :
    frobNorm (routedPearce W_OV H) ≤ frobNorm W_OV ^ 2 * frobNorm H := by
  unfold frobNorm routedPearce
  have h1 := frobNormSq_mul_le (W_OVᵀ * H) W_OV
  have h2 := mul_le_mul_of_nonneg_right (frobNormSq_mul_le W_OVᵀ H) (frobNormSq_nonneg W_OV)
  rw [frobNormSq_transpose] at h2
  have hsq : frobNormSq (W_OVᵀ * H * W_OV) ≤ frobNormSq W_OV ^ 2 * frobNormSq H := by linarith
  calc Real.sqrt (frobNormSq (W_OVᵀ * H * W_OV))
      ≤ Real.sqrt (frobNormSq W_OV ^ 2 * frobNormSq H) := Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (frobNormSq W_OV) ^ 2 * Real.sqrt (frobNormSq H) := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (frobNormSq_nonneg W_OV),
          Real.sq_sqrt (frobNormSq_nonneg W_OV)]

/-- **Head-Routing Firewall (`range(W_OV) ⊆ ker(H_v)`):**
Whenever `H * W_OV = 0` (every OV write direction lies in the nullspace of symmetric `H`),
1. `routedPearce W_OV H = 0`,
2. every residual–attention cross-coupling vanishes (`uᵀ H (W_OV w) = 0`), and
3. the entire Attention→Pearce readout is invariant to every attention pattern `A` and sequence `x`:
   `attnPearceReadout A W_OV H x i = x_iᵀ H x_i`! -/
theorem head_routing_firewall_of_range_in_ker (W_OV H : Matrix d d ℝ)
    (hH : H.IsSymm) (hker : H * W_OV = 0) :
    routedPearce W_OV H = 0 ∧
      (∀ (u w : d → ℝ), u ⬝ᵥ H.mulVec (W_OV.mulVec w) = 0) ∧
      (∀ (A : Matrix N N ℝ) (x : N → (d → ℝ)) (i : N),
        attnPearceReadout A W_OV H x i = x i ⬝ᵥ H.mulVec (x i)) := by
  have hM : routedPearce W_OV H = 0 := by
    unfold routedPearce; rw [Matrix.mul_assoc, hker, Matrix.mul_zero]
  refine ⟨hM, fun u w => by rw [Matrix.mulVec_mulVec, hker, Matrix.zero_mulVec, dotProduct_zero],
    fun A x i => ?_⟩
  rw [attnPearce_three_term_expansion A W_OV H hH x i, hM]
  simp [Matrix.mulVec_mulVec, hker]

/-- Exact converse for residual–attention cross-coupling: `∀ u w, uᵀ H (W_OV w) = 0 ↔ H * W_OV = 0`. -/
theorem cross_coupling_zero_iff_range_in_ker [DecidableEq d] (W_OV H : Matrix d d ℝ) :
    (∀ (u w : d → ℝ), u ⬝ᵥ H.mulVec (W_OV.mulVec w) = 0) ↔ H * W_OV = 0 := by
  constructor
  · intro hall
    ext r c
    have h := hall (Pi.single r (1 : ℝ)) (Pi.single c (1 : ℝ))
    rw [Matrix.mulVec_mulVec] at h
    simpa [dotProduct, Matrix.mulVec, Pi.single_apply] using h
  · intro hker u w
    rw [Matrix.mulVec_mulVec, hker, Matrix.zero_mulVec, dotProduct_zero]

/-- For a symmetric positive-semidefinite matrix `H`, `wᵀ H w = 0` forces `H w = 0`. -/
theorem psd_symm_quad_eq_zero_imp_mulVec_eq_zero {H : Matrix d d ℝ}
    (hH : H.IsSymm) (hpsd : ∀ u : d → ℝ, 0 ≤ u ⬝ᵥ H.mulVec u)
    {w : d → ℝ} (hw : w ⬝ᵥ H.mulVec w = 0) :
    H.mulVec w = 0 := by
  let u : d → ℝ := H.mulVec w
  set a : ℝ := u ⬝ᵥ u
  set b : ℝ := u ⬝ᵥ H.mulVec u
  have ha_nn : 0 ≤ a := Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)
  have hb_nn : 0 ≤ b := hpsd u
  have hquad_nn : ∀ t : ℝ, 0 ≤ 2 * t * a + t ^ 2 * b := fun t => by
    have h := hpsd (w + t • u)
    rw [symm_quad_add hH, hw, zero_add] at h
    simp only [Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul,
      symm_dotProduct_mulVec_comm hH w u] at h
    have huw : u ⬝ᵥ H.mulVec w = a := rfl
    linarith
  have hspec := hquad_nn (-a / (b + 1))
  have halg : 2 * (-a / (b + 1)) * a + (-a / (b + 1)) ^ 2 * b =
      -(a ^ 2 * (b + 2)) / (b + 1) ^ 2 := by
    field_simp [(by linarith : (0 : ℝ) < b + 1).ne']; ring
  rw [halg, div_nonneg_iff] at hspec
  have hnum : 0 ≤ -(a ^ 2 * (b + 2)) := by
    rcases hspec with ⟨h1, _⟩ | ⟨_, h2⟩
    · exact h1
    · nlinarith [sq_pos_of_pos (by linarith : (0 : ℝ) < b + 1)]
  have hsum_zero : ∑ i : d, (u i) ^ 2 = 0 := by
    simpa only [a, dotProduct, sq] using (by nlinarith : a = 0)
  funext i
  exact sq_eq_zero_iff.mp
    ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (u j)).mp hsum_zero i (Finset.mem_univ i))

/-- **Sharp PSD Head-Routing Firewall `iff`:**
For any symmetric positive-semidefinite Pearce matrix `H`, the pulled-back operator
`routedPearce W_OV H = W_OVᵀ H W_OV` vanishes **if and only if** `H * W_OV = 0`
(`range(W_OV) ⊆ ker(H)`). -/
theorem psd_routedPearce_eq_zero_iff [DecidableEq d] (W_OV H : Matrix d d ℝ)
    (hH : H.IsSymm) (hpsd : ∀ u : d → ℝ, 0 ≤ u ⬝ᵥ H.mulVec u) :
    routedPearce W_OV H = 0 ↔ H * W_OV = 0 := by
  constructor
  · intro hM
    ext r c
    have hq : (W_OV.mulVec (Pi.single c (1 : ℝ))) ⬝ᵥ
        H.mulVec (W_OV.mulVec (Pi.single c (1 : ℝ))) = 0 := by
      rw [dotProduct_routedPearce_eq, hM, Matrix.zero_mulVec, dotProduct_zero]
    have hmv := psd_symm_quad_eq_zero_imp_mulVec_eq_zero hH hpsd hq
    rw [Matrix.mulVec_mulVec] at hmv
    simpa [Matrix.mulVec, dotProduct, Pi.single_apply] using congrFun hmv r
  · intro hker; unfold routedPearce; rw [Matrix.mul_assoc, hker, Matrix.mul_zero]

end GaugeBoundsFirewall

end AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
