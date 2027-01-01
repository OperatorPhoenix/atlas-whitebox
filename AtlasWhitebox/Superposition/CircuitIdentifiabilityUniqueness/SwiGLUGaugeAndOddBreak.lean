import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.PearceOperatorAndMatrix
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.SimpleSpectrumIdentifiability

/-!
# SwiGLU Neuron Gauge Non-Uniqueness, Rank-1/Rank-2 Identifiability & Odd-Part `O(2)` Breaking

Sub-module 4 of `AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness`.
Proves exact rescaling, permutation, and gate/up swap invariance of `pearceOp`, rank-1 symmetric
and rank-2 non-collinear bisector simple-eigenspace identifiability, and the explicit 2-neuron
`π/4`-rotated SwiGLU witness separated strictly by SwiGLU's nonlinear odd-part gate `tanh(z / 2)`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

noncomputable section

section SwiGLUGaugeAndDegenerateWitness

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Per-Neuron Rescaling Gauge Invariance of `pearceOp`:**
scaling `(u_j, d_j) ↦ (α_j • u_j, α_j⁻¹ • d_j)` (`α_j ≠ 0`) leaves `pearceOp` unchanged! -/
theorem pearceOp_gauge_invariant (s : Finset J) (w u d : J → E) (v : E)
    (α : J → ℝ) (hα : ∀ j ∈ s, α j ≠ 0) :
    pearceOp s w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) v = pearceOp s w u d v := by
  ext x; rw [pearceOp_apply, pearceOp_apply]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hne := hα j hj
  rw [real_inner_smul_right, real_inner_smul_left, smul_add, smul_add,
    smul_smul, smul_smul, smul_smul, smul_smul, smul_smul]
  congr 1 <;> (congr 1; field_simp [hne])

/-- **Neuron Permutation Invariance of `pearceOp`:**
any permutation `σ : Equiv.Perm J` leaves `pearceOp Finset.univ` unchanged! -/
theorem pearceOp_perm_invariant [Fintype J] (w u d : J → E) (v : E) (σ : Equiv.Perm J) :
    pearceOp Finset.univ (w ∘ σ) (u ∘ σ) (d ∘ σ) v = pearceOp Finset.univ w u d v := by
  ext x; rw [pearceOp_apply, pearceOp_apply]
  exact Equiv.sum_comp σ (fun j => (inner ℝ v (d j) / 2) •
    (inner ℝ (w j) x • u j + inner ℝ (u j) x • w j))

/-- **Combined `(α, σ)` Rescaling-and-Permutation Gauge Invariance of `pearceOp`, `bilinearMLP`,
and `gluMLP` (for ANY activation `act`):** -/
theorem pearceOp_gauge_perm_invariant [Fintype J] (act : ℝ → ℝ) (w u d : J → E) (v : E)
    (σ : Equiv.Perm J) (α : J → ℝ) (hα : ∀ j, α j ≠ 0) :
    pearceOp Finset.univ (w ∘ σ) (fun j => α j • u (σ j)) (fun j => (α j)⁻¹ • d (σ j)) v =
        pearceOp Finset.univ w u d v ∧
      (∀ x : E,
        gluMLP Finset.univ act (w ∘ σ) (fun j => α j • u (σ j)) (fun j => (α j)⁻¹ • d (σ j)) x =
          gluMLP Finset.univ act w u d x) := by
  constructor
  · change pearceOp Finset.univ (w ∘ σ) (fun j => α j • (u ∘ σ) j) (fun j => (α j)⁻¹ • (d ∘ σ) j) v = _
    rw [pearceOp_gauge_invariant Finset.univ (w ∘ σ) (u ∘ σ) (d ∘ σ) v α (fun j _ => hα j)]
    exact pearceOp_perm_invariant w u d v σ
  · intro x
    change gluMLP Finset.univ act (w ∘ σ) (fun j => α j • (u ∘ σ) j) (fun j => (α j)⁻¹ • (d ∘ σ) j) x = _
    rw [gluMLP_gauge_invariant Finset.univ act (w ∘ σ) (u ∘ σ) (d ∘ σ) α (fun j _ => hα j) x]
    exact Equiv.sum_comp σ (fun j => EditGauge.gluWrite act (w j) (u j) (d j) x)

/-- **Gate/Up Swap Symmetry of the Pearce Bilinear Operator:**
swapping `w ↔ u` leaves `pearceOp` identically invariant! -/
theorem pearceOp_swap_w_u (s : Finset J) (w u d : J → E) (v : E) :
    pearceOp s u w d v = pearceOp s w u d v := by
  ext x; rw [pearceOp_apply, pearceOp_apply]
  exact Finset.sum_congr rfl fun _ _ => by rw [add_comm]

/-- **Rank-1 Symmetric Neuron Simple-Eigenspace Identifiability:**
for a single symmetric neuron `(w, w, d)` with `w ≠ 0` and `c = ⟨v, d⟩ ≠ 0`, the Pearce operator
has exact nonzero eigenspace `ℝ ∙ w` (`finrank = 1`), so its unit eigenvector is uniquely
`± (‖w‖⁻¹ • w)`! -/
theorem single_neuron_symmetric_simple_eigenspace {w d v : E}
    (hw : w ≠ 0) (hc : inner ℝ v d ≠ 0) :
    let H : E →ₗ[ℝ] E := pearceOp (Finset.univ : Finset (Fin 1)) (fun _ => w) (fun _ => w) (fun _ => d) v
    let μ : ℝ := inner ℝ v d * ‖w‖ ^ 2
    Module.End.eigenspace H μ = Submodule.span ℝ {w} ∧
      Module.finrank ℝ (Module.End.eigenspace H μ) = 1 ∧
      (∀ u : E, H u = μ • u → ‖u‖ = 1 → u = ‖w‖⁻¹ • w ∨ u = -(‖w‖⁻¹ • w)) := by
  intro H μ
  have hH_apply : ∀ x : E, H x = (inner ℝ v d * inner ℝ w x) • w := fun x => by
    dsimp only [H]; rw [pearceOp_apply]
    simp only [Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton, ← two_smul ℝ, smul_smul]
    congr 1; ring
  have hμ_ne : μ ≠ 0 := mul_ne_zero hc (pow_ne_zero 2 (norm_ne_zero_iff.mpr hw))
  have heig_eq : Module.End.eigenspace H μ = Submodule.span ℝ {w} := by
    ext x; rw [Module.End.mem_eigenspace_iff, Submodule.mem_span_singleton]
    refine ⟨fun hx => ⟨(inner ℝ v d * inner ℝ w x) / μ, ?_⟩, ?_⟩
    · rw [hH_apply] at hx
      rw [div_eq_inv_mul, ← smul_smul, hx, smul_smul, inv_mul_cancel₀ hμ_ne, one_smul]
    · rintro ⟨a, rfl⟩
      rw [hH_apply, real_inner_smul_right, real_inner_self_eq_norm_sq, smul_smul]
      congr 1; dsimp only [μ]; ring
  have hfin1 : Module.finrank ℝ (Module.End.eigenspace H μ) = 1 := by rw [heig_eq, finrank_span_singleton hw]
  refine ⟨heig_eq, hfin1, fun u hu hnu => ?_⟩
  have hwn_pos : 0 < ‖w‖ := norm_pos_iff.mpr hw
  have hw_unit : ‖‖w‖⁻¹ • w‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hwn_pos), inv_mul_cancel₀ hwn_pos.ne']
  have hw_eig : H (‖w‖⁻¹ • w) = μ • (‖w‖⁻¹ • w) := by
    rw [hH_apply, real_inner_smul_right, real_inner_self_eq_norm_sq, smul_smul]
    congr 1; dsimp only [μ]; ring
  exact simple_eigenvalue_unique_up_to_sign H μ hfin1 hu hw_eig hnu hw_unit

/-- **Rank-2 Non-Collinear Neuron Exact Bisector Simple-Eigenspace Splitting:**
for a single neuron `(w, u, d)` with unit vectors `‖w‖ = ‖u‖ = 1`, `w ≠ u`, `w ≠ -u`, and
`c = ⟨v, d⟩ ≠ 0`, its Pearce operator splits into TWO strictly distinct simple eigenspaces
`ℝ ∙ (w + u)` and `ℝ ∙ (w - u)` with eigenvalues `λ₊ = (c / 2) * (1 + ⟨w, u⟩)` and
`λ₋ = (c / 2) * (⟨w, u⟩ - 1)` (`λ₊ ≠ λ₋`, both `finrank = 1`)! -/
theorem single_neuron_bisector_simple_eigenspaces {w u d v : E}
    (hnw : ‖w‖ = 1) (hnu : ‖u‖ = 1) (hne_pos : w ≠ u) (hne_neg : w ≠ -u)
    (hc : inner ℝ v d ≠ 0) :
    let H : E →ₗ[ℝ] E := pearceOp (Finset.univ : Finset (Fin 1)) (fun _ => w) (fun _ => u) (fun _ => d) v
    let lamPos : ℝ := (inner ℝ v d / 2) * (1 + inner ℝ w u)
    let lamNeg : ℝ := (inner ℝ v d / 2) * (inner ℝ w u - 1)
    lamPos ≠ lamNeg ∧
      Module.End.eigenspace H lamPos = Submodule.span ℝ {w + u} ∧
      Module.End.eigenspace H lamNeg = Submodule.span ℝ {w - u} ∧
      Module.finrank ℝ (Module.End.eigenspace H lamPos) = 1 ∧
      Module.finrank ℝ (Module.End.eigenspace H lamNeg) = 1 := by
  intro H lamPos lamNeg
  have hH_apply : ∀ x : E, H x = (inner ℝ v d / 2) • (inner ℝ w x • u + inner ℝ u x • w) := fun x => by
    dsimp only [H]; rw [pearceOp_apply]
    simp only [Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton]
  have hwu_ne1 : inner ℝ w u ≠ 1 := fun h1 => hne_pos (sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp
    (by rw [norm_sub_sq_real, hnw, hnu, h1]; ring))))
  have hwu_nem1 : inner ℝ w u ≠ -1 := fun hm1 => hne_neg (eq_neg_of_add_eq_zero_left (norm_eq_zero.mp
    (sq_eq_zero_iff.mp (by rw [norm_add_sq_real, hnw, hnu, hm1]; ring))))
  have hlam_ne : lamPos ≠ lamNeg := fun h => hc (by dsimp only [lamPos, lamNeg] at h; linarith)
  have hlamPos_ne : lamPos ≠ 0 := mul_ne_zero (div_ne_zero hc two_ne_zero) (fun h => hwu_nem1 (by linarith))
  have hlamNeg_ne : lamNeg ≠ 0 := mul_ne_zero (div_ne_zero hc two_ne_zero) (sub_ne_zero.mpr hwu_ne1)
  have hH_wp : H (w + u) = lamPos • (w + u) := by
    rw [hH_apply, inner_add_right, inner_add_right, real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq, hnw, hnu, real_inner_comm w u]
    dsimp only [lamPos]; rw [smul_add, smul_add, smul_smul, smul_smul, add_comm]
    congr 1 <;> congr 1 <;> ring
  have hH_wm : H (w - u) = lamNeg • (w - u) := by
    rw [hH_apply, inner_sub_right, inner_sub_right, real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq, hnw, hnu, real_inner_comm w u]
    dsimp only [lamNeg]; rw [smul_add, smul_sub, smul_smul, smul_smul]
    have h1 : ((inner ℝ v d / 2) * (1 ^ 2 - inner ℝ w u)) • u = -(((inner ℝ v d / 2) * (inner ℝ w u - 1)) • u) := by
      rw [← neg_smul]; congr 1; ring
    have h2 : ((inner ℝ v d / 2) * (inner ℝ w u - 1 ^ 2)) • w = ((inner ℝ v d / 2) * (inner ℝ w u - 1)) • w := by
      congr 1; ring
    rw [h1, h2, add_comm, ← sub_eq_add_neg]
  have horth_eig : ∀ {x y : E} {μ₁ μ₂ : ℝ}, μ₁ ≠ μ₂ → H x = μ₁ • x → H y = μ₂ • y → inner ℝ y x = 0 :=
    fun {x y μ₁ μ₂} hne hx hy => by
      have hsym : inner ℝ (H y) x = inner ℝ y (H x) :=
        pearceOp_isSymmetric (Finset.univ : Finset (Fin 1)) (fun _ => w) (fun _ => u) (fun _ => d) v y x
      rw [hy, hx, real_inner_smul_left, real_inner_smul_right] at hsym
      exact (mul_eq_zero.mp (by linarith : (μ₁ - μ₂) * inner ℝ y x = 0)).resolve_left (sub_ne_zero.mpr hne)
  have heigPos : Module.End.eigenspace H lamPos = Submodule.span ℝ {w + u} := by
    ext x; rw [Module.End.mem_eigenspace_iff, Submodule.mem_span_singleton]
    refine ⟨fun hx => ?_, fun ⟨a, ha⟩ => by rw [← ha, map_smul, hH_wp, smul_comm]⟩
    have hcoeff : inner ℝ w x = inner ℝ u x := by
      have hz := horth_eig hlam_ne hx hH_wm; rw [inner_sub_left] at hz; linarith
    refine ⟨((inner ℝ v d / 2) * inner ℝ w x) / lamPos, ?_⟩
    have hx' : lamPos • x = ((inner ℝ v d / 2) * inner ℝ w x) • (w + u) := by
      rw [← hx, hH_apply, ← hcoeff, ← smul_add, smul_smul, add_comm]
    rw [div_eq_inv_mul, ← smul_smul, ← hx', smul_smul, inv_mul_cancel₀ hlamPos_ne, one_smul]
  have heigNeg : Module.End.eigenspace H lamNeg = Submodule.span ℝ {w - u} := by
    ext x; rw [Module.End.mem_eigenspace_iff, Submodule.mem_span_singleton]
    refine ⟨fun hx => ?_, fun ⟨a, ha⟩ => by rw [← ha, map_smul, hH_wm, smul_comm]⟩
    have hcoeff : inner ℝ u x = -inner ℝ w x := by
      have hz := horth_eig hlam_ne.symm hx hH_wp; rw [inner_add_left] at hz; linarith
    refine ⟨-((inner ℝ v d / 2) * inner ℝ w x) / lamNeg, ?_⟩
    have hx' : lamNeg • x = (-((inner ℝ v d / 2) * inner ℝ w x)) • (w - u) := by
      rw [← hx, hH_apply, hcoeff, smul_add, smul_sub, smul_smul, smul_smul, neg_smul, neg_smul,
        mul_neg, neg_smul, sub_neg_eq_add, add_comm]
    rw [div_eq_inv_mul, ← smul_smul, ← hx', smul_smul, inv_mul_cancel₀ hlamNeg_ne, one_smul]
  exact ⟨hlam_ne, heigPos, heigNeg,
    by rw [heigPos, finrank_span_singleton (fun h => hne_neg (eq_neg_of_add_eq_zero_left h))],
    by rw [heigNeg, finrank_span_singleton (sub_ne_zero.mpr hne_pos)]⟩

private theorem tanh_half_pos : 0 < Real.tanh (1 / 2) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hc : 0 < (Real.exp (1 / 2 : ℝ) + Real.exp (-(1 / 2 : ℝ))) / 2 := by positivity
  have hlt : Real.exp (-(1 / 2 : ℝ)) < Real.exp (1 / 2 : ℝ) := Real.exp_lt_exp.mpr (by norm_num)
  exact div_pos (by linarith) hc

/-- **2-Neuron Degenerate-Subspace SwiGLU Non-Uniqueness & Nonlinear Odd-Part `O(2)` Symmetry Breaking:**
for ANY orthonormal pair `e₁, e₂` and nonzero write vector `v ≠ 0`, consider two 2-neuron SwiGLU
parameterizations spanning the same degenerate eigenspace (`λ₁ = λ₂`):
- `A`: `w_A = ![e₁, e₂], u_A = ![e₁, e₂], d_A = ![v, v]`;
- `B`: `w_B = ![e₁', e₂'], u_B = ![e₁', e₂'], d_B = ![v, v]` rotated by `π / 4` (`e₁' = (e₁ + e₂)/√2`,
  `e₂' = (-e₁ + e₂)/√2`).
Then:
1. **Identical Pearce Operator:** `pearceOp A = pearceOp B`;
2. **Identical Bilinear MLP & SwiGLU Even Part:** `∀ x, bilinearMLP A x = bilinearMLP B x` and
   `∀ x, SwiGLU_A(x) + SwiGLU_A(-x) = SwiGLU_B(x) + SwiGLU_B(-x)`;
3. **NOT Gauge-Equivalent:** no neuron permutation `σ ∈ Equiv.Perm (Fin 2)` and scalar rescalings
   `α` map `w_A` to `w_B`;
4. **SwiGLU Odd Part Strictly Breaks `O(2)` Symmetry:**
   `gluOddMLP A e₁ = tanh(1/2) • v ≠ 0 = gluOddMLP B e₁`! -/
theorem two_neuron_swiglu_degenerate_nonuniqueness_and_odd_break {e₁ e₂ v : E}
    (he₁ : ‖e₁‖ = 1) (he₂ : ‖e₂‖ = 1) (horth : inner ℝ e₁ e₂ = 0) (hv : v ≠ 0) :
    let s2 : Finset (Fin 2) := Finset.univ
    let wA : Fin 2 → E := ![e₁, e₂]
    let e₁' : E := (Real.sqrt 2)⁻¹ • (e₁ + e₂)
    let e₂' : E := (Real.sqrt 2)⁻¹ • (-e₁ + e₂)
    let wB : Fin 2 → E := ![e₁', e₂']
    let d : Fin 2 → E := fun _ => v
    pearceOp s2 wA wA d v = pearceOp s2 wB wB d v ∧
      (∀ x : E, bilinearMLP s2 wA wA d x = bilinearMLP s2 wB wB d x) ∧
      (∀ x : E,
        gluMLP s2 EditGauge.silu wA wA d x + gluMLP s2 EditGauge.silu wA wA d (-x) =
          gluMLP s2 EditGauge.silu wB wB d x + gluMLP s2 EditGauge.silu wB wB d (-x)) ∧
      (¬ ∃ (σ : Equiv.Perm (Fin 2)) (α : Fin 2 → ℝ), ∀ j : Fin 2, wB j = α j • wA (σ j)) ∧
      gluOddMLP s2 sigmoid wA wA d e₁ ≠ gluOddMLP s2 sigmoid wB wB d e₁ := by
  intro s2 wA e₁' e₂' wB d
  have hrt2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hinv_sq : ((Real.sqrt 2)⁻¹) ^ 2 = 1 / 2 := by rw [inv_pow, Real.sq_sqrt (by norm_num)]; norm_num
  have horth21 : inner ℝ e₂ e₁ = 0 := by rw [real_inner_comm]; exact horth
  have hbilin : ∀ x : E, bilinearMLP s2 wA wA d x = bilinearMLP s2 wB wB d x := fun x => by
    unfold bilinearMLP bilinearUnit; dsimp only [s2, wA, wB, d]
    rw [Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, ← add_smul, ← sq]
    congr 1; dsimp only [e₁', e₂']
    rw [real_inner_smul_left, real_inner_smul_left, inner_add_left, inner_add_left, inner_neg_left]
    linear_combination -2 * ((inner ℝ e₁ x) ^ 2 + (inner ℝ e₂ x) ^ 2) * hinv_sq
  have hpearce : pearceOp s2 wA wA d v = pearceOp s2 wB wB d v :=
    symmetric_operator_unique_of_quadratic_eq (pearceOp_isSymmetric _ _ _ _ _) (pearceOp_isSymmetric _ _ _ _ _)
      fun x => by rw [← inner_bilinearMLP_eq_pearceOp, ← inner_bilinearMLP_eq_pearceOp, hbilin x]
  have heven : ∀ x : E,
      gluMLP s2 EditGauge.silu wA wA d x + gluMLP s2 EditGauge.silu wA wA d (-x) =
        gluMLP s2 EditGauge.silu wB wB d x + gluMLP s2 EditGauge.silu wB wB d (-x) := fun x => by
    have hA := glu_even_eq_bilinear s2 unitSumGate_sigmoid wA wA d x
    have hB := glu_even_eq_bilinear s2 unitSumGate_sigmoid wB wB d x
    rw [gatedAct_sigmoid_eq_silu] at hA hB; rw [hA, hB, hbilin x]
  have hnot_gauge : ¬ ∃ (σ : Equiv.Perm (Fin 2)) (α : Fin 2 → ℝ), ∀ j : Fin 2, wB j = α j • wA (σ j) := by
    rintro ⟨σ, α, h⟩
    have h0 := h 0; simp only [wB, Matrix.cons_val_zero] at h0
    have h_in1 : inner ℝ e₁ e₁' = (Real.sqrt 2)⁻¹ := by
      dsimp only [e₁']; rw [real_inner_smul_right, inner_add_right, real_inner_self_eq_norm_sq, he₁, horth]; ring
    have h_in2 : inner ℝ e₂ e₁' = (Real.sqrt 2)⁻¹ := by
      dsimp only [e₁']; rw [real_inner_smul_right, inner_add_right, horth21, real_inner_self_eq_norm_sq, he₂]; ring
    by_cases hσ : σ 0 = 0
    · rw [hσ] at h0; simp only [wA, Matrix.cons_val_zero] at h0
      have hz : inner ℝ e₂ e₁' = 0 := by rw [h0, real_inner_smul_right, horth21, mul_zero]
      exact inv_ne_zero hrt2_pos.ne' (h_in2.symm.trans hz)
    · have hσ1 : σ 0 = 1 := Fin.ext (by have := (σ 0).2; have : (σ 0).1 ≠ 0 := fun hz => hσ (Fin.ext hz); omega)
      rw [hσ1] at h0; simp only [wA, Matrix.cons_val_one, Matrix.cons_val_zero] at h0
      have hz : inner ℝ e₁ e₁' = 0 := by rw [h0, real_inner_smul_right, horth, mul_zero]
      exact inv_ne_zero hrt2_pos.ne' (h_in1.symm.trans hz)
  have hodd_ne : gluOddMLP s2 sigmoid wA wA d e₁ ≠ gluOddMLP s2 sigmoid wB wB d e₁ := by
    have hA_val : gluOddMLP s2 sigmoid wA wA d e₁ = Real.tanh (1 / 2) • v := by
      unfold gluOddMLP gluOddWrite; dsimp only [s2, wA, d]; rw [Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, real_inner_self_eq_norm_sq, he₁, horth21,
        oddGateFactor_sigmoid_eq_tanh]; norm_num
    have hB_val : gluOddMLP s2 sigmoid wB wB d e₁ = 0 := by
      unfold gluOddMLP gluOddWrite; dsimp only [s2, wB, d]; rw [Fin.sum_univ_two]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, oddGateFactor_sigmoid_eq_tanh]
      have h1 : inner ℝ e₁' e₁ = (Real.sqrt 2)⁻¹ := by
        dsimp only [e₁']; rw [real_inner_smul_left, inner_add_left, real_inner_self_eq_norm_sq, he₁, horth21]; ring
      have h2 : inner ℝ e₂' e₁ = -(Real.sqrt 2)⁻¹ := by
        dsimp only [e₂']; rw [real_inner_smul_left, inner_add_left, inner_neg_left, real_inner_self_eq_norm_sq,
          he₁, horth21]; ring
      rw [h1, h2, neg_div, Real.tanh_neg, ← add_smul]
      rw [show (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ * Real.tanh ((Real.sqrt 2)⁻¹ / 2) +
          -(Real.sqrt 2)⁻¹ * -(Real.sqrt 2)⁻¹ * -Real.tanh ((Real.sqrt 2)⁻¹ / 2) = 0 by ring, zero_smul]
    rw [hA_val, hB_val]; exact smul_ne_zero tanh_half_pos.ne' hv
  exact ⟨hpearce, hbilin, heven, hnot_gauge, hodd_ne⟩

end SwiGLUGaugeAndDegenerateWitness

end

end AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
