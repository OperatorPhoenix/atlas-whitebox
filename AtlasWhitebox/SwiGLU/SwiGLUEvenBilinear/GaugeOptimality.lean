import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear.ParityCollapseAndMatrix

/-!
# Bilinear-Tensor Gauge Invariance and AM-GM Balanced Edit-Cost Optimality

Proves invariance of `gluMLP`, `bilinearMLP`, `symBilinearTensor`, `gluMatrix`, and
`bilinearMatrix` under per-neuron rescaling `(u_j, d_j) ↦ (α_j • u_j, α_j⁻¹ • d_j)` (`α_j ≠ 0`),
and proves the AM-GM excess identity and unique positive minimizer `α* = √(‖Δd‖ / ‖Δu‖)` for
coupled Euclidean edit cost `‖α • Δu‖² + ‖α⁻¹ • Δd‖²` (wired to `EditGauge.gauge_costs`).
-/

namespace AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered

noncomputable section

/-! ### 3. Exact Bilinear-Tensor Gauge Invariance (Wired to `EditGauge`) -/

section BilinearGauge

variable {J U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- Full GLU MLP gauge invariance, directly instantiating `EditGauge.mlp_gauge_invariant`. -/
theorem gluMLP_gauge_invariant (s : Finset J) (act : ℝ → ℝ) (w u : J → U) (d : J → D)
    (α : J → ℝ) (hα : ∀ j ∈ s, α j ≠ 0) (x : U) :
    gluMLP s act w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) x =
      gluMLP s act w u d x :=
  EditGauge.mlp_gauge_invariant s act w u d α hα x

/-- Single bilinear neuron gauge invariance, via `EditGauge.glu_gauge_invariant`. -/
theorem bilinearUnit_gauge_invariant (w u : U) (d : D) (α : ℝ) (hα : α ≠ 0) (x : U) :
    bilinearUnit w (α • u) (α⁻¹ • d) x = bilinearUnit w u d x :=
  EditGauge.glu_gauge_invariant id w u α hα d x

/-- Multi-neuron Pearce bilinear MLP gauge invariance, via `EditGauge.mlp_gauge_invariant`. -/
theorem bilinearMLP_gauge_invariant (s : Finset J) (w u : J → U) (d : J → D)
    (α : J → ℝ) (hα : ∀ j ∈ s, α j ≠ 0) (x : U) :
    bilinearMLP s w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) x =
      bilinearMLP s w u d x :=
  EditGauge.mlp_gauge_invariant s id w u d α hα x

/-- **Full Symmetric Bilinear Tensor Gauge Invariance:** per-neuron rescaling
`(u_j, d_j) ↦ (α_j • u_j, α_j⁻¹ • d_j)` leaves `symBilinearTensor` identically invariant at every
pair `(x, y)`. -/
theorem symBilinearTensor_gauge_invariant (s : Finset J) (w u : J → U) (d : J → D)
    (α : J → ℝ) (hα : ∀ j ∈ s, α j ≠ 0) (x y : U) :
    symBilinearTensor s w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) x y =
      symBilinearTensor s w u d x y := by
  unfold symBilinearTensor
  refine Finset.sum_congr rfl fun j hj => ?_
  have hne : α j ≠ 0 := hα j hj
  rw [real_inner_smul_left, real_inner_smul_left, smul_smul]
  congr 1
  field_simp

/-- **Even and odd part gauge invariance:** under `(u_j, d_j) ↦ (α_j • u_j, α_j⁻¹ • d_j)` with
`α_j ≠ 0`, both the symmetric part `GLU(x) + GLU(-x)` and the antisymmetric part
`GLU(x) - GLU(-x)` are invariant for any gate activation `act` (wired to
`EditGauge.mlp_gauge_invariant`). -/
theorem gluEven_odd_gauge_invariant (s : Finset J) (act : ℝ → ℝ) (w u : J → U) (d : J → D)
    (α : J → ℝ) (hα : ∀ j ∈ s, α j ≠ 0) (x : U) :
    (gluMLP s act w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) x +
        gluMLP s act w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) (-x) =
      gluMLP s act w u d x + gluMLP s act w u d (-x)) ∧
    (gluMLP s act w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) x -
        gluMLP s act w (fun j => α j • u j) (fun j => (α j)⁻¹ • d j) (-x) =
      gluMLP s act w u d x - gluMLP s act w u d (-x)) := by
  have hpos := gluMLP_gauge_invariant s act w u d α hα x
  have hneg := gluMLP_gauge_invariant s act w u d α hα (-x)
  exact ⟨by rw [hpos, hneg], by rw [hpos, hneg]⟩

/-- Matrix-form diagonal rescaling gauge invariance for `gluMatrix` and `bilinearMatrix`. -/
theorem gluMatrix_gauge_invariant {m n p : ℕ} (ψ : ℝ → ℝ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (α : Fin m → ℝ) (hα : ∀ i, α i ≠ 0) (x : Fin n → ℝ) :
    gluMatrix ψ Wg (Matrix.of fun i k => α i * Wu i k)
        (Matrix.of fun r i => (α i)⁻¹ * Wd r i) x =
      gluMatrix ψ Wg Wu Wd x := by
  funext r
  simp only [gluMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hne : α i ≠ 0 := hα i
  have hrow : (∑ k : Fin n, α i * Wu i k * x k) = α i * ∑ k : Fin n, Wu i k * x k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hrow]
  field_simp

theorem bilinearMatrix_gauge_invariant {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (α : Fin m → ℝ) (hα : ∀ i, α i ≠ 0) (x : Fin n → ℝ) :
    bilinearMatrix Wg (Matrix.of fun i k => α i * Wu i k)
        (Matrix.of fun r i => (α i)⁻¹ * Wd r i) x =
      bilinearMatrix Wg Wu Wd x := by
  have h1 := gluMatrix_even_eq_bilinear unitSumGate_sigmoid Wg
    (Matrix.of fun i k => α i * Wu i k) (Matrix.of fun r i => (α i)⁻¹ * Wd r i) x
  have h2 := gluMatrix_even_eq_bilinear unitSumGate_sigmoid Wg Wu Wd x
  rw [← h1, ← h2, gluMatrix_gauge_invariant sigmoid Wg Wu Wd α hα x,
    gluMatrix_gauge_invariant sigmoid Wg Wu Wd α hα (-x)]

end BilinearGauge

/-! ### 4. AM-GM Balanced-Gauge Edit-Cost Optimality (Wired to `EditGauge.gauge_costs`) -/

section BalancedGaugeCost

variable {U D : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
  [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- Squared Euclidean edit cost of a coupled `(Δu, Δd)` edit in gauge `α`:
`‖α • Δu‖² + ‖α⁻¹ • Δd‖²`. -/
def gaugeEditCost (α : ℝ) (Δu : U) (Δd : D) : ℝ :=
  ‖α • Δu‖ ^ 2 + ‖α⁻¹ • Δd‖ ^ 2

theorem gaugeEditCost_eq_sq_sum {α : ℝ} (hα : 0 < α) (Δu : U) (Δd : D) :
    gaugeEditCost α Δu Δd = α ^ 2 * ‖Δu‖ ^ 2 + α⁻¹ ^ 2 * ‖Δd‖ ^ 2 := by
  unfold gaugeEditCost
  rw [norm_smul, norm_smul, Real.norm_of_nonneg (le_of_lt hα),
    Real.norm_of_nonneg (le_of_lt (inv_pos.mpr hα))]
  ring

/-- **AM-GM excess identity (wired to `EditGauge.gauge_costs`):**
for every `α ≠ 0`, `‖α • Δu‖² + ‖α⁻¹ • Δd‖² = 2 ‖Δu‖ ‖Δd‖ + (‖α • Δu‖ - ‖α⁻¹ • Δd‖)²`. -/
theorem gaugeEditCost_eq_two_mul_add_sq {α : ℝ} (hα : α ≠ 0) (Δu : U) (Δd : D) :
    gaugeEditCost α Δu Δd = 2 * (‖Δu‖ * ‖Δd‖) + (‖α • Δu‖ - ‖α⁻¹ • Δd‖) ^ 2 := by
  have hprod : ‖α • Δu‖ * ‖α⁻¹ • Δd‖ = ‖Δu‖ * ‖Δd‖ :=
    (EditGauge.gauge_costs α hα Δu Δd Δd).1
  unfold gaugeEditCost
  linarith [sq_sub_sq ‖α • Δu‖ ‖α⁻¹ • Δd‖, hprod]

/-- Explicit positive-gauge scalar form of the exact AM-GM excess identity:
`α² ‖Δu‖² + α⁻² ‖Δd‖² = 2 ‖Δu‖ ‖Δd‖ + (α ‖Δu‖ - α⁻¹ ‖Δd‖)²`. -/
theorem gaugeEditCost_eq_two_mul_add_sq_pos {α : ℝ} (hα : 0 < α) (Δu : U) (Δd : D) :
    α ^ 2 * ‖Δu‖ ^ 2 + α⁻¹ ^ 2 * ‖Δd‖ ^ 2 =
      2 * (‖Δu‖ * ‖Δd‖) + (α * ‖Δu‖ - α⁻¹ * ‖Δd‖) ^ 2 := by
  rw [← gaugeEditCost_eq_sq_sum hα Δu Δd, gaugeEditCost_eq_two_mul_add_sq (ne_of_gt hα) Δu Δd,
    norm_smul, norm_smul, Real.norm_of_nonneg (le_of_lt hα),
    Real.norm_of_nonneg (le_of_lt (inv_pos.mpr hα))]

/-- Universal lower bound `2 ‖Δu‖ ‖Δd‖ ≤ ‖α • Δu‖² + ‖α⁻¹ • Δd‖²` for every `α ≠ 0`. -/
theorem gaugeEditCost_ge_two_mul {α : ℝ} (hα : α ≠ 0) (Δu : U) (Δd : D) :
    2 * (‖Δu‖ * ‖Δd‖) ≤ gaugeEditCost α Δu Δd := by
  rw [gaugeEditCost_eq_two_mul_add_sq hα Δu Δd]
  linarith [sq_nonneg (‖α • Δu‖ - ‖α⁻¹ • Δd‖)]

/-- Equality holds in the gauge edit-cost lower bound iff the rescaled norms are balanced:
`‖α • Δu‖ = ‖α⁻¹ • Δd‖`. -/
theorem gaugeEditCost_eq_min_iff_balanced {α : ℝ} (hα : α ≠ 0) (Δu : U) (Δd : D) :
    gaugeEditCost α Δu Δd = 2 * (‖Δu‖ * ‖Δd‖) ↔ ‖α • Δu‖ = ‖α⁻¹ • Δd‖ := by
  rw [gaugeEditCost_eq_two_mul_add_sq hα Δu Δd]
  exact ⟨fun h => sub_eq_zero.mp (sq_eq_zero_iff.mp (by linarith)),
    fun h => by rw [h, sub_self, zero_pow two_ne_zero, add_zero]⟩

/-- For positive `α` and nonzero `Δu, Δd`, equality holds iff `α² = ‖Δd‖ / ‖Δu‖`. -/
theorem gaugeEditCost_eq_min_iff_sq {α : ℝ} (hα : 0 < α) {Δu : U} {Δd : D}
    (hu : Δu ≠ 0) :
    gaugeEditCost α Δu Δd = 2 * (‖Δu‖ * ‖Δd‖) ↔ α ^ 2 = ‖Δd‖ / ‖Δu‖ := by
  have hnu : 0 < ‖Δu‖ := norm_pos_iff.mpr hu
  have hαne : α ≠ 0 := hα.ne'
  have hnu_ne : ‖Δu‖ ≠ 0 := hnu.ne'
  rw [gaugeEditCost_eq_min_iff_balanced hαne Δu Δd, norm_smul, norm_smul,
    Real.norm_of_nonneg hα.le, Real.norm_of_nonneg (inv_pos.mpr hα).le]
  constructor
  · intro h
    refine eq_div_of_mul_eq hnu_ne ?_
    calc α ^ 2 * ‖Δu‖ = α * (α * ‖Δu‖) := by ring
      _ = α * (α⁻¹ * ‖Δd‖) := congrArg (α * ·) h
      _ = ‖Δd‖ := by field_simp
  · intro h
    calc α * ‖Δu‖ = α⁻¹ * (α ^ 2 * ‖Δu‖) := by field_simp
      _ = α⁻¹ * ‖Δd‖ := by rw [h, div_mul_cancel₀ _ hnu_ne]

/-- **AM-GM Balanced-Gauge Edit-Cost Optimality (`balanced_gauge_edit_cost_min`):**
for nonzero `Δu, Δd`, `min_{α > 0} (α² ‖Δu‖² + α⁻² ‖Δd‖²) = 2 ‖Δu‖ ‖Δd‖`, attained uniquely
at `α* = √(‖Δd‖ / ‖Δu‖)` (`α*² = ‖Δd‖ / ‖Δu‖`). -/
theorem balanced_gauge_edit_cost_min {Δu : U} {Δd : D} (hu : Δu ≠ 0) (hd : Δd ≠ 0) :
    let αstar := Real.sqrt (‖Δd‖ / ‖Δu‖)
    0 < αstar ∧
    αstar ^ 2 = ‖Δd‖ / ‖Δu‖ ∧
    gaugeEditCost αstar Δu Δd = 2 * (‖Δu‖ * ‖Δd‖) ∧
    (∀ α : ℝ, 0 < α → 2 * (‖Δu‖ * ‖Δd‖) ≤ gaugeEditCost α Δu Δd) ∧
    (∀ α : ℝ, 0 < α → gaugeEditCost α Δu Δd = 2 * (‖Δu‖ * ‖Δd‖) → α = αstar) := by
  intro αstar
  have hratio : 0 < ‖Δd‖ / ‖Δu‖ := div_pos (norm_pos_iff.mpr hd) (norm_pos_iff.mpr hu)
  have hpos : 0 < αstar := Real.sqrt_pos.mpr hratio
  have hsq : αstar ^ 2 = ‖Δd‖ / ‖Δu‖ := Real.sq_sqrt hratio.le
  refine ⟨hpos, hsq, (gaugeEditCost_eq_min_iff_sq hpos hu).mpr hsq,
    fun α hα => gaugeEditCost_ge_two_mul hα.ne' Δu Δd, fun α hα heq => ?_⟩
  rw [← Real.sqrt_sq hα.le, (gaugeEditCost_eq_min_iff_sq hα hu).mp heq]

/-- `IsLeast` formulation of balanced-gauge edit-cost optimality over `{α : ℝ | 0 < α}`. -/
theorem isLeast_gaugeEditCost {Δu : U} {Δd : D} (hu : Δu ≠ 0) (hd : Δd ≠ 0) :
    IsLeast {c : ℝ | ∃ α : ℝ, 0 < α ∧ c = gaugeEditCost α Δu Δd} (2 * (‖Δu‖ * ‖Δd‖)) := by
  obtain ⟨hpos, _, hatt, hmin, _⟩ := balanced_gauge_edit_cost_min hu hd
  exact ⟨⟨Real.sqrt (‖Δd‖ / ‖Δu‖), hpos, hatt.symm⟩, by rintro _ ⟨α, hα, rfl⟩; exact hmin α hα⟩

/-- Any unbalanced positive gauge pays a strictly positive penalty above `2 ‖Δu‖ ‖Δd‖`. -/
theorem gaugeEditCost_strict_gt_of_ne {α : ℝ} (hα : 0 < α) {Δu : U} {Δd : D}
    (hu : Δu ≠ 0) (hne : α ^ 2 ≠ ‖Δd‖ / ‖Δu‖) :
    2 * (‖Δu‖ * ‖Δd‖) < gaugeEditCost α Δu Δd :=
  lt_of_le_of_ne (gaugeEditCost_ge_two_mul hα.ne' Δu Δd) fun heq =>
    hne ((gaugeEditCost_eq_min_iff_sq hα hu).mp heq.symm)

/-- The balanced minimum `2 ‖Δu‖ ‖Δd‖` is itself gauge-invariant under `(Δu, Δd) ↦ (c • Δu, c⁻¹ • Δd)`
(direct consequence of `EditGauge.gauge_costs`). -/
theorem balanced_min_cost_gauge_invariant {c : ℝ} (hc : c ≠ 0) (Δu : U) (Δd : D) :
    2 * (‖c • Δu‖ * ‖c⁻¹ • Δd‖) = 2 * (‖Δu‖ * ‖Δd‖) := by
  rw [(EditGauge.gauge_costs c hc Δu Δd Δd).1]

/-- **Multi-Neuron Balanced-Gauge Edit-Cost Optimality:**
summing over a finite set of neurons `s`, the coupled Frobenius edit cost is bounded below by the
gauge-invariant floor `2 ∑_j ‖Δu_j‖ ‖Δd_j‖`, attained uniquely at `α*_j = √(‖Δd_j‖ / ‖Δu_j‖)`. -/
theorem mlp_balanced_gauge_edit_cost_min {J : Type*} (s : Finset J)
    (Δu : J → U) (Δd : J → D) (hact : ∀ j ∈ s, Δu j ≠ 0 ∧ Δd j ≠ 0) :
    let αstar : J → ℝ := fun j => Real.sqrt (‖Δd j‖ / ‖Δu j‖)
    (∀ j ∈ s, 0 < αstar j) ∧
    (∑ j ∈ s, gaugeEditCost (αstar j) (Δu j) (Δd j) = 2 * ∑ j ∈ s, ‖Δu j‖ * ‖Δd j‖) ∧
    (∀ α : J → ℝ, (∀ j ∈ s, 0 < α j) →
      2 * ∑ j ∈ s, ‖Δu j‖ * ‖Δd j‖ ≤ ∑ j ∈ s, gaugeEditCost (α j) (Δu j) (Δd j)) ∧
    (∀ α : J → ℝ, (∀ j ∈ s, 0 < α j) →
      (∑ j ∈ s, gaugeEditCost (α j) (Δu j) (Δd j) = 2 * ∑ j ∈ s, ‖Δu j‖ * ‖Δd j‖) →
      ∀ j ∈ s, α j = αstar j) := by
  intro αstar
  refine ⟨fun j hj => (balanced_gauge_edit_cost_min (hact j hj).1 (hact j hj).2).1,
    by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j hj =>
      (balanced_gauge_edit_cost_min (hact j hj).1 (hact j hj).2).2.2.1,
    fun α hα => by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun j hj =>
      gaugeEditCost_ge_two_mul (hα j hj).ne' (Δu j) (Δd j),
    fun α hα heq j hj => ?_⟩
  rw [Finset.mul_sum] at heq
  have hle : ∀ i ∈ s, 2 * (‖Δu i‖ * ‖Δd i‖) ≤ gaugeEditCost (α i) (Δu i) (Δd i) :=
    fun i hi => gaugeEditCost_ge_two_mul (hα i hi).ne' (Δu i) (Δd i)
  have hpt : gaugeEditCost (α j) (Δu j) (Δd j) = 2 * (‖Δu j‖ * ‖Δd j‖) := by
    by_contra hne
    linarith [Finset.sum_lt_sum hle ⟨j, hj, lt_of_le_of_ne (hle j hj) (Ne.symm hne)⟩]
  exact (balanced_gauge_edit_cost_min (hact j hj).1 (hact j hj).2).2.2.2.2 (α j) (hα j hj) hpt

end BalancedGaugeCost

end

end AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
