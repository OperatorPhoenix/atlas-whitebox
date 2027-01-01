import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear.UnitSumGates

/-!
# Even-Bilinear Parity Collapse and Matrix-Coordinate Forms for Bias-Free GLU Blocks

Establishes that for any bias-free unit-sum GLU block (`UnitSumGate ψ`), the antipodal sum
`GLU(x) + GLU(-x)` collapses identically to the homogeneous degree-2 Pearce bilinear map
`bilinearMLP` (and `bilinearMatrix` in matrix coordinates), while `GLU(x) - GLU(-x)` equals the
odd-part map `gluOddMLP`. Also proves antipodal polarization of `symBilinearTensor`, antipodal-twin
cancellation, and concrete instantiations for SwiGLU, GeGLU, and ReGLU.
-/

namespace AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered

noncomputable section

/-! ### 2. Even-Bilinear Parity Collapse & Odd-Part Decomposition -/

section ParityCollapse

variable {J U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- A single pure Pearce bilinear neuron `x ↦ (⟨w, x⟩ * ⟨u, x⟩) • d`. -/
def bilinearUnit (w u : U) (d : D) (x : U) : D :=
  (inner ℝ w x * inner ℝ u x) • d

/-- A pure bilinear neuron is `EditGauge.gluWrite` with the identity gate activation `id`. -/
theorem bilinearUnit_eq_gluWrite_id (w u : U) (d : D) (x : U) :
    bilinearUnit w u d x = EditGauge.gluWrite id w u d x := rfl

/-- Multi-neuron gated linear unit MLP over a finite index set `s`. -/
def gluMLP (s : Finset J) (act : ℝ → ℝ) (w u : J → U) (d : J → D) (x : U) : D :=
  ∑ j ∈ s, EditGauge.gluWrite act (w j) (u j) (d j) x

/-- Multi-neuron pure Pearce bilinear MLP over a finite index set `s`. -/
def bilinearMLP (s : Finset J) (w u : J → U) (d : J → D) (x : U) : D :=
  ∑ j ∈ s, bilinearUnit (w j) (u j) (d j) x

/-- Exact odd-part write of a single unit-sum GLU neuron. -/
def gluOddWrite (ψ : ℝ → ℝ) (w u : U) (d : D) (x : U) : D :=
  ((inner ℝ w x * inner ℝ u x) * oddGateFactor ψ (inner ℝ w x)) • d

/-- Exact odd-part write of a multi-neuron unit-sum GLU MLP. -/
def gluOddMLP (s : Finset J) (ψ : ℝ → ℝ) (w u : J → U) (d : J → D) (x : U) : D :=
  ∑ j ∈ s, gluOddWrite ψ (w j) (u j) (d j) x

/-- The symmetric bilinear tensor `(x, y) ↦ ∑_j ((⟨w_j, x⟩⟨u_j, y⟩ + ⟨w_j, y⟩⟨u_j, x⟩) / 2) • d_j`
associated to a GLU / Pearce bilinear MLP. -/
def symBilinearTensor (s : Finset J) (w u : J → U) (d : J → D) (x y : U) : D :=
  ∑ j ∈ s, (((inner ℝ (w j) x * inner ℝ (u j) y) +
    (inner ℝ (w j) y * inner ℝ (u j) x)) / 2) • d j

/-- **Single-unit even-bilinear parity collapse:** for any unit-sum gate `ψ`,
`gluWrite(x) + gluWrite(-x) = (⟨w, x⟩ * ⟨u, x⟩) • d`. -/
theorem gluWrite_even_eq_bilinear {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w u : U) (d : D) (x : U) :
    EditGauge.gluWrite (gatedAct ψ) w u d x + EditGauge.gluWrite (gatedAct ψ) w u d (-x) =
      bilinearUnit w u d x := by
  unfold EditGauge.gluWrite gatedAct bilinearUnit
  rw [inner_neg_right, inner_neg_right, ← add_smul]
  congr 1
  linear_combination (inner ℝ w x * inner ℝ u x) * hψ (inner ℝ w x)

/-- **Even-bilinear parity collapse (`glu_even_eq_bilinear`):** for any gate `ψ`
satisfying `∀ z, ψ z + ψ (-z) = 1`, the symmetric part of a bias-free GLU block collapses
identically to the Pearce bilinear map `∑_j (⟨w_j, x⟩ * ⟨u_j, x⟩) • d_j`. -/
theorem glu_even_eq_bilinear (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (gatedAct ψ) w u d x + gluMLP s (gatedAct ψ) w u d (-x) =
      bilinearMLP s w u d x := by
  unfold gluMLP bilinearMLP
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => gluWrite_even_eq_bilinear hψ (w j) (u j) (d j) x

/-- **Single-unit odd-part identity:** for any unit-sum gate `ψ`,
`gluWrite(x) - gluWrite(-x) = (⟨w, x⟩ * ⟨u, x⟩ * (2 ψ(⟨w, x⟩) - 1)) • d`. -/
theorem gluWrite_odd_eq {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w u : U) (d : D) (x : U) :
    EditGauge.gluWrite (gatedAct ψ) w u d x - EditGauge.gluWrite (gatedAct ψ) w u d (-x) =
      gluOddWrite ψ w u d x := by
  unfold EditGauge.gluWrite gatedAct gluOddWrite
  rw [inner_neg_right, inner_neg_right, ← sub_smul]
  congr 1
  linear_combination (inner ℝ w x * inner ℝ u x) * unitSumGate_sub_neg hψ (inner ℝ w x)

/-- **Multi-neuron odd-part identity:** for any unit-sum gate `ψ`,
`GLU(x) - GLU(-x) = ∑_j (⟨w_j, x⟩ * ⟨u_j, x⟩ * (2 ψ(⟨w_j, x⟩) - 1)) • d_j`. -/
theorem glu_odd_eq (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (gatedAct ψ) w u d x - gluMLP s (gatedAct ψ) w u d (-x) =
      gluOddMLP s ψ w u d x := by
  unfold gluMLP gluOddMLP
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => gluWrite_odd_eq hψ (w j) (u j) (d j) x

/-- **Exact even-odd decomposition of every unit-sum GLU block:**
`GLU(x) = (1/2) • bilinearMLP(x) + (1/2) • gluOddMLP(x)`. -/
theorem glu_even_odd_decomposition (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (gatedAct ψ) w u d x =
      (1 / 2 : ℝ) • bilinearMLP s w u d x + (1 / 2 : ℝ) • gluOddMLP s ψ w u d x := by
  rw [← glu_even_eq_bilinear s hψ w u d x, ← glu_odd_eq s hψ w u d x, ← smul_add]
  have hsum :
      (gluMLP s (gatedAct ψ) w u d x + gluMLP s (gatedAct ψ) w u d (-x)) +
        (gluMLP s (gatedAct ψ) w u d x - gluMLP s (gatedAct ψ) w u d (-x)) =
      (2 : ℝ) • gluMLP s (gatedAct ψ) w u d x := by
    rw [two_smul]
    abel
  rw [hsum, smul_smul]
  norm_num

/-! #### Concrete Architecture Instantiations: SwiGLU, GeGLU, ReGLU -/

/-- **SwiGLU Even-Bilinear Collapse:** `SwiGLU(x) + SwiGLU(-x) = bilinearMLP(x)`. -/
theorem swiglu_even_eq_bilinear (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    (∑ j ∈ s, EditGauge.swigluWrite (w j) (u j) (d j) x) +
      (∑ j ∈ s, EditGauge.swigluWrite (w j) (u j) (d j) (-x)) =
      bilinearMLP s w u d x := by
  have h := glu_even_eq_bilinear s unitSumGate_sigmoid w u d x
  simpa only [gluMLP, gatedAct_sigmoid_eq_silu, EditGauge.swigluWrite] using h

/-- **SwiGLU Odd-Part `tanh(z / 2)` Identity:**
`SwiGLU(x) - SwiGLU(-x) = ∑_j ((⟨w_j, x⟩ * ⟨u_j, x⟩) * tanh(⟨w_j, x⟩ / 2)) • d_j`. -/
theorem swiglu_odd_eq_tanh (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    (∑ j ∈ s, EditGauge.swigluWrite (w j) (u j) (d j) x) -
      (∑ j ∈ s, EditGauge.swigluWrite (w j) (u j) (d j) (-x)) =
      ∑ j ∈ s, ((inner ℝ (w j) x * inner ℝ (u j) x) * Real.tanh (inner ℝ (w j) x / 2)) • d j := by
  have h := glu_odd_eq s unitSumGate_sigmoid w u d x
  simp only [gluMLP, gluOddMLP, gluOddWrite, gatedAct_sigmoid_eq_silu,
    oddGateFactor_sigmoid_eq_tanh] at h
  exact h

/-- **GeGLU Even-Bilinear Collapse (Exact Gaussian CDF):**
`GeGLU(x) + GeGLU(-x) = bilinearMLP(x)`. -/
theorem geglu_even_eq_bilinear (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    gluMLP s gelu w u d x + gluMLP s gelu w u d (-x) = bilinearMLP s w u d x :=
  glu_even_eq_bilinear s unitSumGate_gaussianCDF w u d x

/-- **Odd-Centered Gate Even-Bilinear Collapse:** for any odd `η`,
the gate `ψ z = 1/2 + η z` satisfies `GLU(x) + GLU(-x) = bilinearMLP(x)`. -/
theorem oddHalfGate_even_eq_bilinear (s : Finset J) {η : ℝ → ℝ} (hodd : Function.Odd η)
    (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (gatedAct (oddHalfGate η)) w u d x +
      gluMLP s (gatedAct (oddHalfGate η)) w u d (-x) =
      bilinearMLP s w u d x :=
  glu_even_eq_bilinear s (unitSumGate_oddHalfGate hodd) w u d x

/-- **ReGLU Even-Bilinear Collapse:** for `act z = max z 0`,
`ReGLU(x) + ReGLU(-x) = bilinearMLP(x)`. -/
theorem reglu_even_eq_bilinear (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (fun z => max z 0) w u d x + gluMLP s (fun z => max z 0) w u d (-x) =
      bilinearMLP s w u d x := by
  have hact : gatedAct symStep = fun z => max z 0 := funext gatedAct_symStep_eq_relu
  simpa only [hact] using glu_even_eq_bilinear s unitSumGate_symStep w u d x

/-- **ReGLU Odd-Part Identity:**
`ReGLU(x) - ReGLU(-x) = ∑_j (|⟨w_j, x⟩| * ⟨u_j, x⟩) • d_j`. -/
theorem reglu_odd_eq_abs (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    gluMLP s (fun z => max z 0) w u d x - gluMLP s (fun z => max z 0) w u d (-x) =
      ∑ j ∈ s, (|inner ℝ (w j) x| * inner ℝ (u j) x) • d j := by
  have hact : gatedAct symStep = fun z => max z 0 := funext gatedAct_symStep_eq_relu
  have h := glu_odd_eq s unitSumGate_symStep w u d x
  rw [hact] at h
  rw [h]
  unfold gluOddMLP gluOddWrite
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  have habs := mul_oddGateFactor_symStep_eq_abs (inner ℝ (w j) x)
  calc
    inner ℝ (w j) x * inner ℝ (u j) x * oddGateFactor symStep (inner ℝ (w j) x)
      = (inner ℝ (w j) x * oddGateFactor symStep (inner ℝ (w j) x)) * inner ℝ (u j) x := by ring
    _ = |inner ℝ (w j) x| * inner ℝ (u j) x := by rw [habs]

/-! #### Pure Quadratic / Pearce Bilinear Tensor Properties & Antipodal Polarization -/

theorem bilinearMLP_zero (s : Finset J) (w u : J → U) (d : J → D) :
    bilinearMLP s w u d 0 = 0 := by
  simp [bilinearMLP, bilinearUnit]

/-- `bilinearMLP` is strictly homogeneous of degree 2 (no linear bias term). -/
theorem bilinearMLP_smul (s : Finset J) (w u : J → U) (d : J → D) (t : ℝ) (x : U) :
    bilinearMLP s w u d (t • x) = (t ^ 2) • bilinearMLP s w u d x := by
  unfold bilinearMLP bilinearUnit
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right, smul_smul]
  congr 1
  ring

theorem bilinearMLP_even (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    bilinearMLP s w u d (-x) = bilinearMLP s w u d x := by
  have h := bilinearMLP_smul s w u d (-1) x
  simpa using h

theorem gluOddMLP_odd (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u : J → U) (d : J → D) (x : U) :
    gluOddMLP s ψ w u d (-x) = -gluOddMLP s ψ w u d x := by
  unfold gluOddMLP gluOddWrite
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [inner_neg_right, inner_neg_right, oddGateFactor_odd hψ, ← neg_smul]
  congr 1
  ring

theorem symBilinearTensor_symm (s : Finset J) (w u : J → U) (d : J → D) (x y : U) :
    symBilinearTensor s w u d x y = symBilinearTensor s w u d y x := by
  unfold symBilinearTensor
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  ring

theorem symBilinearTensor_diag (s : Finset J) (w u : J → U) (d : J → D) (x : U) :
    symBilinearTensor s w u d x x = bilinearMLP s w u d x := by
  unfold symBilinearTensor bilinearMLP bilinearUnit
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  ring

theorem symBilinearTensor_add_left (s : Finset J) (w u : J → U) (d : J → D) (x₁ x₂ y : U) :
    symBilinearTensor s w u d (x₁ + x₂) y =
      symBilinearTensor s w u d x₁ y + symBilinearTensor s w u d x₂ y := by
  unfold symBilinearTensor
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [inner_add_right, inner_add_right, ← add_smul]
  congr 1
  ring

theorem symBilinearTensor_smul_left (s : Finset J) (w u : J → U) (d : J → D) (t : ℝ) (x y : U) :
    symBilinearTensor s w u d (t • x) y = t • symBilinearTensor s w u d x y := by
  unfold symBilinearTensor
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_right, real_inner_smul_right, smul_smul]
  congr 1
  ring

/-- **Exact Antipodal Polarization:** the full symmetric Pearce bilinear tensor `B(x, y)` of any
unit-sum GLU block is recovered identically from paired antipodal queries `(±(x + y), ±x, ±y)`. -/
theorem symBilinearTensor_antipodal_polarization (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u : J → U) (d : J → D) (x y : U) :
    (2 : ℝ) • symBilinearTensor s w u d x y =
      (gluMLP s (gatedAct ψ) w u d (x + y) + gluMLP s (gatedAct ψ) w u d (-(x + y))) -
        (gluMLP s (gatedAct ψ) w u d x + gluMLP s (gatedAct ψ) w u d (-x)) -
        (gluMLP s (gatedAct ψ) w u d y + gluMLP s (gatedAct ψ) w u d (-y)) := by
  rw [glu_even_eq_bilinear s hψ, glu_even_eq_bilinear s hψ, glu_even_eq_bilinear s hψ]
  unfold symBilinearTensor bilinearMLP bilinearUnit
  rw [Finset.smul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [inner_add_right, inner_add_right, smul_smul, ← sub_smul, ← sub_smul]
  congr 1
  ring

/-- **Antipodal-Twin Exact Bilinear Realization:** pairing a unit-sum GLU neuron `(w, u, d)` with
its antipodal twin `(-w, -u, d)` cancels the odd part identically and implements an exact Pearce
bilinear neuron inside an unmodified SwiGLU / GeGLU / ReGLU architecture. -/
theorem antipodal_twin_eq_bilinear {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w u : U) (d : D) (x : U) :
    EditGauge.gluWrite (gatedAct ψ) w u d x + EditGauge.gluWrite (gatedAct ψ) (-w) (-u) d x =
      bilinearUnit w u d x := by
  have htwin :
      EditGauge.gluWrite (gatedAct ψ) (-w) (-u) d x =
        EditGauge.gluWrite (gatedAct ψ) w u d (-x) := by
    unfold EditGauge.gluWrite
    rw [inner_neg_left, inner_neg_left, inner_neg_right, inner_neg_right]
  rw [htwin]
  exact gluWrite_even_eq_bilinear hψ w u d x

end ParityCollapse

/-! #### Matrix-Coordinate Form (`W_d ((W_g x) ⊙ (W_u x))`) -/

section MatrixForm

/-- Bias-free matrix GLU block `x ↦ W_d ((W_g x) ⊙ ψ(W_g x) ⊙ (W_u x))`. -/
def gluMatrix {m n p : ℕ} (ψ : ℝ → ℝ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) : Fin p → ℝ :=
  Wd.mulVec fun i => gatedAct ψ (Wg.mulVec x i) * Wu.mulVec x i

/-- Bias-free matrix Pearce bilinear block `x ↦ W_d ((W_g x) ⊙ (W_u x))`. -/
def bilinearMatrix {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) : Fin p → ℝ :=
  Wd.mulVec (Wg.mulVec x * Wu.mulVec x)

/-- **Matrix-form even-bilinear collapse:**
`GLU(x) + GLU(-x) = W_d ((W_g x) ⊙ (W_u x))` for every `UnitSumGate ψ`. -/
theorem gluMatrix_even_eq_bilinear {m n p : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) :
    gluMatrix ψ Wg Wu Wd x + gluMatrix ψ Wg Wu Wd (-x) = bilinearMatrix Wg Wu Wd x := by
  unfold gluMatrix bilinearMatrix
  rw [← Matrix.mulVec_add]
  congr 1; funext i
  simp only [Pi.add_apply, Pi.mul_apply, Matrix.mulVec_neg, Pi.neg_apply, gatedAct]
  linear_combination (Wg.mulVec x i * Wu.mulVec x i) * hψ (Wg.mulVec x i)

/-- **Matrix-form Exact Odd-Part Identity:**
`GLU(x) - GLU(-x) = W_d ((W_g x) ⊙ (W_u x) ⊙ (2 ψ(W_g x) - 1))`. -/
theorem gluMatrix_odd_eq {m n p : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) :
    gluMatrix ψ Wg Wu Wd x - gluMatrix ψ Wg Wu Wd (-x) =
      Wd.mulVec fun i =>
        (Wg.mulVec x i * Wu.mulVec x i) * oddGateFactor ψ (Wg.mulVec x i) := by
  unfold gluMatrix
  rw [← Matrix.mulVec_sub]
  congr 1; funext i
  simp only [Pi.sub_apply, Matrix.mulVec_neg, Pi.neg_apply, gatedAct]
  linear_combination (Wg.mulVec x i * Wu.mulVec x i) * unitSumGate_sub_neg hψ (Wg.mulVec x i)

theorem swigluMatrix_even_eq_bilinear {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) :
    gluMatrix sigmoid Wg Wu Wd x + gluMatrix sigmoid Wg Wu Wd (-x) =
      bilinearMatrix Wg Wu Wd x :=
  gluMatrix_even_eq_bilinear unitSumGate_sigmoid Wg Wu Wd x

theorem swigluMatrix_odd_eq_tanh {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (x : Fin n → ℝ) :
    gluMatrix sigmoid Wg Wu Wd x - gluMatrix sigmoid Wg Wu Wd (-x) =
      Wd.mulVec fun i =>
        (Wg.mulVec x i * Wu.mulVec x i) * Real.tanh (Wg.mulVec x i / 2) := by
  simpa only [oddGateFactor_sigmoid_eq_tanh] using
    gluMatrix_odd_eq unitSumGate_sigmoid Wg Wu Wd x

end MatrixForm

end

end AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
