import Mathlib
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Unit-Sum Gate Family (`SwiGLU`, `GeGLU`, `ReGLU`)

Defines the unit-sum parity predicate `UnitSumGate ψ := ∀ z, ψ z + ψ (-z) = 1`, the induced
gated activation `gatedAct ψ z = z * ψ z`, and the odd-part factor `oddGateFactor ψ z = 2 ψ z - 1`.
Proves `UnitSumGate ψ ↔ Function.Odd (fun z => ψ z - 1 / 2)` and instantiates it for:
- **SwiGLU**: logistic `sigmoid` matching `VerificationKernel.Kernel.Decisions.EditGauge` (`EditGauge.silu`)
  with `oddGateFactor sigmoid z = Real.tanh (z / 2)`;
- **GeGLU**: odd-centered gates `oddHalfGate`, symmetric-density integrals `symIntegralCDF`,
  and the standard normal CDF `gaussianCDF` (`gelu`);
- **ReGLU**: symmetric Heaviside step `symStep` matching `max z 0` and
  `z * oddGateFactor symStep z = |z|`.
-/

namespace AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered

noncomputable section

/-! ### 1. Unit-Sum Gates (`SwiGLU`, `GeGLU`, `ReGLU`) -/

section UnitSumGates

/-- A gate function `ψ : ℝ → ℝ` satisfies the unit-sum parity law `ψ z + ψ (-z) = 1`. -/
def UnitSumGate (ψ : ℝ → ℝ) : Prop :=
  ∀ z : ℝ, ψ z + ψ (-z) = 1

/-- The gated activation `z ↦ z * ψ z` induced by a gate `ψ : ℝ → ℝ`. -/
def gatedAct (ψ : ℝ → ℝ) (z : ℝ) : ℝ :=
  z * ψ z

/-- The odd-part gate factor `2 ψ z - 1`. -/
def oddGateFactor (ψ : ℝ → ℝ) (z : ℝ) : ℝ :=
  2 * ψ z - 1

theorem unitSumGate_zero {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) : ψ 0 = 1 / 2 := by
  have h := hψ 0
  rw [neg_zero] at h
  linarith

theorem unitSumGate_neg {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (z : ℝ) : ψ (-z) = 1 - ψ z := by
  have h := hψ z
  linarith

theorem unitSumGate_sub_neg {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (z : ℝ) :
    ψ z - ψ (-z) = oddGateFactor ψ z := by
  unfold oddGateFactor
  rw [unitSumGate_neg hψ z]
  ring

/-- A gate satisfies `ψ z + ψ (-z) = 1` iff its centered shift `z ↦ ψ z - 1 / 2` is odd. -/
theorem unitSumGate_iff_odd_centered (ψ : ℝ → ℝ) :
    UnitSumGate ψ ↔ Function.Odd (fun z => ψ z - 1 / 2) := by
  constructor
  · intro hψ z
    have h := hψ z
    linarith
  · intro hodd z
    have h := hodd z
    dsimp only at h
    linarith

theorem oddGateFactor_odd {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) : Function.Odd (oddGateFactor ψ) := by
  intro z
  unfold oddGateFactor
  rw [unitSumGate_neg hψ z]
  ring

theorem oddGateFactor_zero {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) : oddGateFactor ψ 0 = 0 := by
  unfold oddGateFactor
  rw [unitSumGate_zero hψ]
  ring

/-! #### Instantiation A: SwiGLU (`sigmoid` and `EditGauge.silu`) -/

/-- The logistic sigmoid gate `σ(z) = (1 + exp (-z))⁻¹`. -/
noncomputable def sigmoid (z : ℝ) : ℝ :=
  (1 + Real.exp (-z))⁻¹

theorem unitSumGate_sigmoid : UnitSumGate sigmoid := by
  intro z
  unfold sigmoid
  rw [neg_neg, Real.exp_neg]
  have he : Real.exp z ≠ 0 := Real.exp_ne_zero z
  have h1 : 1 + Real.exp z ≠ 0 := by positivity
  have h2 : 1 + (Real.exp z)⁻¹ ≠ 0 := by positivity
  field_simp
  ring

theorem gatedAct_sigmoid_eq_silu : gatedAct sigmoid = EditGauge.silu := by
  funext z
  simp [gatedAct, sigmoid, EditGauge.silu, div_eq_mul_inv]

/-- Exact SwiGLU odd-part gate identity: `2 σ(z) - 1 = tanh (z / 2)`. -/
theorem oddGateFactor_sigmoid_eq_tanh (z : ℝ) : oddGateFactor sigmoid z = Real.tanh (z / 2) := by
  unfold oddGateFactor sigmoid
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hden1 : 1 + Real.exp (-z) ≠ 0 := by positivity
  have hden2 : Real.exp (z / 2) + Real.exp (-(z / 2)) ≠ 0 := by positivity
  have hmul : Real.exp (-z) * Real.exp (z / 2) = Real.exp (-(z / 2)) := by
    rw [← Real.exp_add]
    congr 1
    ring
  field_simp
  linear_combination -2 * hmul

/-! #### Instantiation B: GeGLU (Odd-Centered Gates, Symmetric-Density CDFs & Standard Gaussian CDF) -/

/-- Any odd-centered gate `z ↦ 1/2 + η z`. -/
def oddHalfGate (η : ℝ → ℝ) (z : ℝ) : ℝ :=
  1 / 2 + η z

theorem unitSumGate_oddHalfGate {η : ℝ → ℝ} (hodd : Function.Odd η) :
    UnitSumGate (oddHalfGate η) := by
  intro z
  unfold oddHalfGate
  rw [hodd z]
  ring

theorem oddGateFactor_oddHalfGate (η : ℝ → ℝ) (z : ℝ) :
    oddGateFactor (oddHalfGate η) z = 2 * η z := by
  unfold oddGateFactor oddHalfGate
  ring

/-- Cumulative integral `1/2 + ∫_0^z ρ(t) dt` of any density `ρ : ℝ → ℝ`. -/
noncomputable def symIntegralCDF (ρ : ℝ → ℝ) (z : ℝ) : ℝ :=
  1 / 2 + ∫ t in (0 : ℝ)..z, ρ t

/-- Every even density `ρ` induces a unit-sum cumulative gate `symIntegralCDF ρ`. -/
theorem unitSumGate_symIntegralCDF {ρ : ℝ → ℝ} (heven : Function.Even ρ) :
    UnitSumGate (symIntegralCDF ρ) := by
  intro z
  unfold symIntegralCDF
  have hint : ∫ t in (0 : ℝ)..(-z), ρ t = -(∫ t in (0 : ℝ)..z, ρ t) := by
    have hcomp : ∫ t in (0 : ℝ)..z, ρ (-t) = ∫ t in (-z)..(-(0 : ℝ)), ρ t :=
      intervalIntegral.integral_comp_neg (a := (0 : ℝ)) (b := z) ρ
    have hev : (fun t => ρ (-t)) = ρ := funext fun t => heven t
    rw [hev, neg_zero, intervalIntegral.integral_symm (0 : ℝ) (-z)] at hcomp
    linarith
  rw [hint]
  ring

/-- The standard normal density `φ(t) = (√(2π))⁻¹ exp(-t² / 2)`. -/
noncomputable def gaussianDensity (t : ℝ) : ℝ :=
  (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(t ^ 2) / 2)

theorem gaussianDensity_even : Function.Even gaussianDensity := by
  intro t
  unfold gaussianDensity
  simp only [neg_sq]

/-- The standard normal cumulative distribution function `Φ(z) = 1/2 + ∫_0^z φ(t) dt`. -/
noncomputable def gaussianCDF (z : ℝ) : ℝ :=
  symIntegralCDF gaussianDensity z

theorem unitSumGate_gaussianCDF : UnitSumGate gaussianCDF :=
  unitSumGate_symIntegralCDF gaussianDensity_even

/-- The exact GELU activation `z ↦ z * Φ(z)`. -/
noncomputable def gelu (z : ℝ) : ℝ :=
  gatedAct gaussianCDF z

/-! #### Instantiation C: ReGLU (`max z 0` via Symmetric Heaviside Step) -/

/-- Symmetric Heaviside step gate taking `1/2` at `0`, `1` on `(0, ∞)`, and `0` on `(-∞, 0)`. -/
noncomputable def symStep (z : ℝ) : ℝ :=
  if 0 < z then 1 else if z < 0 then 0 else 1 / 2

theorem unitSumGate_symStep : UnitSumGate symStep := by
  intro z
  unfold symStep
  rcases lt_trichotomy z 0 with hlt | rfl | hgt
  · have h1 : ¬ (0 < z) := not_lt.mpr (le_of_lt hlt)
    have h2 : 0 < -z := neg_pos.mpr hlt
    simp [h1, hlt, h2]
  · simp
    norm_num
  · have h1 : ¬ (0 < -z) := not_lt.mpr (le_of_lt (neg_neg_of_pos hgt))
    have h2 : -z < 0 := neg_neg_of_pos hgt
    simp [hgt, h1, h2]

theorem gatedAct_symStep_eq_relu (z : ℝ) : gatedAct symStep z = max z 0 := by
  unfold gatedAct symStep
  rcases lt_trichotomy z 0 with hlt | rfl | hgt
  · have h1 : ¬ (0 < z) := not_lt.mpr (le_of_lt hlt)
    simp [h1, hlt, max_eq_right (le_of_lt hlt)]
  · simp
  · simp [hgt, max_eq_left (le_of_lt hgt)]

theorem mul_oddGateFactor_symStep_eq_abs (z : ℝ) : z * oddGateFactor symStep z = |z| := by
  unfold oddGateFactor symStep
  rcases lt_trichotomy z 0 with hlt | rfl | hgt
  · have h1 : ¬ (0 < z) := not_lt.mpr (le_of_lt hlt)
    simp [h1, hlt, abs_of_neg hlt]
  · simp
  · simp [hgt, abs_of_pos hgt]
    ring

end UnitSumGates

end

end AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
