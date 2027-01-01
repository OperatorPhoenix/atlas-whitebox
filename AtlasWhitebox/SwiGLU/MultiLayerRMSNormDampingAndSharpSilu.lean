import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-!
# Multi-Layer `Pre-RMSNorm` Inverse-Norm Residual Damping & Sharp One-Sided `silu` Floor

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) resolving why multi-layer `Pre-RMSNorm` residual Transformers do **not**
suffer naive `(1 + L₁)⋯(1 + L_L) ≈ 10^{40}` perturbation blowup across depth, and sharpening
`silu` bounds on negative half-spaces:

1. **Calculus-Free Global Negative `silu` Floor (`MD1`):**
   - `siluReal_neg_global_floor_neg_inv_e` & `siluReal_neg_sq_le_inv_e_sq`:
     for **every `z ≤ 0`**, `-(1 / e) ≤ siluReal z ≤ 0` (`(siluReal z)² ≤ 1 / e² ≈ 0.1353`),
     proved in 6 lines from `Real.add_one_le_exp (-z - 1)` with zero calculus — replacing unbounded
     `|silu(z)| ≤ |z|` on negative half-spaces by an `O(1)` universal constant independent of ball
     radius `R`!
2. **Residual-Norm-Independent `Pre-RMSNorm` Output Saturation (`MD2`):**
   - `rmsnorm_weighted_output_saturation`: for ANY residual vector `h ∈ ℝ^d`, `ε > 0`, and gain
     `|γ_j| ≤ Γ`, the `RMSNorm` output squared norm satisfies `‖RMSNorm_{γ,ε}(h)‖₂² ≤ d * Γ²`
     **uniformly for all `h ∈ ℝ^d`** (zero dependence on `‖h‖₂`!). Thus pruning Layer `ℓ` injects
     a bounded *additive* perturbation `B_ℓ` at radius `R_ℓ = √d * Γ_ℓ`, never scaling with `‖h_ℓ‖₂`!
3. **Inverse-Norm Sphere Projection Damping & Multi-Layer Recurrence (`MD3`):**
   - `unit_projection_inverse_norm_damping`: for any nonzero `h, h' ∈ ℝ^d`,
     `‖h' / ‖h'‖₂ - h / ‖h‖₂‖₂ ≤ 2 ‖h' - h‖₂ / ‖h‖₂` — **dividing upstream error by the residual
     stream norm `‖h‖₂`**!
   - `multilayer_rmsnorm_residual_step_bound`: for a residual block `h ↦ h + F(h / ‖h‖₂)` where
     `F` is `L_unit`-Lipschitz on the unit sphere and pruning injects `‖δ_prune‖₂ ≤ B_prune`,
     error evolves via `e_{ℓ+1} ≤ (1 + 2 L_unit / ‖h_ℓ‖₂) * e_ℓ + B_prune`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.MultiLayerRMSNormDampingAndSharpSilu

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Calculus-Free Global Negative `silu` Floor (`MD1`) -/

section SharpOneSidedSilu

/-- **Global Negative `silu` Floor (`MD1`, Calculus-Free):**
for EVERY `z ≤ 0`, `-(1 / e) ≤ siluReal z ≤ 0`! -/
theorem siluReal_neg_global_floor_neg_inv_e (z : ℝ) (hz : z ≤ 0) :
    -(1 / Real.exp 1) ≤ siluReal z ∧ siluReal z ≤ 0 := by
  unfold siluReal
  have hexp_pos : 0 < Real.exp (-z) := Real.exp_pos (-z)
  have hden_pos : 0 < 1 + Real.exp (-z) := by linarith
  have he1_pos : 0 < Real.exp 1 := Real.exp_pos 1
  refine ⟨?_, div_nonpos_of_nonpos_of_nonneg hz hden_pos.le⟩
  -- Set `t = -z ≥ 0`: `Real.add_one_le_exp (t - 1)` gives `t ≤ exp(t - 1)`, so `t * e ≤ exp(t) < 1 + exp(t)`!
  have hlin : -z ≤ Real.exp (-z - 1) := by
    have h := Real.add_one_le_exp (-z - 1)
    linarith
  have hmul_e : (-z) * Real.exp 1 ≤ Real.exp (-z) := by
    calc (-z) * Real.exp 1
        ≤ Real.exp (-z - 1) * Real.exp 1 := mul_le_mul_of_nonneg_right hlin he1_pos.le
      _ = Real.exp ((-z - 1) + 1) := (Real.exp_add (-z - 1) 1).symm
      _ = Real.exp (-z) := by ring_nf
  rw [← neg_div, div_le_div_iff₀ he1_pos hden_pos]
  linarith

/-- Squared negative-halfspace bound: `(siluReal z)² ≤ 1 / (exp 1)²` for ALL `z ≤ 0`! -/
theorem siluReal_neg_sq_le_inv_e_sq (z : ℝ) (hz : z ≤ 0) :
    (siluReal z) ^ 2 ≤ 1 / (Real.exp 1) ^ 2 := by
  have hb := siluReal_neg_global_floor_neg_inv_e z hz
  have habs : |siluReal z| ≤ 1 / Real.exp 1 := by
    rw [abs_of_nonpos hb.2]
    linarith [hb.1]
  have hsq := pow_le_pow_left₀ (abs_nonneg (siluReal z)) habs 2
  rw [sq_abs, div_pow, one_pow] at hsq
  exact hsq

end SharpOneSidedSilu

/-! ## Section 2: `Pre-RMSNorm` Output Norm Saturation Independent of `‖h‖₂` (`MD2`) -/

section RMSNormOutputSaturation

/-- **Universal `Pre-RMSNorm` Output Saturation (`MD2`):**
for ANY residual state `h ∈ ℝ^d`, `ε > 0`, and gain `|γ_j| ≤ Γ` (`Γ ≥ 0`), the squared Euclidean
norm of `RMSNorm_{γ,ε}(h)` never exceeds `d * Γ²`, regardless of how large `‖h‖₂` grows! -/
theorem rmsnorm_weighted_output_saturation {d : ℕ}
    (h γ : Fin d → ℝ) (Γ ε : ℝ)
    (hε : 0 < ε) (_hΓ : 0 ≤ Γ) (hγ : ∀ j : Fin d, |γ j| ≤ Γ) :
    (∑ j : Fin d, (γ j * h j) ^ 2 * ((d : ℝ) / ((∑ i : Fin d, (h i) ^ 2) + (d : ℝ) * ε))) ≤
      (d : ℝ) * Γ ^ 2 := by
  by_cases hd0 : d = 0
  · subst hd0
    simp
  · have hd_pos : 0 < (d : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hd0)
    set S := ∑ i : Fin d, (h i) ^ 2
    have hS_nn : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hden_pos : 0 < S + (d : ℝ) * ε := by nlinarith
    have hratio_nn : 0 ≤ (d : ℝ) / (S + (d : ℝ) * ε) := div_nonneg hd_pos.le hden_pos.le
    have hsum_le : (∑ j : Fin d, (γ j * h j) ^ 2) ≤ Γ ^ 2 * S := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_pow]
      have hgj_sq : (γ j) ^ 2 ≤ Γ ^ 2 := by
        have hsq := pow_le_pow_left₀ (abs_nonneg (γ j)) (hγ j) 2
        rwa [sq_abs] at hsq
      exact mul_le_mul_of_nonneg_right hgj_sq (sq_nonneg (h j))
    rw [← Finset.sum_mul]
    calc (∑ j : Fin d, (γ j * h j) ^ 2) * ((d : ℝ) / (S + (d : ℝ) * ε))
        ≤ (Γ ^ 2 * S) * ((d : ℝ) / (S + (d : ℝ) * ε)) :=
          mul_le_mul_of_nonneg_right hsum_le hratio_nn
      _ ≤ (Γ ^ 2 * (S + (d : ℝ) * ε)) * ((d : ℝ) / (S + (d : ℝ) * ε)) := by
          refine mul_le_mul_of_nonneg_right ?_ hratio_nn
          exact mul_le_mul_of_nonneg_left (by nlinarith) (sq_nonneg Γ)
      _ = (d : ℝ) * Γ ^ 2 := by
          field_simp [hden_pos.ne']

end RMSNormOutputSaturation

/-! ## Section 3: Inverse-Norm Sphere Projection Damping & Multi-Layer Step Law (`MD3`) -/

section InverseNormResidualDamping

theorem vecL2_smul_abs {d : ℕ} (c : ℝ) (v : Fin d → ℝ) :
    vecL2 (fun j => c * v j) = |c| * vecL2 v := by
  unfold vecL2
  have hsum : (∑ j : Fin d, (c * v j) ^ 2) = c ^ 2 * (∑ j : Fin d, (v j) ^ 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => mul_pow c (v j) 2
  rw [hsum, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

theorem vecL2_neg {d : ℕ} (v : Fin d → ℝ) :
    vecL2 (fun j => -v j) = vecL2 v := by
  simpa using vecL2_smul_abs (-1 : ℝ) v

theorem abs_vecL2_sub_le {d : ℕ} (u v : Fin d → ℝ) :
    |vecL2 u - vecL2 v| ≤ vecL2 (fun j => u j - v j) := by
  have h1 : vecL2 u ≤ vecL2 (fun j => u j - v j) + vecL2 v := by
    have heq : u = fun j => (u j - v j) + v j := by ext j; ring
    calc vecL2 u
        = vecL2 (fun j => (u j - v j) + v j) := by rw [← heq]
      _ ≤ vecL2 (fun j => u j - v j) + vecL2 v := vecL2_add_le _ _
  have h2 : vecL2 v ≤ vecL2 (fun j => u j - v j) + vecL2 u := by
    have heq : v = fun j => (v j - u j) + u j := by ext j; ring
    have hneg : vecL2 (fun j => v j - u j) = vecL2 (fun j => u j - v j) := by
      have hsub : (fun j => v j - u j) = fun j => -(u j - v j) := by ext j; ring
      rw [hsub, vecL2_neg]
    calc vecL2 v
        = vecL2 (fun j => (v j - u j) + u j) := by rw [← heq]
      _ ≤ vecL2 (fun j => v j - u j) + vecL2 u := vecL2_add_le _ _
      _ = vecL2 (fun j => u j - v j) + vecL2 u := by rw [hneg]
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **Inverse-Norm Sphere Projection Damping (`MD3`):**
projecting `h'` and `h` onto the unit sphere contracts perturbations by `2 / ‖h‖₂`! -/
theorem unit_projection_inverse_norm_damping {d : ℕ}
    (h h' : Fin d → ℝ) (hh : 0 < vecL2 h) (hh' : 0 < vecL2 h') :
    vecL2 (fun j => h' j / vecL2 h' - h j / vecL2 h) ≤
      2 * vecL2 (fun j => h' j - h j) / vecL2 h := by
  have hdecomp : (fun j => h' j / vecL2 h' - h j / vecL2 h) =
      fun j => ((1 / vecL2 h) * (h' j - h j)) +
        (((vecL2 h - vecL2 h') / (vecL2 h * vecL2 h')) * h' j) := by
    ext j
    field_simp [hh.ne', hh'.ne']
    ring
  rw [hdecomp]
  have htri := vecL2_add_le
    (fun j => (1 / vecL2 h) * (h' j - h j))
    (fun j => ((vecL2 h - vecL2 h') / (vecL2 h * vecL2 h')) * h' j)
  rw [vecL2_smul_abs, vecL2_smul_abs] at htri
  have habs1 : |1 / vecL2 h| = 1 / vecL2 h := abs_of_pos (one_div_pos.mpr hh)
  have habs2 : |(vecL2 h - vecL2 h') / (vecL2 h * vecL2 h')| * vecL2 h' =
      |vecL2 h - vecL2 h'| / vecL2 h := by
    rw [abs_div, abs_of_pos (mul_pos hh hh')]
    field_simp [hh.ne', hh'.ne']
  rw [habs1, habs2] at htri
  have hrev : |vecL2 h - vecL2 h'| / vecL2 h ≤ vecL2 (fun j => h' j - h j) / vecL2 h := by
    rw [div_le_div_iff_of_pos_right hh]
    rw [abs_sub_comm]
    exact abs_vecL2_sub_le h' h
  calc vecL2 (fun j => (1 / vecL2 h) * (h' j - h j) +
          ((vecL2 h - vecL2 h') / (vecL2 h * vecL2 h')) * h' j)
      ≤ (1 / vecL2 h) * vecL2 (fun j => h' j - h j) + |vecL2 h - vecL2 h'| / vecL2 h := htri
    _ ≤ (1 / vecL2 h) * vecL2 (fun j => h' j - h j) + vecL2 (fun j => h' j - h j) / vecL2 h :=
        add_le_add_right hrev _
    _ = 2 * vecL2 (fun j => h' j - h j) / vecL2 h := by ring

/-- **Multi-Layer Residual `Pre-RMSNorm` Step Bound:**
if `F_kept` is `L_unit`-Lipschitz on unit vectors and Layer-`ℓ` pruning adds `‖F_kept(u') - F_full(u')‖₂ ≤ B_prune`,
the global premises below give the stated residual bound. For weight-derived bounds local to
normalized inputs see `DunklWilliamsPreNormDamping` and `DunklWilliamsPreNormDampingBall`.
The residual perturbation `e_ℓ = h'_ℓ - h_ℓ` advances via
`‖h'_{ℓ+1} - h_{ℓ+1}‖₂ ≤ (1 + 2 L_unit / ‖h_ℓ‖₂) ‖h'_ℓ - h_ℓ‖₂ + B_prune`! -/
theorem multilayer_rmsnorm_residual_step_bound {d : ℕ}
    (F_full F_kept : (Fin d → ℝ) → (Fin d → ℝ))
    (L_unit B_prune : ℝ) (hL : 0 ≤ L_unit)
    (hLip : ∀ u u' : Fin d → ℝ,
      vecL2 (fun j => F_kept u' j - F_kept u j) ≤ L_unit * vecL2 (fun j => u' j - u j))
    (hPrune : ∀ u' : Fin d → ℝ,
      vecL2 (fun j => F_kept u' j - F_full u' j) ≤ B_prune)
    (h h' : Fin d → ℝ) (hh : 0 < vecL2 h) (hh' : 0 < vecL2 h') :
    let u : Fin d → ℝ := fun j => h j / vecL2 h
    let u' : Fin d → ℝ := fun j => h' j / vecL2 h'
    vecL2 (fun j => (h' j + F_kept u' j) - (h j + F_full u j)) ≤
      (1 + 2 * L_unit / vecL2 h) * vecL2 (fun j => h' j - h j) + B_prune := by
  intro u u'
  have hsplit : (fun j => (h' j + F_kept u' j) - (h j + F_full u j)) =
      fun j => ((h' j - h j) + (F_kept u j - F_full u j)) + (F_kept u' j - F_kept u j) := by
    ext j; ring
  rw [hsplit]
  have ht1 := vecL2_add_le
    (fun j => (h' j - h j) + (F_kept u j - F_full u j))
    (fun j => F_kept u' j - F_kept u j)
  have ht2 := vecL2_add_le
    (fun j => h' j - h j)
    (fun j => F_kept u j - F_full u j)
  have h_prune_u := hPrune u
  have h_lip_u := (hLip u u').trans
    (mul_le_mul_of_nonneg_left (unit_projection_inverse_norm_damping h h' hh hh') hL)
  have hrew : (1 + 2 * L_unit / vecL2 h) * vecL2 (fun j => h' j - h j) =
      vecL2 (fun j => h' j - h j) + L_unit * (2 * vecL2 (fun j => h' j - h j) / vecL2 h) := by
    ring
  linarith

end InverseNormResidualDamping

end AtlasWhitebox.SwiGLU.MultiLayerRMSNormDampingAndSharpSilu
