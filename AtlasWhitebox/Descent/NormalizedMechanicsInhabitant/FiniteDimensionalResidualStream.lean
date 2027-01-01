import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.FullWriteSystem
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.AxisOnlySystem
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.Slice2DSystem

/-!
# Normalized mechanics inhabitant: concrete `EuclideanSpace ℝ (Fin d)` instantiation

Explicit perpendicular unit witness construction (`exists_unit_orthogonal`) and end-to-end
instantiation of `1-D` sufficiency failure, `2-D` slice crystal equivalence, and `d-D`
full-write crystal equivalence on `EuclideanSpace ℝ (Fin d)` for every `d ≥ 2`.
-/

namespace AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant

noncomputable section

/-! ## Concrete Finite-Dimensional Instantiation on `EuclideanSpace ℝ (Fin d)` (`d ≥ 2`) -/

section FiniteDimensionalResidualStream

/-- Explicit perpendicular unit witness in `EuclideanSpace ℝ (Fin d)` for any `d ≥ 2` and any
vector `e` (without needing `‖e‖ = 1`). -/
theorem exists_unit_orthogonal {d : ℕ} (hd : 2 ≤ d) (e : EuclideanSpace ℝ (Fin d)) :
    ∃ v : EuclideanSpace ℝ (Fin d), ‖v‖ = 1 ∧ inner ℝ e v = 0 := by
  let i0 : Fin d := ⟨0, by omega⟩
  let i1 : Fin d := ⟨1, by omega⟩
  have hne01 : i0 ≠ i1 := by
    intro h
    have := congrArg Fin.val h
    norm_num [i0, i1] at this
  by_cases h0 : e i0 = 0
  · refine ⟨EuclideanSpace.single i0 1, ?_, ?_⟩
    · simp
    · rw [EuclideanSpace.inner_single_right]
      simp [h0]
  · let w : EuclideanSpace ℝ (Fin d) :=
      e i1 • EuclideanSpace.single i0 1 - e i0 • EuclideanSpace.single i1 1
    have horth : inner ℝ e w = 0 := by
      dsimp [w]
      rw [inner_sub_right, real_inner_smul_right, real_inner_smul_right,
        EuclideanSpace.inner_single_right, EuclideanSpace.inner_single_right]
      simp
      ring
    have hw_ne : w ≠ 0 := by
      intro hw0
      have hinner0 : inner ℝ (EuclideanSpace.single i1 (1 : ℝ)) w = 0 := by
        rw [hw0, inner_zero_right]
      dsimp [w] at hinner0
      rw [inner_sub_right, real_inner_smul_right, real_inner_smul_right,
        EuclideanSpace.inner_single_right, EuclideanSpace.inner_single_right] at hinner0
      simp [hne01] at hinner0
      exact h0 hinner0
    have hnorm_pos : 0 < ‖w‖ := norm_pos_iff.mpr hw_ne
    refine ⟨‖w‖⁻¹ • w, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm_pos),
        inv_mul_cancel₀ (ne_of_gt hnorm_pos)]
    · rw [real_inner_smul_right, horth, mul_zero]

/-- Any nonzero readout vector `u : EuclideanSpace ℝ (Fin d)` induces a unit direction
`e = ‖u‖⁻¹ • u` and positive gain `A = ‖u‖` matching `b + ⟪u, x⟫ / √(eps + ‖x‖² / D)`. -/
theorem normalizedRead_of_nonzero_vector {d : ℕ} (D eps b : ℝ)
    (u x : EuclideanSpace ℝ (Fin d)) (hu : u ≠ 0) :
    NormalizedReadBall.read D eps ‖u‖ b (‖u‖⁻¹ • u) x =
      b + inner ℝ u x / Real.sqrt (eps + ‖x‖ ^ 2 / D) := by
  have hnorm_ne : ‖u‖ ≠ 0 := norm_ne_zero_iff.mpr hu
  unfold NormalizedReadBall.read
  rw [real_inner_smul_left, ← mul_assoc, mul_inv_cancel₀ hnorm_ne, one_mul]

/-- **End-to-End `d ≥ 2` 1-D Sufficiency Failure Witness:**
For ANY dimension `d ≥ 2` and ANY nonzero readout vector `u : EuclideanSpace ℝ (Fin d)`, there
exist two concrete residual states `x = 0` and `y = v` (with `‖v‖ = 1`, `⟪u, v⟫ = 0`) sharing the
exact same linear readout `⟪u, x⟫ = ⟪u, y⟫ = 0` and distinct squared norms `0 ≠ 1`, which are
separated in `normalizedReadSystem`, `axisOnlySystem`, AND `sliceNormalizedSystem`. -/
theorem euclidean_1D_sufficiency_failure {d : ℕ} (hd : 2 ≤ d)
    (D eps b c : ℝ) (u : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hu : u ≠ 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < ‖u‖ * Real.sqrt D) :
    let e := ‖u‖⁻¹ • u
    ∃ x y : EuclideanSpace ℝ (Fin d),
      inner ℝ u x = inner ℝ u y ∧
      ‖x‖ ^ 2 ≠ ‖y‖ ^ 2 ∧
      ¬ FutureEquivalent (normalizedReadSystem D eps ‖u‖ b c e) () x y ∧
      ¬ FutureEquivalent (axisOnlySystem D eps ‖u‖ b c e) () x y ∧
      ¬ FutureEquivalent (sliceNormalizedSystem D eps ‖u‖ b c e) () x y := by
  intro e
  have hnorm_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
  have he : ‖e‖ = 1 := by
    dsimp [e]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm_pos),
      inv_mul_cancel₀ (ne_of_gt hnorm_pos)]
  obtain ⟨v, hv_norm, hv_orth⟩ := exists_unit_orthogonal hd e
  have hv_orth_u : inner ℝ u v = 0 := by
    have h := hv_orth
    dsimp [e] at h
    rw [real_inner_smul_left] at h
    exact (mul_eq_zero.mp h).resolve_left (inv_ne_zero (ne_of_gt hnorm_pos))
  refine ⟨0, v, ?_, ?_, ?_, ?_, ?_⟩
  · rw [inner_zero_right, hv_orth_u]
  · rw [norm_zero, hv_norm]; norm_num
  · exact active_fullWrite_1D_sufficiency_failure D eps ‖u‖ b c e 0 v
      hD heps hnorm_pos he hgap hact (by rw [norm_zero, hv_norm]; norm_num)
  · exact axisOnly_1D_sufficiency_failure D eps ‖u‖ b c e 0 v
      hD heps hnorm_pos he hgap hact (by rw [inner_zero_right, hv_orth])
      (by rw [norm_zero, hv_norm]; norm_num)
  · exact slice_1D_sufficiency_failure D eps ‖u‖ b c e 0 v
      hD heps hnorm_pos he hgap hact (by rw [norm_zero, hv_norm]; norm_num)

/-- **End-to-End `d ≥ 2` 2-D Crystal Equivalence:**
For ANY dimension `d ≥ 2` and ANY nonzero readout vector `u : EuclideanSpace ℝ (Fin d)` in the
active biased regime, `sliceNormalizedSystem` crystallizes bijectively onto `ℝ × {s : ℝ // 0 ≤ s}`. -/
def euclidean_slice_crystal_equiv_2d {d : ℕ} (hd : 2 ≤ d)
    (D eps b c : ℝ) (u : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hu : u ≠ 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < ‖u‖ * Real.sqrt D) :
    CrystalState (sliceNormalizedSystem D eps ‖u‖ b c (‖u‖⁻¹ • u)) () ≃ SliceCoord :=
  let hnorm_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
  let he : ‖‖u‖⁻¹ • u‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm_pos),
      inv_mul_cancel₀ (ne_of_gt hnorm_pos)]
  let v := Classical.choose (exists_unit_orthogonal hd (‖u‖⁻¹ • u))
  let hv := Classical.choose_spec (exists_unit_orthogonal hd (‖u‖⁻¹ • u))
  slice_crystal_equiv_2d D eps ‖u‖ b c (‖u‖⁻¹ • u) v hD heps hnorm_pos he hv.1 hv.2 hgap hact

/-- **End-to-End `d ≥ 2` Full-Write `d`-D Crystal Equivalence:**
Under unrestricted additive writes on `EuclideanSpace ℝ (Fin d)` in the active biased regime,
the crystal jumps to the full `d`-dimensional residual space. -/
def euclidean_fullWrite_crystal_equiv {d : ℕ}
    (D eps b c : ℝ) (u : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hu : u ≠ 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < ‖u‖ * Real.sqrt D) :
    CrystalState (normalizedReadSystem D eps ‖u‖ b c (‖u‖⁻¹ • u)) () ≃
      EuclideanSpace ℝ (Fin d) :=
  let hnorm_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
  let he : ‖‖u‖⁻¹ • u‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm_pos),
      inv_mul_cancel₀ (ne_of_gt hnorm_pos)]
  active_fullWrite_crystal_equiv_state D eps ‖u‖ b c (‖u‖⁻¹ • u)
    hD heps hnorm_pos he hgap hact

end FiniteDimensionalResidualStream

end

end AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
