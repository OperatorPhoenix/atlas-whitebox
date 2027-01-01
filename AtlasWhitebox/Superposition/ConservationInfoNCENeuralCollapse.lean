import Mathlib
import VerificationKernel.Kernel.Consumer.ResidualSuperposition
import VerificationKernel.Kernel.Decisions.ConservedProjection
import VerificationKernel.Kernel.Decisions.PairedNormalization
import AtlasWhitebox.Superposition.NeuralCollapseGeometry
import SequenceOptim.Training.InfoNCEAlignmentUniformity.SimplexETFOptimality

/-!
# Conservation-Indexed InfoNCE / Neural-Collapse Continuum & Pre-RMSNorm Sink Removal

Bridges the previously unimported kernel module `VerificationKernel.Kernel.Consumer.ResidualSuperposition`
(`mean`, `energy`, `sample_split`, `conservation_index`) together with
`VerificationKernel.Kernel.Decisions.ConservedProjection` and `VerificationKernel.Kernel.Decisions.PairedNormalization` into
`SequenceOptim.Training.InfoNCEAlignmentUniformity` and
`AtlasWhitebox.Superposition.NeuralCollapseGeometry`.

## Main Results
1. **Conservation Index & Gram Identity (`ResidualSuperposition` Bridge):**
   - `unifMean`, `unifMean_energy_eq_one`, `unifMean_sample_split`,
     `unifMean_norm_sq_nonneg`, `unifMean_norm_sq_le_one`, `unifMean_norm_sq_eq_one_iff`,
     `unifMean_norm_sq_eq_zero_iff`, `sum_offdiag_inner_eq_conservation`,
     `conservation_coherence_floor`, `conservation_equiangular_iff_all_le`.
2. **Conservation-Indexed InfoNCE Floor Continuum (`η = ‖unifMean v‖² ∈ [0, 1]`):**
   - `infoNCEConservationFloor`, `infoNCEConservationFloor_zero` (Simplex ETF floor),
     `infoNCEConservationFloor_inv_card` (orthonormal / nonnegative-orthant floor),
     `infoNCEConservationFloor_one` (`log K` collapse floor), `infoNCEConservationFloor_strictMono`.
   - `infonce_conservation_lower_bound` and `infonce_conservation_eq_iff`: exact lower bound and
     equiangularity `iff` `∀ i ≠ j, ⟨v_i, v_j⟩ = (K η - 1) / (K - 1)`.
3. **Nonnegative-Orthant InfoNCE Floor & Exact Orthonormal `iff`:**
   - `unifMean_norm_sq_ge_inv_of_nonneg_inner`: `0 ≤ ⟨v_i, v_j⟩` forces `η ≥ 1 / K`.
   - `infonce_nonneg_orthant_lower_bound` and `infonce_nonneg_orthant_min_iff_orthonormal`:
     `log (1 + (K - 1) exp (-β)) ≤ infoNCELoss β v v`, with equality **iff** `Orthonormal ℝ v`.
4. **Conservation-Indexed Worst-Class Certified Radius Ceiling (`NC2 × TopKRouterPolytope`):**
   - `worstClassRadius_conservation_ceiling` and `worstClassRadius_conservation_ceiling_eq_iff`:
     `worstClassRadius hK v α ≤ α √(1 - η) simplexRadius K`, with equality **iff**
     `∀ i ≠ j, ⟨v_i, v_j⟩ = (K η - 1) / (K - 1)`.
5. **Pre-RMSNorm Common-Mode Sink Removal Margin Amplification (`ConservedProjection` × `PairedNormalization`):**
   - `conservedProjection_common_mode_margin_mul`, `conservedProjection_common_mode_margin_gain`,
     `conservedProjection_common_mode_margin_gain_ge_one`,
     `conservedProjection_common_mode_margin_gain_gt_one_iff`.
   - `conservation_equiangular_mean_inner` and `conserved_mean_sink_removal_prototype_gain`:
     for every conservation-optimal equiangular family with `0 < η < 1`, removing the normalized
     mean sink `u₀ = ‖unifMean v‖⁻¹ • unifMean v` amplifies prototype Pre-RMSNorm margins by
     `√((α² + D ε) / (α² (1 - η) + D ε))`.
6. **Explicit Non-Vacuous Continuum Realization (`∀ K ≥ 2, ∀ η ∈ [0, 1]`):**
   - `uniformUnitAxis`, `conservedSimplexETF`, `conservedSimplexETF_isUnitFamily`,
     `conservedSimplexETF_unifMean_norm_sq`, `conservedSimplexETF_inner_offdiag`,
     `conservedSimplexETF_attains_infonce_floor`, `conservedSimplexETF_attains_radius_ceiling`,
     `conservedSimplexETF_orthonormal_at_inv_card`.

Extent: pure `NO DATA` / `law`.
-/

namespace AtlasWhitebox.Superposition.ConservationInfoNCENeuralCollapse

set_option autoImplicit false

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Superposition.NeuralCollapseGeometry
open AtlasWhitebox.Superposition.TopKRouterPolytope
open SequenceOptim.Training.InfoNCEAlignmentUniformity

/-! ## 1. Uniform Mean, Conservation Index & Gram Identity (`ResidualSuperposition` Bridge) -/

section ConservationBridge

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Uniform sample mean `(1 / K) ∑_i v_i`, realized directly via `ResidualSuperposition.mean`. -/
noncomputable def unifMean {K : ℕ} (v : Fin K → E) : E :=
  ResidualSuperposition.mean (fun _ : Fin K => (K : ℝ)⁻¹) v

/-- Conservation-indexed InfoNCE lower bound floor:
`log (1 + (K - 1) * exp (-β * (K * (1 - η) / (K - 1))))`,
interpolating continuously from the Simplex ETF floor at `η = 0`, through the nonnegative-orthant
orthonormal floor at `η = 1 / K`, to complete collapse `log K` at `η = 1`. -/
noncomputable def infoNCEConservationFloor (K : ℕ) (β η : ℝ) : ℝ :=
  Real.log (1 + ((K : ℝ) - 1) * Real.exp (-β * ((K : ℝ) * (1 - η) / ((K : ℝ) - 1))))

private theorem cast_pos_of_one_le {K : ℕ} (hK : 1 ≤ K) : (0 : ℝ) < (K : ℝ) := by
  exact_mod_cast (show 0 < K by omega)

private theorem cast_sub_one_pos {K : ℕ} (hK : 2 ≤ K) : (0 : ℝ) < (K : ℝ) - 1 := by
  have h2 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  linarith

private theorem erase_univ_nonempty_local {K : ℕ} (hK : 2 ≤ K) (i : Fin K) :
    (Finset.univ.erase i : Finset (Fin K)).Nonempty :=
  Finset.card_pos.mp (by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
    omega)

private theorem erase_univ_card_real_local {K : ℕ} (hK : 2 ≤ K) (i : Fin K) :
    ((Finset.univ.erase i : Finset (Fin K)).card : ℝ) = (K : ℝ) - 1 := by
  rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin,
    Nat.cast_sub (by omega), Nat.cast_one]

private theorem sum_offdiag_const_local {K : ℕ} (hK : 2 ≤ K) (c : ℝ) :
    ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, c = (K : ℝ) * ((K : ℝ) - 1) * c := by
  simp only [Finset.sum_const, nsmul_eq_mul, erase_univ_card_real_local hK, Finset.card_univ,
    Fintype.card_fin]
  ring

/-- `unifMean v` equals `(K : ℝ)⁻¹ • ∑ i, v i`. -/
theorem unifMean_eq_inv_smul_sum {K : ℕ} (v : Fin K → E) :
    unifMean v = (K : ℝ)⁻¹ • ∑ i : Fin K, v i := by
  unfold unifMean ResidualSuperposition.mean
  rw [Finset.smul_sum]

omit [InnerProductSpace ℝ E] in
/-- For any unit family (`K ≥ 1`), the uniform energy `ResidualSuperposition.energy` equals `1`. -/
theorem unifMean_energy_eq_one {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    ResidualSuperposition.energy (fun _ : Fin K => (K : ℝ)⁻¹) v = 1 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  unfold ResidualSuperposition.energy
  have hcongr : ∑ i : Fin K, (K : ℝ)⁻¹ * ‖v i‖ ^ 2 = ∑ _i : Fin K, (K : ℝ)⁻¹ :=
    Finset.sum_congr rfl fun i _ => by rw [hv i, one_pow, mul_one]
  rw [hcongr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact mul_inv_cancel₀ hKpos.ne'

/-- **Exact Variance-Dispersion Split (`ResidualSuperposition.sample_split` Bridge):**
For any unit family (`K ≥ 1`), `1 - ‖unifMean v‖² = (1 / K) ∑_i ‖v_i - unifMean v‖²`. -/
theorem unifMean_sample_split {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    1 - ‖unifMean v‖ ^ 2 = (K : ℝ)⁻¹ * ∑ i : Fin K, ‖v i - unifMean v‖ ^ 2 := by
  haveI : NeZero K := ⟨by omega⟩
  have hsplit := ResidualSuperposition.sample_split v
  dsimp only at hsplit
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  have hsum : (K : ℝ)⁻¹ * ∑ i : Fin K, ‖v i‖ ^ 2 = 1 := by
    have hcongr : ∑ i : Fin K, ‖v i‖ ^ 2 = ∑ _i : Fin K, (1 : ℝ) :=
      Finset.sum_congr rfl fun i _ => by rw [hv i, one_pow]
    rw [hcongr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact inv_mul_cancel₀ hKpos.ne'
  rw [hsum] at hsplit
  change 1 = ‖unifMean v‖ ^ 2 + (K : ℝ)⁻¹ * ∑ i : Fin K, ‖v i - unifMean v‖ ^ 2 at hsplit
  linarith

/-- Nonnegativity of the conservation index `η = ‖unifMean v‖²`. -/
theorem unifMean_norm_sq_nonneg {K : ℕ} (v : Fin K → E) :
    0 ≤ ‖unifMean v‖ ^ 2 :=
  sq_nonneg _

/-- Upper bound `‖unifMean v‖² ≤ 1` for every unit family (`K ≥ 1`), via
`ResidualSuperposition.conservation_index`. -/
theorem unifMean_norm_sq_le_one {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    ‖unifMean v‖ ^ 2 ≤ 1 := by
  haveI : NeZero K := ⟨by omega⟩
  have he := unifMean_energy_eq_one hK hv
  have hc := ResidualSuperposition.conservation_index v
  dsimp only at hc
  have h := (hc (by rw [he]; exact zero_lt_one)).2.1
  simpa only [he, div_one, unifMean] using h

/-- **Exact Collapse Characterization (`ResidualSuperposition.conservation_index` Bridge):**
For a unit family (`K ≥ 1`), `‖unifMean v‖² = 1` if and only if all vectors collapse to `unifMean v`. -/
theorem unifMean_norm_sq_eq_one_iff {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    ‖unifMean v‖ ^ 2 = 1 ↔ ∀ i : Fin K, v i = unifMean v := by
  haveI : NeZero K := ⟨by omega⟩
  have he := unifMean_energy_eq_one hK hv
  have hc := ResidualSuperposition.conservation_index v
  dsimp only at hc
  have h := (hc (by rw [he]; exact zero_lt_one)).2.2
  simpa only [he, div_one, unifMean] using h

/-- Exact centering characterization: `‖unifMean v‖² = 0 ↔ ∑_i v_i = 0`. -/
theorem unifMean_norm_sq_eq_zero_iff {K : ℕ} (hK : 1 ≤ K) (v : Fin K → E) :
    ‖unifMean v‖ ^ 2 = 0 ↔ ∑ i : Fin K, v i = 0 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  rw [sq_eq_zero_iff, norm_eq_zero, unifMean_eq_inv_smul_sum, smul_eq_zero]
  simp [inv_ne_zero hKpos.ne']

/-- **Exact Conservation-Gram Identity:**
For every unit family `v : Fin K → E` (`K ≥ 1`),
`∑_{i ≠ j} ⟨v_i, v_j⟩ = K² ‖unifMean v‖² - K`. -/
theorem sum_offdiag_inner_eq_conservation {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v) :
    ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) =
      (K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2 - (K : ℝ) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  have hsum_norm : ‖unifMean v‖ ^ 2 = ((K : ℝ)⁻¹) ^ 2 * ‖∑ i : Fin K, v i‖ ^ 2 := by
    rw [unifMean_eq_inv_smul_sum, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hKpos),
      mul_pow]
  have hK2 : (K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2 = ‖∑ i : Fin K, v i‖ ^ 2 := by
    rw [hsum_norm]
    field_simp [hKpos.ne']
  rw [hK2, sum_unit_norm_sq_eq hv]
  ring

/-- **Conservation-Indexed Coherence Floor:**
For every unit family (`K ≥ 2`), there exists a distinct pair `i ≠ j` with
`((K * ‖unifMean v‖² - 1) / (K - 1)) ≤ ⟨v_i, v_j⟩`. -/
theorem conservation_coherence_floor {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    ∃ i j : Fin K, i ≠ j ∧
      ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) ≤ inner ℝ (v i) (v j) := by
  by_contra hnot
  set c := ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1)
  have hlt : ∀ i : Fin K, ∀ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) < c := fun i j hj =>
    lt_of_not_ge fun hle => hnot ⟨i, j, (Finset.mem_erase.mp hj).1.symm, hle⟩
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hne_i : (Finset.univ : Finset (Fin K)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  have hsum_lt :
      ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) <
        ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, c :=
    Finset.sum_lt_sum_of_nonempty hne_i fun i _ =>
      Finset.sum_lt_sum_of_nonempty (erase_univ_nonempty_local hK i) fun j hj => hlt i j hj
  rw [sum_offdiag_const_local hK c, sum_offdiag_inner_eq_conservation (by omega) hv] at hsum_lt
  have hrhs : (K : ℝ) * ((K : ℝ) - 1) * c = (K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2 - (K : ℝ) := by
    dsimp only [c]
    field_simp [hKm1.ne']
  linarith

/-- **Conservation-Equiangularity Upper-Bound `iff`:**
A unit family (`K ≥ 2`) satisfies `⟨v_i, v_j⟩ ≤ (K η - 1) / (K - 1)` for all `i ≠ j`
if and only if every distinct pair equals `(K η - 1) / (K - 1)` identically. -/
theorem conservation_equiangular_iff_all_le {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v) :
    (∀ i j : Fin K, i ≠ j →
        inner ℝ (v i) (v j) ≤ ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1)) ↔
      ∀ i j : Fin K, i ≠ j →
        inner ℝ (v i) (v j) = ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) := by
  set c := ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  constructor
  · intro hall
    have hsum_eq :
        ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) =
          ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, c := by
      rw [sum_offdiag_inner_eq_conservation (by omega) hv, sum_offdiag_const_local hK c]
      dsimp only [c]
      field_simp [hKm1.ne']
    have hle_row : ∀ i ∈ (Finset.univ : Finset (Fin K)),
        ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) ≤ ∑ _j ∈ Finset.univ.erase i, c :=
      fun i _ => Finset.sum_le_sum fun j hj => hall i j (Finset.mem_erase.mp hj).1.symm
    have houter := (Finset.sum_eq_sum_iff_of_le hle_row).mp hsum_eq
    intro i j hij
    have hle_entry : ∀ l ∈ Finset.univ.erase i, inner ℝ (v i) (v l) ≤ c :=
      fun l hl => hall i l (Finset.mem_erase.mp hl).1.symm
    exact (Finset.sum_eq_sum_iff_of_le hle_entry).mp (houter i (Finset.mem_univ i)) j
      (Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩)
  · intro heq i j hij
    exact (heq i j hij).le

end ConservationBridge

/-! ## 2. Conservation-Indexed InfoNCE Floor Continuum & Exact Equality `iff` -/

section InfoNCEContinuum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- At `η = 0` (centered), `infoNCEConservationFloor` reduces identically to `infoNCEETFFloor`. -/
theorem infoNCEConservationFloor_zero (K : ℕ) (β : ℝ) :
    infoNCEConservationFloor K β 0 = infoNCEETFFloor K β := by
  unfold infoNCEConservationFloor infoNCEETFFloor
  ring_nf

/-- At `η = 1` (full collapse), `infoNCEConservationFloor` equals `log K`. -/
theorem infoNCEConservationFloor_one (K : ℕ) (β : ℝ) :
    infoNCEConservationFloor K β 1 = Real.log (K : ℝ) := by
  unfold infoNCEConservationFloor
  simp

/-- At `η = 1 / K` (orthonormal / nonnegative-orthant boundary), `infoNCEConservationFloor` equals
`log (1 + (K - 1) * exp (-β))`. -/
theorem infoNCEConservationFloor_inv_card {K : ℕ} (hK : 2 ≤ K) (β : ℝ) :
    infoNCEConservationFloor K β (K : ℝ)⁻¹ = Real.log (1 + ((K : ℝ) - 1) * Real.exp (-β)) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  unfold infoNCEConservationFloor
  have hfrac : (K : ℝ) * (1 - (K : ℝ)⁻¹) / ((K : ℝ) - 1) = 1 := by
    field_simp [hKpos.ne', hKm1.ne']
  rw [hfrac, mul_one]

/-- `infoNCEConservationFloor K β` is strictly increasing in the conservation index `η`. -/
theorem infoNCEConservationFloor_strictMono {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β) :
    StrictMono (infoNCEConservationFloor K β) := by
  intro η₁ η₂ hlt
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  unfold infoNCEConservationFloor
  apply Real.log_lt_log (by positivity)
  apply add_lt_add_of_le_of_lt le_rfl
  apply mul_lt_mul_of_pos_left _ hKm1
  apply Real.exp_lt_exp.mpr
  have hfrac_lt : (K : ℝ) * (1 - η₂) / ((K : ℝ) - 1) < (K : ℝ) * (1 - η₁) / ((K : ℝ) - 1) := by
    apply div_lt_div_of_pos_right _ hKm1
    exact mul_lt_mul_of_pos_left (by linarith) hKpos
  nlinarith

private noncomputable def selfOffDiagAvg {K : ℕ} (v : Fin K → E) (i : Fin K) : ℝ :=
  (∑ j ∈ Finset.univ.erase i, (inner ℝ (v i) (v j) - inner ℝ (v i) (v i))) / ((K : ℝ) - 1)

private theorem self_anchor_jensen {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    (v : Fin K → E) (i : Fin K) :
    Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * selfOffDiagAvg v i)) ≤ infoNCEAnchor β v v i ∧
      (Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * selfOffDiagAvg v i)) = infoNCEAnchor β v v i →
        ∀ j ∈ Finset.univ.erase i,
          inner ℝ (v i) (v j) - inner ℝ (v i) (v i) = selfOffDiagAvg v i) := by
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hj := sum_exp_ge_card_mul_exp_avg (Finset.univ.erase i) (erase_univ_nonempty_local hK i) hβ
    (fun j => inner ℝ (v i) (v j) - inner ℝ (v i) (v i))
  rw [erase_univ_card_real_local hK i] at hj
  rw [infoNCEAnchor_eq_log_one_add (by omega)]
  have hpos_lhs : (0 : ℝ) < 1 + ((K : ℝ) - 1) * Real.exp (β * selfOffDiagAvg v i) := by positivity
  have hpos_rhs : 0 < 1 + ∑ j ∈ Finset.univ.erase i,
      Real.exp (β * (inner ℝ (v i) (v j) - inner ℝ (v i) (v i))) :=
    add_pos_of_pos_of_nonneg zero_lt_one (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  unfold selfOffDiagAvg at hpos_lhs ⊢
  refine ⟨Real.log_le_log hpos_lhs (by linarith [hj.1]), fun heq => ?_⟩
  have hinj := Real.log_injOn_pos hpos_lhs hpos_rhs heq
  exact hj.2.mp (by linarith)

private theorem sum_selfOffDiagAvg_eq {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E} (hv : IsUnitFamily v) :
    ∑ i : Fin K, selfOffDiagAvg v i =
      (K : ℝ) * -((K : ℝ) * (1 - ‖unifMean v‖ ^ 2) / ((K : ℝ) - 1)) := by
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hdiag : ∀ i : Fin K, inner ℝ (v i) (v i) = 1 := fun i => by
    rw [real_inner_self_eq_norm_sq, hv i, one_pow]
  unfold selfOffDiagAvg
  rw [← Finset.sum_div]
  simp_rw [hdiag, Finset.sum_sub_distrib]
  rw [sum_offdiag_inner_eq_conservation (by omega) hv, sum_offdiag_const_local hK (1 : ℝ)]
  field_simp [hKm1.ne']
  ring

/-- **Conservation-Indexed InfoNCE Lower Bound (`ResidualSuperposition × InfoNCE`):**
For every unit family `v : Fin K → E` (`K ≥ 2`, `β > 0`), letting `η = ‖unifMean v‖²`,
`infoNCEConservationFloor K β η ≤ infoNCELoss β v v`. -/
theorem infonce_conservation_lower_bound {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {v : Fin K → E} (hv : IsUnitFamily v) :
    infoNCEConservationFloor K β (‖unifMean v‖ ^ 2) ≤ infoNCELoss β v v := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  set η : ℝ := ‖unifMean v‖ ^ 2
  set t₀ : ℝ := -((K : ℝ) * (1 - η) / ((K : ℝ) - 1))
  set a : ℝ := ((K : ℝ) - 1) * Real.exp (β * t₀)
  set p : ℝ := a / (1 + a)
  have hfloor : Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t₀)) = infoNCEConservationFloor K β η := by
    unfold infoNCEConservationFloor
    rw [show β * t₀ = -β * ((K : ℝ) * (1 - η) / ((K : ℝ) - 1)) by dsimp only [t₀]; ring]
  have hstep : ∀ i : Fin K,
      infoNCEConservationFloor K β η + β * p * (selfOffDiagAvg v i - t₀) ≤ infoNCEAnchor β v v i :=
    fun i => by
      have ht := (logOneAddExp_strict_tangent hKm1 hβ t₀ (selfOffDiagAvg v i)).1
      rw [hfloor] at ht
      exact le_trans ht (self_anchor_jensen hK hβ v i).1
  have hsum_le :
      ∑ i : Fin K, (infoNCEConservationFloor K β η + β * p * (selfOffDiagAvg v i - t₀)) ≤
        ∑ i : Fin K, infoNCEAnchor β v v i :=
    Finset.sum_le_sum fun i _ => hstep i
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, sum_selfOffDiagAvg_eq hK hv] at hsum_le
  have hcancel : (K : ℝ) * infoNCEConservationFloor K β η ≤ ∑ i : Fin K, infoNCEAnchor β v v i := by
    dsimp only [η, t₀] at hsum_le
    linarith
  unfold infoNCELoss
  calc infoNCEConservationFloor K β η
      = (1 / (K : ℝ)) * ((K : ℝ) * infoNCEConservationFloor K β η) := by field_simp [hKpos.ne']
    _ ≤ (1 / (K : ℝ)) * ∑ i : Fin K, infoNCEAnchor β v v i :=
        mul_le_mul_of_nonneg_left hcancel (by positivity)

/-- **Conservation-Indexed InfoNCE Exact Equality `iff`:**
A unit family `v : Fin K → E` (`K ≥ 2`, `β > 0`) attains the conservation-indexed floor
`infoNCEConservationFloor K β ‖unifMean v‖²` **if and only if** it is equiangular at
`⟨v_i, v_j⟩ = (K ‖unifMean v‖² - 1) / (K - 1)` for all `i ≠ j`. -/
theorem infonce_conservation_eq_iff {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {v : Fin K → E} (hv : IsUnitFamily v) :
    infoNCELoss β v v = infoNCEConservationFloor K β (‖unifMean v‖ ^ 2) ↔
      ∀ i j : Fin K, i ≠ j →
        inner ℝ (v i) (v j) = ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  set η : ℝ := ‖unifMean v‖ ^ 2
  set t₀ : ℝ := -((K : ℝ) * (1 - η) / ((K : ℝ) - 1))
  set a : ℝ := ((K : ℝ) - 1) * Real.exp (β * t₀)
  set p : ℝ := a / (1 + a)
  have hfloor : Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t₀)) = infoNCEConservationFloor K β η := by
    unfold infoNCEConservationFloor
    rw [show β * t₀ = -β * ((K : ℝ) * (1 - η) / ((K : ℝ) - 1)) by dsimp only [t₀]; ring]
  constructor
  · intro heq
    have hstep1 := fun i => self_anchor_jensen hK hβ v i
    have hstep2 := fun i => logOneAddExp_strict_tangent hKm1 hβ t₀ (selfOffDiagAvg v i)
    have hstep : ∀ i ∈ (Finset.univ : Finset (Fin K)),
        infoNCEConservationFloor K β η + β * p * (selfOffDiagAvg v i - t₀) ≤ infoNCEAnchor β v v i :=
      fun i _ => by
        have ht := (hstep2 i).1
        rw [hfloor] at ht
        exact le_trans ht (hstep1 i).1
    have hsum_anchor : ∑ i : Fin K, infoNCEAnchor β v v i =
        (K : ℝ) * infoNCEConservationFloor K β η := by
      unfold infoNCELoss at heq
      field_simp [hKpos.ne'] at heq
      linarith
    have hsum_eq :
        ∑ i : Fin K, (infoNCEConservationFloor K β η + β * p * (selfOffDiagAvg v i - t₀)) =
          ∑ i : Fin K, infoNCEAnchor β v v i := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, sum_selfOffDiagAvg_eq hK hv, hsum_anchor]
      dsimp only [η, t₀]
      ring
    have hall := (Finset.sum_eq_sum_iff_of_le hstep).mp hsum_eq
    intro i j hij
    have hi_eq := hall i (Finset.mem_univ i)
    have ht_le := (hstep2 i).1
    rw [hfloor] at ht_le
    have ht_eq : Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t₀)) +
        β * p * (selfOffDiagAvg v i - t₀) =
        Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * selfOffDiagAvg v i)) := by
      rw [hfloor]
      exact le_antisymm ht_le (by linarith [(hstep1 i).1])
    have hd_eq : selfOffDiagAvg v i = t₀ := (hstep2 i).2.mp ht_eq
    have hj_eq : Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * selfOffDiagAvg v i)) =
        infoNCEAnchor β v v i :=
      le_antisymm (hstep1 i).1 (by linarith [ht_le])
    have hdiff := (hstep1 i).2 hj_eq j (Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩)
    rw [hd_eq, real_inner_self_eq_norm_sq, hv i, one_pow] at hdiff
    dsimp only [t₀] at hdiff
    have hval : inner ℝ (v i) (v j) = 1 - (K : ℝ) * (1 - η) / ((K : ℝ) - 1) := by linarith
    rw [hval]
    field_simp [hKm1.ne']
    ring
  · intro hequi
    have hanchor : ∀ i : Fin K, infoNCEAnchor β v v i = infoNCEConservationFloor K β η := fun i => by
      rw [infoNCEAnchor_eq_log_one_add (by omega)]
      unfold infoNCEConservationFloor
      congr 1
      have hterm : ∀ j ∈ Finset.univ.erase i,
          Real.exp (β * (inner ℝ (v i) (v j) - inner ℝ (v i) (v i))) =
            Real.exp (-β * ((K : ℝ) * (1 - η) / ((K : ℝ) - 1))) := fun j hj => by
        rw [hequi i j (Finset.mem_erase.mp hj).1.symm, real_inner_self_eq_norm_sq, hv i, one_pow]
        congr 1
        dsimp only [η]
        field_simp [hKm1.ne']
        ring
      rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, erase_univ_card_real_local hK i]
    unfold infoNCELoss
    simp_rw [hanchor, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hKpos.ne']

end InfoNCEContinuum

/-! ## 3. Nonnegative-Orthant InfoNCE Floor & Exact Orthonormal `iff` -/

section NonnegOrthant

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Any unit family in a nonnegative inner-product cone (`∀ i j, 0 ≤ ⟨v_i, v_j⟩`) satisfies
`‖unifMean v‖² ≥ 1 / K`. -/
theorem unifMean_norm_sq_ge_inv_of_nonneg_inner {K : ℕ} (hK : 1 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v) (hnn : ∀ i j : Fin K, 0 ≤ inner ℝ (v i) (v j)) :
    (K : ℝ)⁻¹ ≤ ‖unifMean v‖ ^ 2 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  have hoff_nn : 0 ≤ ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hnn i j
  rw [sum_offdiag_inner_eq_conservation hK hv] at hoff_nn
  have hmul : (K : ℝ) ≤ (K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2 := by linarith
  have hinv_le : (K : ℝ)⁻¹ * (K : ℝ) ≤ (K : ℝ)⁻¹ * ((K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2) :=
    mul_le_mul_of_nonneg_left hmul (inv_nonneg.mpr hKpos.le)
  have h1 : (K : ℝ)⁻¹ * (K : ℝ) = 1 := inv_mul_cancel₀ hKpos.ne'
  have h2 : (K : ℝ)⁻¹ * ((K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2) = (K : ℝ) * ‖unifMean v‖ ^ 2 := by
    field_simp [hKpos.ne']
  rw [h1, h2] at hinv_le
  exact (inv_le_iff_one_le_mul₀' hKpos).mpr hinv_le

/-- **Nonnegative-Orthant InfoNCE Lower Bound:**
For any unit family `v : Fin K → E` (`K ≥ 2`, `β > 0`) with nonnegative pairwise inner products
`0 ≤ ⟨v_i, v_j⟩` (e.g., ReLU-gated embeddings), `log (1 + (K - 1) exp (-β)) ≤ infoNCELoss β v v`. -/
theorem infonce_nonneg_orthant_lower_bound {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {v : Fin K → E} (hv : IsUnitFamily v) (hnn : ∀ i j : Fin K, 0 ≤ inner ℝ (v i) (v j)) :
    Real.log (1 + ((K : ℝ) - 1) * Real.exp (-β)) ≤ infoNCELoss β v v := by
  rw [← infoNCEConservationFloor_inv_card hK β]
  exact le_trans
    ((infoNCEConservationFloor_strictMono hK hβ).monotone
      (unifMean_norm_sq_ge_inv_of_nonneg_inner (by omega) hv hnn))
    (infonce_conservation_lower_bound hK hβ hv)

/-- **Nonnegative-Orthant Orthonormal Minimizer `iff`:**
Among unit families with nonnegative pairwise inner products (`K ≥ 2`, `β > 0`), InfoNCE attains
its nonnegative-orthant floor `log (1 + (K - 1) exp (-β))` **if and only if** `Orthonormal ℝ v`. -/
theorem infonce_nonneg_orthant_min_iff_orthonormal {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {v : Fin K → E} (hv : IsUnitFamily v) (hnn : ∀ i j : Fin K, 0 ≤ inner ℝ (v i) (v j)) :
    infoNCELoss β v v = Real.log (1 + ((K : ℝ) - 1) * Real.exp (-β)) ↔ Orthonormal ℝ v := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  constructor
  · intro heq
    have hη_ge := unifMean_norm_sq_ge_inv_of_nonneg_inner (by omega) hv hnn
    have hmono := (infoNCEConservationFloor_strictMono hK hβ).monotone hη_ge
    have hlb := infonce_conservation_lower_bound hK hβ hv
    rw [← infoNCEConservationFloor_inv_card hK β] at heq
    have hfloor_eq : infoNCEConservationFloor K β (K : ℝ)⁻¹ =
        infoNCEConservationFloor K β (‖unifMean v‖ ^ 2) := by linarith
    have hη_eq : ‖unifMean v‖ ^ 2 = (K : ℝ)⁻¹ :=
      ((infoNCEConservationFloor_strictMono hK hβ).injective hfloor_eq).symm
    have hequi := (infonce_conservation_eq_iff hK hβ hv).mp (by linarith)
    refine ⟨hv, fun {i j} hij => ?_⟩
    dsimp only
    rw [hequi i j hij, hη_eq, mul_inv_cancel₀ hKpos.ne', sub_self, zero_div]
  · intro horth
    have hη_eq : ‖unifMean v‖ ^ 2 = (K : ℝ)⁻¹ := by
      have hsum := sum_offdiag_inner_eq_conservation (by omega) hv
      have hzero : ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (v i) (v j) = 0 :=
        Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j hj =>
          horth.2 (Finset.mem_erase.mp hj).1.symm
      rw [hzero] at hsum
      have hmul : (K : ℝ) ^ 2 * ‖unifMean v‖ ^ 2 = (K : ℝ) := by linarith
      field_simp [hKpos.ne']
      nlinarith
    rw [← infoNCEConservationFloor_inv_card hK β, ← hη_eq]
    refine (infonce_conservation_eq_iff hK hβ hv).mpr fun i j hij => ?_
    rw [horth.2 hij, hη_eq, mul_inv_cancel₀ hKpos.ne', sub_self, zero_div]

end NonnegOrthant

/-! ## 4. Conservation-Indexed Worst-Class Certified Radius Ceiling & Exact `iff` -/

section RadiusContinuum

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem conservation_gap_div_two {K : ℕ} (hK : 2 ≤ K) (η : ℝ) :
    (1 - ((K : ℝ) * η - 1) / ((K : ℝ) - 1)) / 2 =
      (1 - η) * ((K : ℝ) / (2 * ((K : ℝ) - 1))) := by
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  field_simp [hKm1.ne']
  ring

private theorem conservation_radius_sqrt_eq {K : ℕ} (hK : 2 ≤ K) {η : ℝ} (hη1 : η ≤ 1) :
    Real.sqrt ((1 - ((K : ℝ) * η - 1) / ((K : ℝ) - 1)) / 2) =
      Real.sqrt (1 - η) * simplexRadius K := by
  rw [conservation_gap_div_two hK η, Real.sqrt_mul (sub_nonneg.mpr hη1)]
  rfl

/-- **Conservation-Indexed Worst-Class Certified Radius Ceiling (`NC2 × ResidualSuperposition`):**
For every `K ≥ 2` unit family `v` and scale `α > 0`, letting `η = ‖unifMean v‖²`,
`worstClassRadius hK v α ≤ α * √(1 - η) * simplexRadius K`. -/
theorem worstClassRadius_conservation_ceiling {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v) {α : ℝ} (hα : 0 < α) :
    worstClassRadius hK v α ≤ α * Real.sqrt (1 - ‖unifMean v‖ ^ 2) * simplexRadius K := by
  set η : ℝ := ‖unifMean v‖ ^ 2
  have hη1 : η ≤ 1 := unifMean_norm_sq_le_one (by omega) hv
  obtain ⟨i, j, hne, hcoh⟩ := conservation_coherence_floor hK hv
  have hle_wd := worstClassRadius_le_wallDist hK v α hne.symm
  by_cases heq : v i = v j
  · rw [nc_wallDist_eq_zero_of_eq heq] at hle_wd
    have hrhs_nn : 0 ≤ α * Real.sqrt (1 - η) * simplexRadius K :=
      mul_nonneg (mul_nonneg hα.le (Real.sqrt_nonneg _)) (simplexRadius_pos hK).le
    exact le_trans hle_wd hrhs_nn
  · rw [nc_wallDist_eq hv α heq] at hle_wd
    rw [mul_assoc]
    refine le_trans hle_wd (mul_le_mul_of_nonneg_left ?_ hα.le)
    rw [← conservation_radius_sqrt_eq hK hη1]
    exact Real.sqrt_le_sqrt (by linarith)

/-- **Conservation-Indexed Worst-Class Radius Ceiling Exact Equality `iff`:**
A unit family `v : Fin K → E` (`K ≥ 2`, `α > 0`) achieves the conservation-indexed radius ceiling
`α * √(1 - ‖unifMean v‖²) * simplexRadius K` **if and only if** it is equiangular at
`⟨v_i, v_j⟩ = (K ‖unifMean v‖² - 1) / (K - 1)` for all `i ≠ j`. -/
theorem worstClassRadius_conservation_ceiling_eq_iff {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v) {α : ℝ} (hα : 0 < α) :
    worstClassRadius hK v α = α * Real.sqrt (1 - ‖unifMean v‖ ^ 2) * simplexRadius K ↔
      ∀ i j : Fin K, i ≠ j →
        inner ℝ (v i) (v j) = ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) := by
  set η : ℝ := ‖unifMean v‖ ^ 2
  have hη1 : η ≤ 1 := unifMean_norm_sq_le_one (by omega) hv
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  rcases hη1.eq_or_lt with hη_eq1 | hη_lt1
  · have hcoll : ∀ i : Fin K, v i = unifMean v :=
      (unifMean_norm_sq_eq_one_iff (by omega) hv).mp hη_eq1
    have hall_eq : ∀ i j : Fin K, v i = v j := fun i j => (hcoll i).trans (hcoll j).symm
    have hlhs : worstClassRadius hK v α = α * Real.sqrt (1 - η) * simplexRadius K := by
      rw [hη_eq1, sub_self, Real.sqrt_zero, mul_zero, zero_mul]
      have htop_zero : ∀ c : Fin K,
          topKRadius v {c} (singleton_wallPairs_nonempty hK c) (α • v c) = 0 := fun c => by
        have hwd_zero : ∀ p ∈ wallPairs ({c} : Finset (Fin K)), wallDist v (α • v c) p = 0 := by
          intro p hp
          rw [mem_wallPairs_iff, Finset.mem_singleton, Finset.mem_singleton] at hp
          rcases p with ⟨a, j⟩
          dsimp only at hp
          rw [hp.1]
          exact nc_wallDist_eq_zero_of_eq (hall_eq c j)
        apply le_antisymm
        · obtain ⟨p, hp⟩ := singleton_wallPairs_nonempty hK c
          exact (Finset.inf'_le _ hp).trans (hwd_zero p hp).le
        · unfold topKRadius
          rw [Finset.le_inf'_iff]
          exact fun p hp => (hwd_zero p hp).ge
      apply le_antisymm
      · have hne : (Finset.univ : Finset (Fin K)).Nonempty :=
          Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
        obtain ⟨c, hc⟩ := hne
        exact (Finset.inf'_le _ hc).trans (htop_zero c).le
      · unfold worstClassRadius
        rw [Finset.le_inf'_iff]
        exact fun c _ => (htop_zero c).ge
    have hrhs : ∀ i j : Fin K, i ≠ j →
        inner ℝ (v i) (v j) = ((K : ℝ) * η - 1) / ((K : ℝ) - 1) := fun i j _ => by
      rw [hall_eq i j, real_inner_self_eq_norm_sq, hv j, one_pow, hη_eq1, mul_one,
        div_self hKm1.ne']
    exact iff_of_true hlhs hrhs
  · have htarget_pos : 0 < α * Real.sqrt (1 - η) * simplexRadius K :=
      mul_pos (mul_pos hα (Real.sqrt_pos.mpr (sub_pos.mpr hη_lt1))) (simplexRadius_pos hK)
    constructor
    · intro heq
      rw [← conservation_equiangular_iff_all_le hK hv]
      intro i j hij
      have hle : α * Real.sqrt (1 - η) * simplexRadius K ≤ wallDist v (α • v i) (i, j) := by
        rw [← heq]
        exact worstClassRadius_le_wallDist hK v α hij.symm
      have hne_v : v i ≠ v j := by
        intro hvij
        rw [nc_wallDist_eq_zero_of_eq hvij] at hle
        linarith
      rw [nc_wallDist_eq hv α hne_v, mul_assoc] at hle
      have hsqrt_le : Real.sqrt (1 - η) * simplexRadius K ≤
          Real.sqrt ((1 - inner ℝ (v i) (v j)) / 2) :=
        (mul_le_mul_iff_right₀ hα).mp hle
      rw [← conservation_radius_sqrt_eq hK hη1] at hsqrt_le
      have h1_nn : 0 ≤ (1 - ((K : ℝ) * η - 1) / ((K : ℝ) - 1)) / 2 := by
        rw [conservation_gap_div_two hK η]
        exact mul_nonneg (sub_nonneg.mpr hη1)
          (div_nonneg (cast_pos_of_one_le (by omega)).le (mul_pos two_pos hKm1).le)
      have h2_nn : 0 ≤ (1 - inner ℝ (v i) (v j)) / 2 := by
        have hlt := inner_lt_one_of_unit_ne (hv i) (hv j) hne_v
        linarith
      have hsq : (Real.sqrt ((1 - ((K : ℝ) * η - 1) / ((K : ℝ) - 1)) / 2)) ^ 2 ≤
          (Real.sqrt ((1 - inner ℝ (v i) (v j)) / 2)) ^ 2 := by
        nlinarith [Real.sqrt_nonneg ((1 - ((K : ℝ) * η - 1) / ((K : ℝ) - 1)) / 2),
          Real.sqrt_nonneg ((1 - inner ℝ (v i) (v j)) / 2)]
      rw [Real.sq_sqrt h1_nn, Real.sq_sqrt h2_nn] at hsq
      linarith
    · intro hequi
      have hc_lt1 : ((K : ℝ) * η - 1) / ((K : ℝ) - 1) < 1 := by
        rw [div_lt_one hKm1]
        have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
        nlinarith
      have hinj : Function.Injective v := by
        intro i j hvij
        by_contra hne
        have h1 : inner ℝ (v i) (v j) = 1 :=
          (inner_eq_one_iff_eq_of_unit (hv i) (hv j)).mpr hvij
        have h2 := hequi i j hne
        linarith
      apply le_antisymm (worstClassRadius_conservation_ceiling hK hv hα)
      unfold worstClassRadius
      rw [Finset.le_inf'_iff]
      intro c _
      unfold topKRadius
      rw [Finset.le_inf'_iff]
      intro p hp
      rw [mem_wallPairs_iff, Finset.mem_singleton, Finset.mem_singleton] at hp
      rcases p with ⟨a, j⟩
      dsimp only at hp
      rw [hp.1]
      have hne_v : v c ≠ v j := fun hvEq => hp.2 (hinj hvEq).symm
      rw [nc_wallDist_eq hv α hne_v, hequi c j (Ne.symm hp.2), conservation_radius_sqrt_eq hK hη1,
        mul_assoc]

end RadiusContinuum

/-! ## 5. Pre-RMSNorm Common-Mode Sink Removal Margin Amplification (`ConservedProjection` × `PairedNormalization`) -/

section PreRMSNormSinkRemoval

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem common_mode_diff_orth {I : Type*} {K : ℕ} (u : I → E) (v : Fin K → E)
    (hcomm : ∀ k : I, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u k) (v i) = γ) (c j : Fin K) (k : I) :
    inner ℝ (v c - v j) (u k) = 0 := by
  obtain ⟨γ, hγ⟩ := hcomm k
  rw [real_inner_comm, inner_sub_right, hγ c, hγ j, sub_self]

/-- **Multiplicative Pre-RMSNorm Common-Mode Sink Removal Law (Unconditional on Margin Sign):**
Removing any orthonormal common-mode sink family `u` (`∀ k, ∃ γ, ∀ i, ⟨u_k, v_i⟩ = γ`) multiplies
every Pre-RMSNorm pairwise class margin `pure D eps (v_c - v_j)` by the exact factor
`√((‖x‖² + D ε) / (‖residual u x‖² + D ε))`. -/
theorem conservedProjection_common_mode_margin_mul {I : Type*} [Fintype I] {K : ℕ}
    (u : I → E) (v : Fin K → E)
    (hcomm : ∀ k : I, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u k) (v i) = γ)
    (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (c j : Fin K) (x : E) :
    PairedNormalizationRemainder.pure D eps (v c - v j) (ConservedProjection.residual u x) =
      Real.sqrt ((‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps)) *
        PairedNormalizationRemainder.pure D eps (v c - v j) x := by
  have hret := ConservedProjection.retained_read u x (v c - v j)
    (common_mode_diff_orth u v hcomm c j)
  rw [ConservedProjection.margin_factor D eps x (ConservedProjection.residual u x) (v c - v j)
    hD heps hret, ConservedProjection.scale_ratio D eps x (ConservedProjection.residual u x) hD heps]

/-- **Exact Pre-RMSNorm Common-Mode Sink Removal Margin Amplification Ratio:**
Whenever `⟨v_c - v_j, x⟩ ≠ 0`, removing orthonormal common-mode sink directions `u` amplifies the
Pre-RMSNorm pairwise margin by exact factor `√((‖x‖² + D ε) / (‖residual u x‖² + D ε))`. -/
theorem conservedProjection_common_mode_margin_gain {I : Type*} [Fintype I] {K : ℕ}
    (u : I → E) (hu : Orthonormal ℝ u) (v : Fin K → E)
    (hcomm : ∀ k : I, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u k) (v i) = γ)
    (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (c j : Fin K) (x : E)
    (hm : inner ℝ (v c - v j) x ≠ 0) :
    PairedNormalizationRemainder.pure D eps (v c - v j) (ConservedProjection.residual u x) /
      PairedNormalizationRemainder.pure D eps (v c - v j) x =
        Real.sqrt ((‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps)) :=
  (ConservedProjection.projected_margin u hu D eps x (v c - v j) hD heps
    (common_mode_diff_orth u v hcomm c j) hm).1

/-- **Monotonic Pre-RMSNorm Sink Removal Gain (`≥ 1`):**
Removing orthonormal common-mode sink directions never shrinks any nonzero Pre-RMSNorm class margin. -/
theorem conservedProjection_common_mode_margin_gain_ge_one {I : Type*} [Fintype I] {K : ℕ}
    (u : I → E) (hu : Orthonormal ℝ u) (v : Fin K → E)
    (hcomm : ∀ k : I, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u k) (v i) = γ)
    (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (c j : Fin K) (x : E)
    (hm : inner ℝ (v c - v j) x ≠ 0) :
    1 ≤ PairedNormalizationRemainder.pure D eps (v c - v j) (ConservedProjection.residual u x) /
      PairedNormalizationRemainder.pure D eps (v c - v j) x :=
  (ConservedProjection.projected_margin u hu D eps x (v c - v j) hD heps
    (common_mode_diff_orth u v hcomm c j) hm).2

/-- **Strict Pre-RMSNorm Sink Removal Amplification `iff`:**
The Pre-RMSNorm margin gain strictly exceeds `1` **if and only if** `x` has a nonzero component
along at least one sink direction `u k`. -/
theorem conservedProjection_common_mode_margin_gain_gt_one_iff {I : Type*} [Fintype I] {K : ℕ}
    (u : I → E) (hu : Orthonormal ℝ u) (v : Fin K → E)
    (hcomm : ∀ k : I, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u k) (v i) = γ)
    (D eps : ℝ) (hD : 0 < D) (heps : 0 < eps) (c j : Fin K) (x : E)
    (hm : inner ℝ (v c - v j) x ≠ 0) :
    1 < PairedNormalizationRemainder.pure D eps (v c - v j) (ConservedProjection.residual u x) /
        PairedNormalizationRemainder.pure D eps (v c - v j) x ↔
      ∃ k : I, inner ℝ (u k) x ≠ 0 := by
  rw [conservedProjection_common_mode_margin_gain u hu v hcomm D eps hD heps c j x hm]
  have hden : 0 < ‖ConservedProjection.residual u x‖ ^ 2 + D * eps := by positivity
  have hnum : 0 ≤ ‖x‖ ^ 2 + D * eps := by positivity
  have hres := ConservedProjection.residual_energy u hu x
  constructor
  · intro hgt
    have h1 : (1 : ℝ) < (‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps) := by
      have hsq : (1 : ℝ) ^ 2 <
          (Real.sqrt ((‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps))) ^ 2 := by
        nlinarith [Real.sqrt_nonneg ((‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps))]
      rwa [one_pow, Real.sq_sqrt (div_nonneg hnum hden.le)] at hsq
    have hlt_sq : ‖ConservedProjection.residual u x‖ ^ 2 < ‖x‖ ^ 2 := by
      have := (one_lt_div hden).mp h1
      linarith
    have hsum_pos : 0 < ∑ k : I, (inner ℝ (u k) x) ^ 2 := by linarith
    obtain ⟨k, _, hk⟩ := Finset.sum_pos_iff_of_nonneg (fun k _ => sq_nonneg (inner ℝ (u k) x)) |>.mp hsum_pos
    exact ⟨k, fun h0 => by simp [h0] at hk⟩
  · rintro ⟨k, hk⟩
    have hsum_pos : 0 < ∑ l : I, (inner ℝ (u l) x) ^ 2 :=
      Finset.sum_pos_iff_of_nonneg (fun l _ => sq_nonneg (inner ℝ (u l) x)) |>.mpr
        ⟨k, Finset.mem_univ k, sq_pos_of_ne_zero hk⟩
    have hlt_sq : ‖ConservedProjection.residual u x‖ ^ 2 < ‖x‖ ^ 2 := by linarith
    have hgt1 : (1 : ℝ) < (‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps) :=
      (one_lt_div hden).mpr (by linarith)
    calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ < Real.sqrt ((‖x‖ ^ 2 + D * eps) / (‖ConservedProjection.residual u x‖ ^ 2 + D * eps)) :=
          Real.sqrt_lt_sqrt zero_le_one hgt1

/-- **Common-Mode Property of Conservation-Optimal Families:**
Whenever a unit family `v` attains the conservation-indexed equiangular optimum
`∀ i ≠ j, ⟨v_i, v_j⟩ = (K ‖unifMean v‖² - 1) / (K - 1)`, its uniform mean `unifMean v` has
constant inner product `‖unifMean v‖²` with every class vector `v_i`. -/
theorem conservation_equiangular_mean_inner {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v)
    (hequi : ∀ i j : Fin K, i ≠ j →
      inner ℝ (v i) (v j) = ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1))
    (i : Fin K) :
    inner ℝ (unifMean v) (v i) = ‖unifMean v‖ ^ 2 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  conv_lhs => rw [unifMean_eq_inv_smul_sum]
  rw [real_inner_smul_left, sum_inner,
    ← Finset.add_sum_erase Finset.univ (fun j => inner ℝ (v j) (v i)) (Finset.mem_univ i),
    real_inner_self_eq_norm_sq, hv i, one_pow]
  have hoff : ∑ j ∈ Finset.univ.erase i, inner ℝ (v j) (v i) =
      ((K : ℝ) - 1) * (((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1)) := by
    have hcongr : ∑ j ∈ Finset.univ.erase i, inner ℝ (v j) (v i) =
        ∑ _j ∈ Finset.univ.erase i, (((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1)) :=
      Finset.sum_congr rfl fun j hj => hequi j i (Finset.mem_erase.mp hj).1
    rw [hcongr, Finset.sum_const, nsmul_eq_mul, erase_univ_card_real_local hK i]
  rw [hoff]
  field_simp [hKpos.ne', hKm1.ne']
  ring

/-- **Mean-Sink Removal on Conservation-Optimal Prototypes (`η ∈ (0, 1)`):**
For any conservation-optimal equiangular unit family with `0 < ‖unifMean v‖` and `‖unifMean v‖² < 1`,
removing the rank-1 normalized mean sink `u₀ = ‖unifMean v‖⁻¹ • unifMean v` from the self-dual
prototype `x = α • v_c` (`α > 0`, `c ≠ j`) amplifies its Pre-RMSNorm margin by exact factor
`√((α² + D ε) / (α² (1 - ‖unifMean v‖²) + D ε))` (recovering `1 / √(1 - η)` as `ε → 0⁺`). -/
theorem conserved_mean_sink_removal_prototype_gain {K : ℕ} (hK : 2 ≤ K) {v : Fin K → E}
    (hv : IsUnitFamily v)
    (hequi : ∀ i j : Fin K, i ≠ j →
      inner ℝ (v i) (v j) = ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1))
    (hm_pos : 0 < ‖unifMean v‖) (hη_lt1 : ‖unifMean v‖ ^ 2 < 1)
    {D eps α : ℝ} (hD : 0 < D) (heps : 0 < eps) (hα : 0 < α) {c j : Fin K} (hcj : c ≠ j) :
    let u₀ : Unit → E := fun _ => (‖unifMean v‖)⁻¹ • unifMean v
    PairedNormalizationRemainder.pure D eps (v c - v j) (ConservedProjection.residual u₀ (α • v c)) /
      PairedNormalizationRemainder.pure D eps (v c - v j) (α • v c) =
        Real.sqrt ((α ^ 2 + D * eps) / (α ^ 2 * (1 - ‖unifMean v‖ ^ 2) + D * eps)) := by
  intro u₀
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hu₀_norm : ‖u₀ ()‖ = 1 := by
    dsimp only [u₀]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm_pos), inv_mul_cancel₀ hm_pos.ne']
  have hu₀_orth : Orthonormal ℝ u₀ :=
    ⟨fun k => by cases k; exact hu₀_norm, fun {a b} hab => by cases a; cases b; exact absurd rfl hab⟩
  have hu₀_inner : ∀ i : Fin K, inner ℝ (u₀ ()) (v i) = ‖unifMean v‖ := fun i => by
    dsimp only [u₀]
    rw [real_inner_smul_left, conservation_equiangular_mean_inner hK hv hequi i]
    field_simp [hm_pos.ne']
  have hcomm : ∀ k : Unit, ∃ γ : ℝ, ∀ i : Fin K, inner ℝ (u₀ k) (v i) = γ := fun k => by
    cases k; exact ⟨‖unifMean v‖, hu₀_inner⟩
  have hm_ne : inner ℝ (v c - v j) (α • v c) ≠ 0 := by
    rw [real_inner_smul_right, inner_sub_left, real_inner_self_eq_norm_sq, hv c, one_pow,
      hequi j c hcj.symm]
    have hgap_pos : 0 < 1 - ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) := by
      have hdiv : ((K : ℝ) * ‖unifMean v‖ ^ 2 - 1) / ((K : ℝ) - 1) < 1 := by
        rw [div_lt_one hKm1]; nlinarith
      linarith
    exact (mul_pos hα hgap_pos).ne'
  rw [conservedProjection_common_mode_margin_gain u₀ hu₀_orth v hcomm D eps hD heps c j (α • v c) hm_ne]
  have hx_norm : ‖α • v c‖ ^ 2 = α ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hα, hv c, mul_one]
  have hres_norm : ‖ConservedProjection.residual u₀ (α • v c)‖ ^ 2 =
      α ^ 2 * (1 - ‖unifMean v‖ ^ 2) := by
    rw [ConservedProjection.residual_energy u₀ hu₀_orth (α • v c), hx_norm,
      Fintype.sum_unique, real_inner_smul_right, hu₀_inner c]
    ring
  rw [hx_norm, hres_norm]

end PreRMSNormSinkRemoval

/-! ## 6. Explicit Non-Vacuous Continuum Realization (`∀ K ≥ 2, ∀ η ∈ [0, 1]`) -/

section ContinuumRealization

/-- Unit all-ones axis `(1 / √K) ∑_j e_j` in `ℝ^K`, orthogonal to `canonicalSimplexETF K`. -/
noncomputable def uniformUnitAxis (K : ℕ) : EuclideanSpace ℝ (Fin K) :=
  (Real.sqrt (K : ℝ))⁻¹ • ∑ j : Fin K, EuclideanSpace.single j (1 : ℝ)

/-- Explicit conservation-indexed Simplex ETF family in `ℝ^K`:
`v_i(η) = √η • uniformUnitAxis K + √(1 - η) • canonicalSimplexETF K i`,
realizing every conservation index `η ∈ [0, 1]` for every `K ≥ 2`. -/
noncomputable def conservedSimplexETF (K : ℕ) (η : ℝ) (i : Fin K) : EuclideanSpace ℝ (Fin K) :=
  Real.sqrt η • uniformUnitAxis K + Real.sqrt (1 - η) • canonicalSimplexETF K i

private theorem inner_single_one_local {K : ℕ} (i j : Fin K) :
    inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)) =
      if i = j then (1 : ℝ) else 0 := by
  rw [EuclideanSpace.inner_single_left]
  simp [PiLp.single_apply]

private theorem inner_single_sum_ones_local {K : ℕ} (i : Fin K) :
    inner ℝ (EuclideanSpace.single i (1 : ℝ))
      (∑ j : Fin K, EuclideanSpace.single j (1 : ℝ)) = 1 := by
  rw [inner_sum]
  simp_rw [inner_single_one_local]
  simp

private theorem uniformUnitAxis_norm_sq {K : ℕ} (hK : 1 ≤ K) :
    ‖uniformUnitAxis K‖ ^ 2 = 1 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le hK
  rw [← real_inner_self_eq_norm_sq]
  unfold uniformUnitAxis
  rw [real_inner_smul_left, real_inner_smul_right, sum_inner]
  simp_rw [inner_single_sum_ones_local]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hsq : Real.sqrt (K : ℝ) * Real.sqrt (K : ℝ) = (K : ℝ) := Real.mul_self_sqrt hKpos.le
  field_simp [(Real.sqrt_pos.mpr hKpos).ne']
  linarith

private theorem uniformUnitAxis_inner_canonical {K : ℕ} (hK : 2 ≤ K) (i : Fin K) :
    inner ℝ (uniformUnitAxis K) (canonicalSimplexETF K i) = 0 := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  unfold uniformUnitAxis canonicalSimplexETF
  rw [real_inner_smul_left, real_inner_smul_right, inner_sub_right, real_inner_smul_right,
    sum_inner, sum_inner]
  have hsum_single : ∑ x : Fin K,
      inner ℝ (EuclideanSpace.single x (1 : ℝ)) (EuclideanSpace.single i (1 : ℝ)) = 1 := by
    rw [Finset.sum_congr rfl fun x _ => inner_single_one_local x i]
    simp
  have hsum_ones : ∑ x : Fin K,
      inner ℝ (EuclideanSpace.single x (1 : ℝ))
        (∑ j : Fin K, EuclideanSpace.single j (1 : ℝ)) = (K : ℝ) := by
    rw [Finset.sum_congr rfl fun x _ => inner_single_sum_ones_local x,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  rw [hsum_single, hsum_ones, inv_mul_cancel₀ hKpos.ne', sub_self, mul_zero, mul_zero]

/-- For every `K ≥ 2` and `η ∈ [0, 1]`, `conservedSimplexETF K η` is a unit family. -/
theorem conservedSimplexETF_isUnitFamily {K : ℕ} (hK : 2 ≤ K) {η : ℝ} (hη0 : 0 ≤ η)
    (hη1 : η ≤ 1) :
    IsUnitFamily (conservedSimplexETF K η) := by
  intro i
  have hsq : ‖conservedSimplexETF K η i‖ ^ 2 = 1 := by
    unfold conservedSimplexETF
    rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right,
      uniformUnitAxis_inner_canonical hK i, norm_smul, norm_smul, Real.norm_eq_abs,
      Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, Real.sq_sqrt hη0,
      Real.sq_sqrt (sub_nonneg.mpr hη1), uniformUnitAxis_norm_sq (by omega),
      (canonicalSimplexETF_isSimplexETF hK).1 i]
    ring
  nlinarith [norm_nonneg (conservedSimplexETF K η i)]

/-- For every `K ≥ 2` and `0 ≤ η`, `conservedSimplexETF K η` has exact conservation index `η`. -/
theorem conservedSimplexETF_unifMean_norm_sq {K : ℕ} (hK : 2 ≤ K) {η : ℝ} (hη0 : 0 ≤ η) :
    ‖unifMean (conservedSimplexETF K η)‖ ^ 2 = η := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hmean : unifMean (conservedSimplexETF K η) = Real.sqrt η • uniformUnitAxis K := by
    rw [unifMean_eq_inv_smul_sum]
    unfold conservedSimplexETF
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Finset.smul_sum, canonicalSimplexETF_sum_zero hK, smul_zero, add_zero,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, smul_smul,
      inv_mul_cancel₀ hKpos.ne', one_mul]
  rw [hmean, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, Real.sq_sqrt hη0,
    uniformUnitAxis_norm_sq (by omega), mul_one]

/-- Exact off-diagonal Gram entry of `conservedSimplexETF K η`: `(K η - 1) / (K - 1)`. -/
theorem conservedSimplexETF_inner_offdiag {K : ℕ} (hK : 2 ≤ K) {η : ℝ} (hη0 : 0 ≤ η)
    (hη1 : η ≤ 1) {i j : Fin K} (hij : i ≠ j) :
    inner ℝ (conservedSimplexETF K η i) (conservedSimplexETF K η j) =
      ((K : ℝ) * η - 1) / ((K : ℝ) - 1) := by
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  unfold conservedSimplexETF
  rw [inner_add_left, inner_add_right, inner_add_right,
    real_inner_smul_left, real_inner_smul_right,
    real_inner_smul_left, real_inner_smul_right,
    real_inner_smul_left, real_inner_smul_right,
    real_inner_smul_left, real_inner_smul_right,
    uniformUnitAxis_inner_canonical hK j,
    real_inner_comm (uniformUnitAxis K) (canonicalSimplexETF K i),
    uniformUnitAxis_inner_canonical hK i,
    real_inner_self_eq_norm_sq, uniformUnitAxis_norm_sq (by omega),
    (canonicalSimplexETF_isSimplexETF hK).2 i j hij]
  have h1 : Real.sqrt η * (Real.sqrt η * 1) = η := by
    rw [mul_one, Real.mul_self_sqrt hη0]
  have h2 : Real.sqrt (1 - η) * (Real.sqrt (1 - η) * simplexCoherence K) =
      (1 - η) * simplexCoherence K := by
    rw [← mul_assoc, Real.mul_self_sqrt (sub_nonneg.mpr hη1)]
  rw [h1, h2]
  unfold simplexCoherence
  field_simp [hKm1.ne']
  ring

/-- **Non-Vacuous Continuum Attainment (InfoNCE):**
For every `K ≥ 2`, `β > 0`, and `η ∈ [0, 1]`, `conservedSimplexETF K η` attains
`infoNCEConservationFloor K β η` identically. -/
theorem conservedSimplexETF_attains_infonce_floor {K : ℕ} (hK : 2 ≤ K) {β η : ℝ}
    (hβ : 0 < β) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    infoNCELoss β (conservedSimplexETF K η) (conservedSimplexETF K η) =
      infoNCEConservationFloor K β η := by
  have hunit := conservedSimplexETF_isUnitFamily hK hη0 hη1
  have hmean := conservedSimplexETF_unifMean_norm_sq hK hη0
  have h := (infonce_conservation_eq_iff hK hβ hunit).mpr fun i j hij => by
    rw [hmean]
    exact conservedSimplexETF_inner_offdiag hK hη0 hη1 hij
  rwa [hmean] at h

/-- **Non-Vacuous Continuum Attainment (Certified Radius):**
For every `K ≥ 2`, `α > 0`, and `η ∈ [0, 1]`, `conservedSimplexETF K η` attains the exact
conservation-indexed worst-class radius ceiling `α √(1 - η) simplexRadius K`. -/
theorem conservedSimplexETF_attains_radius_ceiling {K : ℕ} (hK : 2 ≤ K) {α η : ℝ}
    (hα : 0 < α) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    worstClassRadius hK (conservedSimplexETF K η) α =
      α * Real.sqrt (1 - η) * simplexRadius K := by
  have hunit := conservedSimplexETF_isUnitFamily hK hη0 hη1
  have hmean := conservedSimplexETF_unifMean_norm_sq hK hη0
  have h := (worstClassRadius_conservation_ceiling_eq_iff hK hunit hα).mpr fun i j hij => by
    rw [hmean]
    exact conservedSimplexETF_inner_offdiag hK hη0 hη1 hij
  rwa [hmean] at h

/-- At `η = 1 / K`, `conservedSimplexETF K (1 / K)` is an explicit orthonormal basis in `ℝ^K`,
certifying non-vacuous attainment of the nonnegative-orthant InfoNCE floor. -/
theorem conservedSimplexETF_orthonormal_at_inv_card {K : ℕ} (hK : 2 ≤ K) :
    Orthonormal ℝ (conservedSimplexETF K (K : ℝ)⁻¹) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_one_le (by omega)
  have hη0 : (0 : ℝ) ≤ (K : ℝ)⁻¹ := inv_nonneg.mpr hKpos.le
  have hη1 : (K : ℝ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by exact_mod_cast (show 1 ≤ K by omega))
  refine ⟨conservedSimplexETF_isUnitFamily hK hη0 hη1, fun {i j} hij => ?_⟩
  dsimp only
  rw [conservedSimplexETF_inner_offdiag hK hη0 hη1 hij, mul_inv_cancel₀ hKpos.ne', sub_self,
    zero_div]

end ContinuumRealization

end AtlasWhitebox.Superposition.ConservationInfoNCENeuralCollapse
