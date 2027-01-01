import Mathlib
import AtlasWhitebox.Superposition.TopKRouterPolytope
import VerificationKernel.Kernel.Consumer.SoftmaxIdentity

/-!
# Softmax, LogSumExp Tropical Sandwiches & Top-1 / Top-`k` Mass Concentration

Defines temperature-`β` `softmax`, `logSumExp`, and `hypersimplexLSE`, proves the exact
LogSumExp–Max and hypersimplex `powersetCard k` tropical sandwiches and `β → ∞` limits, and
proves multiplicity-tight Top-1 `ℓ₁` and general Top-`k` mass concentration bounds with exact
zero-slack attainment via `VerificationKernel.Kernel.Consumer.SoftmaxIdentity` (`SoftmaxShare`).
-/

namespace AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TopKRouterPolytope

section SoftmaxAndLSE

variable {ι : Type*} [Fintype ι]

/-- Inverse-temperature-`β` softmax distribution on a finite index set `ι`. -/
noncomputable def softmax (β : ℝ) (z : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (β * z i) / ∑ j : ι, Real.exp (β * z j)

/-- Inverse-temperature-`β` LogSumExp tropical smoothing `β⁻¹ * log (∑_i exp (β * z i))`. -/
noncomputable def logSumExp (β : ℝ) (z : ι → ℝ) : ℝ :=
  β⁻¹ * Real.log (∑ i : ι, Real.exp (β * z i))

/-- Inverse-temperature-`β` `k`-th elementary symmetric tropical smoothing over the hypersimplex
`Δ(k, ι)`: `β⁻¹ * log (∑_{|T| = k} exp (β * ∑_{i ∈ T} z i))`. -/
noncomputable def hypersimplexLSE [DecidableEq ι] (k : ℕ) (β : ℝ) (z : ι → ℝ) : ℝ :=
  β⁻¹ * Real.log (∑ T ∈ (Finset.univ : Finset ι).powersetCard k, Real.exp (β * ∑ i ∈ T, z i))

theorem softmax_denom_pos [Nonempty ι] (β : ℝ) (z : ι → ℝ) :
    0 < ∑ j : ι, Real.exp (β * z j) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (β * z j)) Finset.univ_nonempty

theorem softmax_pos [Nonempty ι] (β : ℝ) (z : ι → ℝ) (i : ι) :
    0 < softmax β z i :=
  div_pos (Real.exp_pos (β * z i)) (softmax_denom_pos β z)

theorem softmax_sum_one [Nonempty ι] (β : ℝ) (z : ι → ℝ) :
    ∑ i : ι, softmax β z i = 1 := by
  unfold softmax; rw [← Finset.sum_div]; exact div_self (softmax_denom_pos β z).ne'

theorem softmax_le_one [Nonempty ι] (β : ℝ) (z : ι → ℝ) (i : ι) :
    softmax β z i ≤ 1 := by
  unfold softmax; rw [div_le_one (softmax_denom_pos β z)]
  exact Finset.single_le_sum (fun j _ => (Real.exp_pos (β * z j)).le) (Finset.mem_univ i)

theorem softmax_shift_invariant [Nonempty ι] (β c : ℝ) (z : ι → ℝ) (i : ι) :
    softmax β (fun j => z j + c) i = softmax β z i := by
  unfold softmax
  have hterm : ∀ j : ι, Real.exp (β * (z j + c)) = Real.exp (β * z j) * Real.exp (β * c) :=
    fun j => by rw [mul_add, Real.exp_add]
  simp_rw [hterm, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos (β * c)).ne'

theorem log_softmax [Nonempty ι] (β : ℝ) (z : ι → ℝ) (i : ι) :
    Real.log (softmax β z i) = β * z i - Real.log (∑ j : ι, Real.exp (β * z j)) := by
  unfold softmax
  rw [Real.log_div (Real.exp_pos _).ne' (softmax_denom_pos β z).ne', Real.log_exp]

private theorem finset_lse_sandwich {α : Type*} (s : Finset α) (f : α → ℝ) {a₀ : α}
    (ha₀ : a₀ ∈ s) (hmax : ∀ a ∈ s, f a ≤ f a₀) {β : ℝ} (hβ : 0 < β) :
    f a₀ ≤ β⁻¹ * Real.log (∑ a ∈ s, Real.exp (β * f a)) ∧
      β⁻¹ * Real.log (∑ a ∈ s, Real.exp (β * f a)) ≤ f a₀ + Real.log (s.card : ℝ) / β := by
  have hs_pos : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨a₀, ha₀⟩)
  have hden_pos : 0 < ∑ a ∈ s, Real.exp (β * f a) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨a₀, ha₀⟩
  constructor
  · have hle : Real.exp (β * f a₀) ≤ ∑ a ∈ s, Real.exp (β * f a) :=
      Finset.single_le_sum (f := fun a => Real.exp (β * f a)) (fun _ _ => (Real.exp_pos _).le) ha₀
    have hlog : β * f a₀ ≤ Real.log (∑ a ∈ s, Real.exp (β * f a)) := by
      rw [← Real.log_exp (β * f a₀)]; exact Real.log_le_log (Real.exp_pos _) hle
    calc f a₀ = β⁻¹ * (β * f a₀) := by field_simp [hβ.ne']
      _ ≤ β⁻¹ * Real.log (∑ a ∈ s, Real.exp (β * f a)) :=
          mul_le_mul_of_nonneg_left hlog (inv_nonneg.mpr hβ.le)
  · have hsum_le : ∑ a ∈ s, Real.exp (β * f a) ≤ (s.card : ℝ) * Real.exp (β * f a₀) := by
      calc ∑ a ∈ s, Real.exp (β * f a)
          ≤ ∑ _a ∈ s, Real.exp (β * f a₀) :=
            Finset.sum_le_sum fun a ha => Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hmax a ha) hβ.le)
        _ = (s.card : ℝ) * Real.exp (β * f a₀) := by simp
    have hlog : Real.log (∑ a ∈ s, Real.exp (β * f a)) ≤ Real.log (s.card : ℝ) + β * f a₀ := by
      calc Real.log (∑ a ∈ s, Real.exp (β * f a))
          ≤ Real.log ((s.card : ℝ) * Real.exp (β * f a₀)) := Real.log_le_log hden_pos hsum_le
        _ = Real.log (s.card : ℝ) + β * f a₀ := by
            rw [Real.log_mul hs_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
    calc β⁻¹ * Real.log (∑ a ∈ s, Real.exp (β * f a))
        ≤ β⁻¹ * (Real.log (s.card : ℝ) + β * f a₀) :=
          mul_le_mul_of_nonneg_left hlog (inv_nonneg.mpr hβ.le)
      _ = f a₀ + Real.log (s.card : ℝ) / β := by field_simp [hβ.ne']; ring

/-- **Exact LogSumExp–Max Tropical Sandwich:**
For `β > 0` and `M = max_i z_i`, `M ≤ logSumExp β z ≤ M + log |ι| / β`. -/
theorem logSumExp_sandwich [Nonempty ι] {β : ℝ} (hβ : 0 < β) (z : ι → ℝ) :
    let M := Finset.univ.sup' Finset.univ_nonempty z
    M ≤ logSumExp β z ∧ logSumExp β z ≤ M + Real.log (Fintype.card ι : ℝ) / β := by
  intro M
  obtain ⟨i₀, hi₀_mem, hi₀⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty z
  have h := finset_lse_sandwich Finset.univ z hi₀_mem
    (fun i hi => hi₀ ▸ Finset.le_sup' z hi) hβ
  simpa [logSumExp, M, hi₀] using h

/-- **Exact Upper-Bound Equality Characterization:**
`logSumExp β z = M + log |ι| / β` if and only if `z` is constant (`∀ i, z i = M`). -/
theorem logSumExp_eq_upper_iff_const [Nonempty ι] {β : ℝ} (hβ : 0 < β) (z : ι → ℝ) :
    let M := Finset.univ.sup' Finset.univ_nonempty z
    logSumExp β z = M + Real.log (Fintype.card ι : ℝ) / β ↔ ∀ i : ι, z i = M := by
  intro M
  have hden_pos : 0 < ∑ i : ι, Real.exp (β * z i) := softmax_denom_pos β z
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  constructor
  · intro heq
    have hlog_eq : Real.log (∑ i : ι, Real.exp (β * z i)) =
        Real.log ((Fintype.card ι : ℝ) * Real.exp (β * M)) := by
      rw [Real.log_mul hN_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
      unfold logSumExp at heq
      have hmul := congrArg (fun t => β * t) heq
      have h1 : β * (β⁻¹ * Real.log (∑ i : ι, Real.exp (β * z i))) =
          Real.log (∑ i : ι, Real.exp (β * z i)) := by field_simp [hβ.ne']
      have h2 : β * (M + Real.log (Fintype.card ι : ℝ) / β) =
          Real.log (Fintype.card ι : ℝ) + β * M := by field_simp [hβ.ne']; ring
      linarith
    have hsum_eq : ∑ i : ι, Real.exp (β * z i) = ∑ _i : ι, Real.exp (β * M) := by
      simpa using Real.log_injOn_pos (Set.mem_Ioi.mpr hden_pos)
        (Set.mem_Ioi.mpr (mul_pos hN_pos (Real.exp_pos _))) hlog_eq
    have hpt := (Finset.sum_eq_sum_iff_of_le fun i _ =>
      Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (Finset.le_sup' z (Finset.mem_univ i)) hβ.le)).mp hsum_eq
    exact fun i => mul_left_cancel₀ hβ.ne' (Real.exp_injective (hpt i (Finset.mem_univ i)))
  · intro hconst
    unfold logSumExp
    have hsum : ∑ i : ι, Real.exp (β * z i) = (Fintype.card ι : ℝ) * Real.exp (β * M) := by simp [hconst]
    rw [hsum, Real.log_mul hN_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
    field_simp [hβ.ne']; ring

/-- Tropical limit: `logSumExp β z → max_i z_i` as `β → ∞`. -/
theorem logSumExp_tendsto_max [Nonempty ι] (z : ι → ℝ) :
    Filter.Tendsto (fun β : ℝ => logSumExp β z) Filter.atTop
      (nhds (Finset.univ.sup' Finset.univ_nonempty z)) := by
  let M := Finset.univ.sup' Finset.univ_nonempty z
  have hupper : Filter.Tendsto (fun β : ℝ => M + Real.log (Fintype.card ι : ℝ) / β)
      Filter.atTop (nhds M) := by
    simpa [add_zero] using (tendsto_const_nhds (x := M)).add
      ((tendsto_const_nhds (x := Real.log (Fintype.card ι : ℝ))).div_atTop Filter.tendsto_id)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hupper ?_ ?_
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with β hβ; exact (logSumExp_sandwich hβ z).1
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with β hβ; exact (logSumExp_sandwich hβ z).2

/-- **Hypersimplex `powersetCard k` Tropical Sandwich on `TopKCone W S`:**
For any `x ∈ TopKCone W S` and `β > 0`, the `k`-th elementary symmetric LogSumExp
`hypersimplexLSE S.card β (⟨W ·, x⟩)` sandwiches the exact Top-`k` sum `∑_{i ∈ S} ⟨W_i, x⟩`
with additive slack at most `log (|ι|.choose |S|) / β`. -/
theorem hypersimplexLSE_sandwich [DecidableEq ι] {V : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] (W : ι → V) (S : Finset ι) {x : V} (hx : x ∈ TopKCone W S)
    {β : ℝ} (hβ : 0 < β) :
    let z : ι → ℝ := fun i => inner ℝ (W i) x
    (∑ i ∈ S, z i) ≤ hypersimplexLSE S.card β z ∧
      hypersimplexLSE S.card β z ≤
        (∑ i ∈ S, z i) + Real.log ((Fintype.card ι).choose S.card : ℝ) / β := by
  intro z
  let P : Finset (Finset ι) := (Finset.univ : Finset ι).powersetCard S.card
  have hS_mem : S ∈ P := Finset.mem_powersetCard.mpr ⟨Finset.subset_univ S, rfl⟩
  have hmax : ∀ T ∈ P, ∑ j ∈ T, z j ≤ ∑ i ∈ S, z i := fun T hT => by
    by_cases hEq : T = S
    · subst hEq; exact le_rfl
    · exact ((mem_topKCone_iff_hypersimplex_normal W S x).mp hx T (Finset.mem_powersetCard.mp hT).2 hEq).le
  have h := finset_lse_sandwich P (fun T => ∑ i ∈ T, z i) hS_mem hmax hβ
  simpa [hypersimplexLSE, P, Finset.card_powersetCard] using h

/-- Tropical limit of the hypersimplex smoothing on `TopKCone W S` as `β → ∞`. -/
theorem hypersimplexLSE_tendsto [DecidableEq ι] {V : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] (W : ι → V) (S : Finset ι) {x : V} (hx : x ∈ TopKCone W S) :
    Filter.Tendsto (fun β : ℝ => hypersimplexLSE S.card β (fun i => inner ℝ (W i) x))
      Filter.atTop (nhds (∑ i ∈ S, inner ℝ (W i) x)) := by
  let M := ∑ i ∈ S, inner ℝ (W i) x
  have hupper : Filter.Tendsto
      (fun β : ℝ => M + Real.log ((Fintype.card ι).choose S.card : ℝ) / β)
      Filter.atTop (nhds M) := by
    simpa [add_zero] using (tendsto_const_nhds (x := M)).add
      ((tendsto_const_nhds (x := Real.log ((Fintype.card ι).choose S.card : ℝ))).div_atTop
        Filter.tendsto_id)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hupper ?_ ?_
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with β hβ; exact (hypersimplexLSE_sandwich W S hx hβ).1
  · filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with β hβ; exact (hypersimplexLSE_sandwich W S hx hβ).2

end SoftmaxAndLSE

section MassConcentration

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Standard basis one-hot vector `e_{i₀}` on `ι`. -/
def oneHot (i₀ i : ι) : ℝ :=
  if i = i₀ then 1 else 0

/-- `ℓ₁` distance `∑_i |p i - q i|` on `ι → ℝ`. -/
def l1Dist (p q : ι → ℝ) : ℝ :=
  ∑ i : ι, |p i - q i|

omit [DecidableEq ι] in
theorem l1Dist_nonneg (p q : ι → ℝ) : 0 ≤ l1Dist p q :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

/-- **Exact Top-1 `ℓ₁` Identity:** For any softmax vector `p = softmax β z`,
`‖p - e_{i₀}‖₁ = 2 (1 - p i₀)`. -/
theorem softmax_l1_oneHot_eq [Nonempty ι] (β : ℝ) (z : ι → ℝ) (i₀ : ι) :
    l1Dist (softmax β z) (oneHot i₀) = 2 * (1 - softmax β z i₀) := by
  unfold l1Dist
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
  have hi₀ : |softmax β z i₀ - oneHot i₀ i₀| = 1 - softmax β z i₀ := by
    simp only [oneHot, ↓reduceIte]
    rw [abs_of_nonpos (sub_nonpos.mpr (softmax_le_one β z i₀))]; ring
  have hrest : ∑ j ∈ Finset.univ.erase i₀, |softmax β z j - oneHot i₀ j| =
      ∑ j ∈ Finset.univ.erase i₀, softmax β z j :=
    Finset.sum_congr rfl fun j hj => by
      simp only [oneHot, (Finset.mem_erase.mp hj).1, ↓reduceIte, sub_zero]
      exact abs_of_pos (softmax_pos β z j)
  have hsum_rest : ∑ j ∈ Finset.univ.erase i₀, softmax β z j = 1 - softmax β z i₀ := by
    have htot := softmax_sum_one β z
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)] at htot; linarith
  rw [hi₀, hrest, hsum_rest]; ring

/-- **Multiplicity-Tight Top-1 Probability Lower Bound:**
If `Δ ≤ z i₀ - z j` for every `j ≠ i₀` and `0 ≤ β`, then
`exp (β * Δ) / ((N - 1) + exp (β * Δ)) ≤ softmax β z i₀`. -/
theorem softmax_top1_ge [Nonempty ι] {β Δ : ℝ} (hβ : 0 ≤ β) (z : ι → ℝ) (i₀ : ι)
    (hgap : ∀ j : ι, j ≠ i₀ → Δ ≤ z i₀ - z j) :
    Real.exp (β * Δ) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) ≤ softmax β z i₀ := by
  have hN1_nonneg : (0 : ℝ) ≤ (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := Nat.one_le_cast.mpr Fintype.card_pos; linarith
  have hcard_erase : ((Finset.univ.erase i₀).card : ℝ) = (Fintype.card ι : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ,
      Nat.cast_sub Fintype.card_pos, Nat.cast_one]
  have hrest_le : ∑ j ∈ Finset.univ.erase i₀, Real.exp (β * z j) ≤
      ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (z i₀ - Δ)) := by
    calc ∑ j ∈ Finset.univ.erase i₀, Real.exp (β * z j)
        ≤ ∑ _j ∈ Finset.univ.erase i₀, Real.exp (β * (z i₀ - Δ)) :=
          Finset.sum_le_sum fun j hj => Real.exp_le_exp.mpr
            (mul_le_mul_of_nonneg_left (by linarith [hgap j (Finset.mem_erase.mp hj).1]) hβ)
      _ = ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (z i₀ - Δ)) := by
          rw [Finset.sum_const, nsmul_eq_mul, hcard_erase]
  have hden_le : ∑ j : ι, Real.exp (β * z j) ≤
      Real.exp (β * z i₀) + ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (z i₀ - Δ)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]; linarith
  have hrhs_pos : 0 < ((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ) := by
    linarith [Real.exp_pos (β * Δ)]
  have hexp_split : Real.exp (β * (z i₀ - Δ)) * Real.exp (β * Δ) = Real.exp (β * z i₀) := by
    rw [← Real.exp_add]; congr 1; ring
  unfold softmax
  rw [div_le_div_iff₀ hrhs_pos (softmax_denom_pos β z)]
  have hmul := mul_le_mul_of_nonneg_left hden_le (Real.exp_pos (β * Δ)).le
  calc Real.exp (β * Δ) * ∑ j : ι, Real.exp (β * z j)
      ≤ Real.exp (β * Δ) * Real.exp (β * z i₀) +
          ((Fintype.card ι : ℝ) - 1) * (Real.exp (β * (z i₀ - Δ)) * Real.exp (β * Δ)) := by linarith
    _ = Real.exp (β * z i₀) * (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) := by
        rw [hexp_split]; ring

/-- **Multiplicity-Tight Top-1 `ℓ₁` Upper Bound:**
`‖A_β(z) - e_{i₀}‖₁ ≤ 2 (N - 1) / ((N - 1) + exp (β * Δ))`. -/
theorem softmax_l1_oneHot_le [Nonempty ι] {β Δ : ℝ} (hβ : 0 ≤ β) (z : ι → ℝ) (i₀ : ι)
    (hgap : ∀ j : ι, j ≠ i₀ → Δ ≤ z i₀ - z j) :
    l1Dist (softmax β z) (oneHot i₀) ≤
      2 * ((Fintype.card ι : ℝ) - 1) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) := by
  rw [softmax_l1_oneHot_eq]
  have hge := softmax_top1_ge hβ z i₀ hgap
  have hN1_nonneg : (0 : ℝ) ≤ (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := Nat.one_le_cast.mpr Fintype.card_pos; linarith
  have hrhs_pos : 0 < ((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ) := by
    linarith [Real.exp_pos (β * Δ)]
  have hsub : 2 * (1 - Real.exp (β * Δ) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ))) =
      2 * ((Fintype.card ι : ℝ) - 1) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) := by
    field_simp [hrhs_pos.ne']; ring
  linarith

/-- Uniform runner-up tie configuration: `z i₀ = u` and `z j = u - Δ` for all `j ≠ i₀`. -/
def uniformTieLogits (i₀ : ι) (u Δ : ℝ) (j : ι) : ℝ :=
  if j = i₀ then u else u - Δ

/-- **Exact Tie Attainment via `SoftmaxShare.multiplicity_softmax_share`:**
At `uniformTieLogits i₀ u Δ` with `1 < |ι|`, `softmax β z i₀` equals the exact
`SoftmaxShare.multiplicity_softmax_share` closed form `1 / (1 + (N - 1) exp(-β Δ))`
`= exp(β Δ) / ((N - 1) + exp(β Δ))`. -/
theorem softmax_top1_tie_eq (hcard : 1 < Fintype.card ι) (β u Δ : ℝ) (i₀ : ι) :
    softmax β (uniformTieLogits i₀ u Δ) i₀ =
      1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ))) ∧
    softmax β (uniformTieLogits i₀ u Δ) i₀ =
      Real.exp (β * Δ) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) := by
  have hN1_pos : (0 : ℝ) < (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast hcard
    linarith
  have hcard_erase : ((Finset.univ.erase i₀).card : ℝ) = (Fintype.card ι : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ,
      Nat.cast_sub (Nat.le_of_lt hcard), Nat.cast_one]
  have hden : ∑ j : ι, Real.exp (β * uniformTieLogits i₀ u Δ j) =
      ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (u - Δ)) + Real.exp (β * u) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    have hrest : ∑ j ∈ Finset.univ.erase i₀, Real.exp (β * uniformTieLogits i₀ u Δ j) =
        ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (u - Δ)) := by
      rw [Finset.sum_congr rfl (g := fun _ => Real.exp (β * (u - Δ)))
        fun j hj => by simp [uniformTieLogits, (Finset.mem_erase.mp hj).1],
        Finset.sum_const, nsmul_eq_mul, hcard_erase]
    rw [hrest]; simp only [uniformTieLogits, ↓reduceIte]; ring
  have hshare := VerificationKernel.Mechanics.Recovered.SoftmaxShare.multiplicity_softmax_share
    (β * (u - Δ)) (β * u) ((Fintype.card ι : ℝ) - 1) hN1_pos
  rw [show β * (u - Δ) - β * u = -(β * Δ) by ring] at hshare
  have h1 : softmax β (uniformTieLogits i₀ u Δ) i₀ =
      1 / (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ))) := by
    unfold softmax; rw [hden]; simpa [uniformTieLogits] using hshare
  refine ⟨h1, ?_⟩
  rw [h1, div_eq_div_iff (by positivity : (0 : ℝ) < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ))).ne'
    (by positivity : (0 : ℝ) < ((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)).ne']
  have hexp_mul : Real.exp (-(β * Δ)) * Real.exp (β * Δ) = 1 := by rw [← Real.exp_add]; simp
  linear_combination ((Fintype.card ι : ℝ) - 1) * hexp_mul.symm

/-- **Exact `ℓ₁` Bound Attainment at Uniform Runner-Up Tie:**
`‖A_β(z_tie) - e_{i₀}‖₁ = 2 (N - 1) / ((N - 1) + exp (β * Δ))` with zero slack. -/
theorem softmax_l1_oneHot_tie_eq (hcard : 1 < Fintype.card ι) (β u Δ : ℝ) (i₀ : ι) :
    l1Dist (softmax β (uniformTieLogits i₀ u Δ)) (oneHot i₀) =
      2 * ((Fintype.card ι : ℝ) - 1) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) := by
  haveI : Nonempty ι := Fintype.card_pos_iff.mp (Nat.zero_lt_of_lt hcard)
  rw [softmax_l1_oneHot_eq, (softmax_top1_tie_eq hcard β u Δ i₀).2]
  have hN1_pos : (0 : ℝ) < (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast hcard
    linarith
  field_simp [(by positivity : (0 : ℝ) < ((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)).ne']; ring

/-- **Generalized Top-`k` Softmax Mass Concentration:**
For any nonempty subset `S` with margin `Δ ≤ z i - z j` (`i ∈ S, j ∉ S`) and `0 ≤ β`,
`∑_{i ∈ S} softmax β z i ≥ k / (k + (N - k) exp(-β Δ))`. -/
theorem softmax_topk_mass_ge {β Δ : ℝ} (hβ : 0 ≤ β) (z : ι → ℝ) (S : Finset ι)
    (hS : S.Nonempty) (hgap : ∀ i ∈ S, ∀ j ∉ S, Δ ≤ z i - z j) :
    (S.card : ℝ) / ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) ≤
      ∑ i ∈ S, softmax β z i := by
  obtain ⟨i_min, hi_min_mem, hi_min_eq⟩ := Finset.exists_mem_eq_inf' hS z
  let A : ℝ := ∑ i ∈ S, Real.exp (β * z i)
  let B : ℝ := ∑ j ∈ Sᶜ, Real.exp (β * z j)
  let E : ℝ := Real.exp (β * z i_min)
  have hE_pos : 0 < E := Real.exp_pos _
  have hA_ge : (S.card : ℝ) * E ≤ A := by
    calc (S.card : ℝ) * E = ∑ _i ∈ S, E := by simp
      _ ≤ ∑ i ∈ S, Real.exp (β * z i) := Finset.sum_le_sum fun i hi =>
          Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hi_min_eq ▸ Finset.inf'_le z hi) hβ)
  have hB_le : B ≤ (Sᶜ.card : ℝ) * E * Real.exp (-(β * Δ)) := by
    calc B ≤ ∑ _j ∈ Sᶜ, E * Real.exp (-(β * Δ)) := Finset.sum_le_sum fun j hj => by
          have hle : z j ≤ z i_min - Δ := by linarith [hgap i_min hi_min_mem j (Finset.mem_compl.mp hj)]
          have hmul : β * z j ≤ β * z i_min + -(β * Δ) := by
            linarith [mul_le_mul_of_nonneg_left hle hβ]
          rw [← Real.exp_add]; exact Real.exp_le_exp.mpr hmul
      _ = (Sᶜ.card : ℝ) * E * Real.exp (-(β * Δ)) := by simp [mul_assoc]
  have hA_pos : 0 < A := Finset.sum_pos (fun _ _ => Real.exp_pos _) hS
  have hB_nonneg : 0 ≤ B := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  have hS_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS)
  have hmass_eq : ∑ i ∈ S, softmax β z i = A / (A + B) := by
    unfold softmax; rw [← Finset.sum_div, ← Finset.sum_add_sum_compl S]
  rw [hmass_eq, div_le_div_iff₀ (by positivity) (by linarith)]
  have hcross := mul_le_mul hA_ge hB_le hB_nonneg (by positivity)
  have hcancel : (S.card : ℝ) * B ≤ A * ((Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) :=
    le_of_mul_le_mul_left (by linarith) hE_pos
  linarith

/-- **Generalized Top-`k` Tail Upper Bound:**
`1 - ∑_{i ∈ S} softmax β z i ≤ (N - k) exp(-β Δ) / (k + (N - k) exp(-β Δ))`. -/
theorem softmax_topk_tail_le {β Δ : ℝ} (hβ : 0 ≤ β) (z : ι → ℝ) (S : Finset ι)
    (hS : S.Nonempty) (hgap : ∀ i ∈ S, ∀ j ∉ S, Δ ≤ z i - z j) :
    1 - ∑ i ∈ S, softmax β z i ≤
      ((Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) /
        ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) := by
  have hge := softmax_topk_mass_ge hβ z S hS hgap
  have hS_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS)
  have hden_pos : 0 < (S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ)) := by positivity
  have hsub : 1 - (S.card : ℝ) / ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) =
      ((Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) /
        ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) := by
    field_simp [hden_pos.ne']; ring
  linarith

/-- Two-level Top-`k` uniform split: `z i = u` for `i ∈ S` and `z j = u - Δ` for `j ∉ S`. -/
def uniformTopKLogits (S : Finset ι) (u Δ : ℝ) (i : ι) : ℝ :=
  if i ∈ S then u else u - Δ

/-- **Exact Attainment of Top-`k` Mass & Tail Bounds at `uniformTopKLogits`:**
Both `softmax_topk_mass_ge` and `softmax_topk_tail_le` hold with exact equality. -/
theorem softmax_topk_tie_eq (S : Finset ι) (hS : S.Nonempty) (β u Δ : ℝ) :
    ∑ i ∈ S, softmax β (uniformTopKLogits S u Δ) i =
      (S.card : ℝ) / ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) := by
  have hA : ∑ i ∈ S, Real.exp (β * uniformTopKLogits S u Δ i) = (S.card : ℝ) * Real.exp (β * u) := by
    rw [Finset.sum_congr rfl (g := fun _ => Real.exp (β * u))
      fun i hi => by simp [uniformTopKLogits, hi]]; simp
  have hB : ∑ j ∈ Sᶜ, Real.exp (β * uniformTopKLogits S u Δ j) =
      (Sᶜ.card : ℝ) * Real.exp (β * u) * Real.exp (-(β * Δ)) := by
    rw [Finset.sum_congr rfl (g := fun _ => Real.exp (β * u) * Real.exp (-(β * Δ))) fun j hj => by
      simp only [uniformTopKLogits, Finset.mem_compl.mp hj, ↓reduceIte]
      rw [← Real.exp_add]; congr 1; ring]
    simp [mul_assoc]
  have hden : ∑ j : ι, Real.exp (β * uniformTopKLogits S u Δ j) =
      ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) * Real.exp (β * u) := by
    rw [← Finset.sum_add_sum_compl S, hA, hB]; ring
  unfold softmax
  rw [← Finset.sum_div, hA, hden]
  have hS_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS)
  field_simp [(by positivity : 0 < (S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))).ne',
    (Real.exp_pos (β * u)).ne']

end MassConcentration

end AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
