import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition.ShiftBiasAndMatrix

/-!
# Normalized Top-`k` MoE Router Convexity-vs-Bias Dichotomy

Analyzes pre-norm Top-`k` MoE routers `r_i(x) = b_i + ⟨W_i, x / σ(x)⟩`
(`σ(x) = √(ε + ‖x‖² / D)`):
- `normRouterScore_antipodal_sum` / `normRouterScore_antipodal_diff`: antipodal probing isolates
  the post-norm bias `2 b_i` and cancels `W_i` and `σ(x)`.
- `normTopKRegion_eq_topKCone_of_uniform_bias`, `normTopKRegion_convex_of_nonpos_bias_gap`, and
  `normTopKRegion_eq_univ_of_large_bias`: exact uniform-bias cone preservation, non-positive
  bias-gap convexity, and total bias capture.
- `normRouter_pair_convex_iff`, `normRouter_pair_midpoint_shatters`,
  `normTop1_two_experts_convex_iff`, and `normTopKRegion_not_convex_of_isolated_wall`: pairwise
  and isolated-wall convexity dichotomy wired to `ReadoutConvexity` and `TopKRouterPolytope`.
-/

namespace AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.Superposition.TopKRouterPolytope

noncomputable section

/-! ### 2. Normalized Top-`k` MoE Router Convexity-vs-Bias Dichotomy -/

section NormalizedMoERouter

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- Pre-norm MoE router score for expert `i`: `r_i(x) = b_i + ⟨W_i, x / σ(x)⟩`. -/
def normRouterScore (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i : ι) (x : E) : ℝ :=
  b i + inner ℝ (W i) (ReadoutConvexity.normVec D eps x)

/-- Alternative quotient form `r_i(x) = b_i + ⟨W_i, x⟩ / σ(x)`. -/
theorem normRouterScore_eq_div (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i : ι) (x : E) :
    normRouterScore D eps W b i x =
      b i + inner ℝ (W i) x / ReadoutConvexity.normScale D eps x := by
  unfold normRouterScore ReadoutConvexity.normVec
  rw [real_inner_smul_right, div_eq_mul_inv, mul_comm]

/-- Strict normalized Top-`k` routing region for expert set `S`:
every `i ∈ S` strictly beats every `j ∉ S` under `normRouterScore`. -/
def NormTopKRegion (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (S : Finset ι) : Set E :=
  {x : E | ∀ i ∈ S, ∀ j ∉ S, normRouterScore D eps W b j x < normRouterScore D eps W b i x}

/-- Single pairwise routing half-region `{x | r_j(x) < r_i(x)}`. -/
def NormPairRegion (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i j : ι) : Set E :=
  {x : E | normRouterScore D eps W b j x < normRouterScore D eps W b i x}

/-- **Antipodal bias isolation for normalized MoE routers:**
probing any pre-norm MoE router at `(x, -x)` cancels both the weight projection and the
normalization radical, isolating the post-norm load-balancing bias `2 * b_i`. -/
theorem normRouterScore_antipodal_sum (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i : ι) (x : E) :
    normRouterScore D eps W b i x + normRouterScore D eps W b i (-x) = 2 * b i := by
  unfold normRouterScore
  rw [normVec_neg, inner_neg_right]
  ring

/-- Antipodal difference of a pre-norm MoE router cancels the bias `b_i` identically. -/
theorem normRouterScore_antipodal_diff (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i : ι) (x : E) :
    normRouterScore D eps W b i x - normRouterScore D eps W b i (-x) =
      2 * inner ℝ (W i) (ReadoutConvexity.normVec D eps x) := by
  unfold normRouterScore
  rw [normVec_neg, inner_neg_right]
  ring

/-- Uniform additive shift of all expert biases leaves `NormTopKRegion` identically unchanged. -/
theorem normTopKRegion_add_const_bias (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (c : ℝ)
    (S : Finset ι) :
    NormTopKRegion D eps W (fun i => b i + c) S = NormTopKRegion D eps W b S := by
  ext x
  simp only [NormTopKRegion, Set.mem_setOf_eq, normRouterScore]
  constructor <;> intro h i hi j hj <;> linarith [h i hi j hj]

/-- **Exact Bridge to `NormalizedReadBall.read`:**
for any two experts `i, j` with `W i ≠ W j`, the pairwise normalized router margin
`r_i(x) - r_j(x)` equals `NormalizedReadBall.read D eps ‖W i - W j‖ (b i - b j) e x`
for the unit wall normal `e = ‖W i - W j‖⁻¹ • (W i - W j)`. -/
theorem normRouterScore_sub_eq_read (D eps : ℝ) (W : ι → E) (b : ι → ℝ) {i j : ι}
    (hw : W i ≠ W j) (x : E) :
    normRouterScore D eps W b i x - normRouterScore D eps W b j x =
      NormalizedReadBall.read D eps ‖W i - W j‖ (b i - b j)
        (‖W i - W j‖⁻¹ • (W i - W j)) x := by
  have hnorm : ‖W i - W j‖ ≠ 0 := norm_ne_zero_iff.mpr (sub_ne_zero.mpr hw)
  rw [ReadoutConvexity.read_eq_logit_normVec, smul_smul, mul_inv_cancel₀ hnorm, one_smul]
  unfold normRouterScore
  rw [inner_sub_left]
  ring

/-- Pairwise routing region equals the strict positive region of `NormalizedReadBall.read`. -/
theorem normPairRegion_eq_read_pos (D eps : ℝ) (W : ι → E) (b : ι → ℝ) {i j : ι}
    (hw : W i ≠ W j) :
    NormPairRegion D eps W b i j =
      {x : E | 0 < NormalizedReadBall.read D eps ‖W i - W j‖ (b i - b j)
        (‖W i - W j‖⁻¹ • (W i - W j)) x} := by
  ext x
  simp only [NormPairRegion, Set.mem_setOf_eq, ← normRouterScore_sub_eq_read D eps W b hw x,
    sub_pos]

/-! #### Uniform-Bias & Non-Positive Bias-Advantage Convexity Preservation -/

/-- **Uniform-Bias Cone Identity:** whenever all cross-boundary expert biases agree
(`∀ i ∈ S, ∀ j ∉ S, b i = b j`, including unbiased `b = 0` or any constant bias), the normalized
Top-`k` routing region equals the exact linear hypersimplex normal-fan cone `TopKCone W S`. -/
theorem normTopKRegion_eq_topKCone_of_uniform_bias {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    (hunif : ∀ i ∈ S, ∀ j ∉ S, b i = b j) :
    NormTopKRegion D eps W b S = TopKCone W S := by
  ext x
  have hσ : 0 < ReadoutConvexity.normScale D eps x := normScale_pos hD heps x
  simp only [NormTopKRegion, Set.mem_setOf_eq, mem_topKCone_iff_logit_lt,
    normRouterScore_eq_div]
  constructor <;> intro h i hi j hj
  · have hlt := h i hi j hj
    rw [hunif i hi j hj] at hlt
    have hdiv : inner ℝ (W j) x / ReadoutConvexity.normScale D eps x <
        inner ℝ (W i) x / ReadoutConvexity.normScale D eps x := by linarith
    exact (div_lt_div_iff_of_pos_right hσ).mp hdiv
  · rw [hunif i hi j hj]
    have hdiv : inner ℝ (W j) x / ReadoutConvexity.normScale D eps x <
        inner ℝ (W i) x / ReadoutConvexity.normScale D eps x :=
      (div_lt_div_iff_of_pos_right hσ).mpr (h i hi j hj)
    linarith

/-- Uniform-bias normalized Top-`k` routing regions are convex (`TopKCone` preservation). -/
theorem normTopKRegion_convex_of_uniform_bias {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    (hunif : ∀ i ∈ S, ∀ j ∉ S, b i = b j) :
    Convex ℝ (NormTopKRegion D eps W b S) := by
  rw [normTopKRegion_eq_topKCone_of_uniform_bias hD heps W b S hunif]
  exact topKCone_convex W S

/-- Uniform-bias normalized Top-`k` routing regions inherit the exact hypersimplex normal-fan
characterization from `TopKRouterPolytope.mem_topKCone_iff_hypersimplex_normal`. -/
theorem normTopKRegion_hypersimplex_of_uniform_bias [DecidableEq ι] {D eps : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    (hunif : ∀ i ∈ S, ∀ j ∉ S, b i = b j) (x : E) :
    x ∈ NormTopKRegion D eps W b S ↔
      ∀ T : Finset ι, T.card = S.card → T ≠ S →
        ∑ j ∈ T, inner ℝ (W j) x < ∑ i ∈ S, inner ℝ (W i) x := by
  rw [normTopKRegion_eq_topKCone_of_uniform_bias hD heps W b S hunif,
    mem_topKCone_iff_hypersimplex_normal]

/-- Every pairwise routing region with non-positive bias advantage `b i ≤ b j` is convex. -/
theorem normPairRegion_convex_of_le {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι} (hb : b i ≤ b j) :
    Convex ℝ (NormPairRegion D eps W b i j) := by
  by_cases hw : W i = W j
  · have hempty : NormPairRegion D eps W b i j = ∅ := by
      ext x
      simp only [NormPairRegion, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false,
        normRouterScore, hw]
      linarith
    rw [hempty]
    exact convex_empty
  · rw [normPairRegion_eq_read_pos D eps W b hw]
    exact prenorm_strict_region_convex_of_nonpos_bias hD heps (sub_nonpos.mpr hb)

/-- **Non-positive bias-advantage convexity preservation:**
for any expert set `S`, if every selected expert has non-positive bias advantage over every
unselected expert (`∀ i ∈ S, ∀ j ∉ S, b i ≤ b j`), then `NormTopKRegion D eps W b S` is convex. -/
theorem normTopKRegion_convex_of_nonpos_bias_gap {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    (hb : ∀ i ∈ S, ∀ j ∉ S, b i ≤ b j) :
    Convex ℝ (NormTopKRegion D eps W b S) := by
  intro x hx y hy α β hα hβ hαβ i hi j hj
  exact normPairRegion_convex_of_le hD heps W b (hb i hi j hj)
    (hx i hi j hj) (hy i hi j hj) hα hβ hαβ

/-- **Total Bias-Capture Regime:** if `‖W i - W j‖ * √D ≤ b i - b j` for every boundary wall
`(i ∈ S, j ∉ S)`, then every input routes strictly to `S` (`NormTopKRegion = Set.univ`). -/
theorem normPairRegion_eq_univ_of_large_bias {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι}
    (hb : ‖W i - W j‖ * Real.sqrt D ≤ b i - b j) (hstrict : W i = W j → b j < b i) :
    NormPairRegion D eps W b i j = Set.univ := by
  ext x
  simp only [NormPairRegion, Set.mem_setOf_eq, Set.mem_univ, iff_true]
  by_cases hw : W i = W j
  · unfold normRouterScore
    rw [hw]
    linarith [hstrict hw]
  · have hA : 0 < ‖W i - W j‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hw)
    have he : ‖‖W i - W j‖⁻¹ • (W i - W j)‖ = 1 := by
      rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hA.le), inv_mul_cancel₀ hA.ne']
    have hpos := prenorm_strict_region_univ_of_large_bias hD heps hA he hb x
    rw [← normRouterScore_sub_eq_read D eps W b hw x] at hpos
    linarith

theorem normTopKRegion_eq_univ_of_large_bias {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    (hb : ∀ i ∈ S, ∀ j ∉ S, ‖W i - W j‖ * Real.sqrt D ≤ b i - b j)
    (hstrict : ∀ i ∈ S, ∀ j ∉ S, W i = W j → b j < b i) :
    NormTopKRegion D eps W b S = Set.univ := by
  ext x
  simp only [NormTopKRegion, Set.mem_setOf_eq, Set.mem_univ, iff_true]
  intro i hi j hj
  have huniv := normPairRegion_eq_univ_of_large_bias hD heps W b (hb i hi j hj) (hstrict i hi j hj)
  have hmem : x ∈ NormPairRegion D eps W b i j := by
    rw [huniv]
    trivial
  exact hmem

/-! #### Exact Convexity-Shattering Dichotomy Under Positive Load-Balancing Bias -/

/-- **Pairwise normalized router convexity dichotomy (`↔`):**
for two experts `i, j` with `W i ≠ W j` and an orthogonal unit direction `u ⊥ (W i - W j)`
(i.e. `dim E ≥ 2`), the strict pairwise routing cell `{x | r_j(x) < r_i(x)}` is convex **if and
only if** either `b i - b j ≤ 0` or `‖W i - W j‖ * √D ≤ b i - b j`. -/
theorem normRouter_pair_convex_iff {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι} (hw : W i ≠ W j)
    {u : E} (hu : ‖u‖ = 1) (horth : inner ℝ (W i - W j) u = 0) :
    Convex ℝ (NormPairRegion D eps W b i j) ↔
      (b i - b j ≤ 0 ∨ ‖W i - W j‖ * Real.sqrt D ≤ b i - b j) := by
  have hA : 0 < ‖W i - W j‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hw)
  have he : ‖‖W i - W j‖⁻¹ • (W i - W j)‖ = 1 := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hA.le), inv_mul_cancel₀ hA.ne']
  have heu : inner ℝ (‖W i - W j‖⁻¹ • (W i - W j)) u = 0 := by
    rw [real_inner_smul_left, horth, mul_zero]
  rw [normPairRegion_eq_read_pos D eps W b hw]
  exact prenorm_strict_region_convex_iff hD heps hA he hu heu

/-- **Orthogonal-cancellation midpoint shattering witness:**
for an active load-balancing bias advantage `0 < b i - b j < ‖W i - W j‖ * √D` with an orthogonal
unit direction `u ⊥ (W i - W j)`, there exist two pre-norm states `x₁, x₂` both strictly routing
to `i` over `j` whose midpoint `(1/2) • x₁ + (1/2) • x₂` strictly flips to `j` over `i`. -/
theorem normRouter_pair_midpoint_shatters {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι} (hw : W i ≠ W j)
    (hb0 : 0 < b i - b j) (hblt : b i - b j < ‖W i - W j‖ * Real.sqrt D)
    {u : E} (hu : ‖u‖ = 1) (horth : inner ℝ (W i - W j) u = 0) :
    ∃ x₁ x₂ : E,
      normRouterScore D eps W b j x₁ < normRouterScore D eps W b i x₁ ∧
      normRouterScore D eps W b j x₂ < normRouterScore D eps W b i x₂ ∧
      normRouterScore D eps W b i ((1 / 2 : ℝ) • x₁ + (1 / 2 : ℝ) • x₂) <
        normRouterScore D eps W b j ((1 / 2 : ℝ) • x₁ + (1 / 2 : ℝ) • x₂) := by
  have hA : 0 < ‖W i - W j‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hw)
  have he : ‖‖W i - W j‖⁻¹ • (W i - W j)‖ = 1 := by
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hA.le), inv_mul_cancel₀ hA.ne']
  have heu : inner ℝ (‖W i - W j‖⁻¹ • (W i - W j)) u = 0 := by
    rw [real_inner_smul_left, horth, mul_zero]
  obtain ⟨x₁, x₂, h1, h2, hmid⟩ :=
    prenorm_midpoint_flips_of_pos_bias hD heps hA hb0 hblt he hu heu
  rw [← normRouterScore_sub_eq_read D eps W b hw] at h1 h2 hmid
  exact ⟨x₁, x₂, by linarith, by linarith, by linarith⟩

/-- **2-Expert Normalized Top-1 Exact Convexity Dichotomy:**
for a 2-expert normalized MoE router (`ι = Fin 2`, `S = {0}`), the routing region of expert `0`
is convex iff `b 0 - b 1 ≤ 0 ∨ ‖W 0 - W 1‖ * √D ≤ b 0 - b 1`. -/
theorem normTop1_two_experts_convex_iff {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : Fin 2 → E) (b : Fin 2 → ℝ) (hw : W 0 ≠ W 1)
    {u : E} (hu : ‖u‖ = 1) (horth : inner ℝ (W 0 - W 1) u = 0) :
    Convex ℝ (NormTopKRegion D eps W b ({0} : Finset (Fin 2))) ↔
      (b 0 - b 1 ≤ 0 ∨ ‖W 0 - W 1‖ * Real.sqrt D ≤ b 0 - b 1) := by
  have heq : NormTopKRegion D eps W b ({0} : Finset (Fin 2)) = NormPairRegion D eps W b 0 1 := by
    ext x
    simp only [NormTopKRegion, NormPairRegion, Set.mem_setOf_eq, Finset.mem_singleton]
    constructor
    · intro h
      exact h 0 rfl 1 (by decide)
    · intro h i hi j hj
      subst hi
      fin_cases j
      · exact absurd rfl hj
      · exact h
  rw [heq]
  exact normRouter_pair_convex_iff hD heps W b hw hu horth

/-- **Multi-expert Top-`k` convexity shattering criterion:**
whenever an active boundary wall `(i₀ ∈ S, j₀ ∉ S)` has `0 < b i₀ - b j₀ < ‖W i₀ - W j₀‖ * √D`
with an orthogonal unit direction `u ⊥ (W i₀ - W j₀)` and all other boundary walls
`(i, j) ≠ (i₀, j₀)` are dominated by their biases (`‖W i - W j‖ * √D ≤ b i - b j`), the full
multi-expert Top-`k` routing region reduces to `NormPairRegion i₀ j₀` and is strictly non-convex. -/
theorem normTopKRegion_not_convex_of_isolated_wall {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (S : Finset ι)
    {i₀ j₀ : ι} (hi₀ : i₀ ∈ S) (hj₀ : j₀ ∉ S) (hw : W i₀ ≠ W j₀)
    (hb0 : 0 < b i₀ - b j₀) (hblt : b i₀ - b j₀ < ‖W i₀ - W j₀‖ * Real.sqrt D)
    {u : E} (hu : ‖u‖ = 1) (horth : inner ℝ (W i₀ - W j₀) u = 0)
    (hother : ∀ i ∈ S, ∀ j ∉ S, (i ≠ i₀ ∨ j ≠ j₀) →
      ‖W i - W j‖ * Real.sqrt D ≤ b i - b j ∧ (W i = W j → b j < b i)) :
    NormTopKRegion D eps W b S = NormPairRegion D eps W b i₀ j₀ ∧
      ¬ Convex ℝ (NormTopKRegion D eps W b S) := by
  have heq : NormTopKRegion D eps W b S = NormPairRegion D eps W b i₀ j₀ := by
    ext x
    simp only [NormTopKRegion, NormPairRegion, Set.mem_setOf_eq]
    constructor
    · intro h
      exact h i₀ hi₀ j₀ hj₀
    · intro h i hi j hj
      by_cases hpair : i = i₀ ∧ j = j₀
      · rcases hpair with ⟨rfl, rfl⟩
        exact h
      · have hne : i ≠ i₀ ∨ j ≠ j₀ := by
          by_contra hcon
          push Not at hcon
          exact hpair hcon
        obtain ⟨hbig, hstr⟩ := hother i hi j hj hne
        have huniv := normPairRegion_eq_univ_of_large_bias hD heps W b hbig hstr
        have hmem : x ∈ NormPairRegion D eps W b i j := by
          rw [huniv]
          trivial
        exact hmem
  refine ⟨heq, ?_⟩
  rw [heq, normRouter_pair_convex_iff hD heps W b hw hu horth]
  push Not
  exact ⟨hb0, hblt⟩

end NormalizedMoERouter

end

end AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
