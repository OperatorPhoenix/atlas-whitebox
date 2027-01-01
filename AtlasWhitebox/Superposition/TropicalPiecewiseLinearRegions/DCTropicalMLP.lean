import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions.TropicalMaxAffine

/-!
# Exact Difference-of-Convex (DC) Tropical Representation of ReLU, LeakyReLU & Maxout MLPs

Sub-module 2 of `AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions`.
Establishes the exact `2^|J|`-term tropical expansion of ReLU sums, the Minkowski-sum tropical
identity for Maxout layers, exact DC decompositions for 1-hidden-layer ReLU / LeakyReLU / Maxout
MLPs, and their global Lipschitz bounds.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

section DCTropicalMLP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Subset-sum weights indexed by `S : Finset J` for the `2^|J|`-term tropical expansion of a
sum of ReLUs. -/
def dcWeights {J : Type*} (w : J → E) (S : Finset J) : E :=
  ∑ j ∈ S, w j

/-- Subset-sum biases indexed by `S : Finset J` for the `2^|J|`-term tropical expansion of a
sum of ReLUs. -/
def dcBiases {J : Type*} (b : J → ℝ) (S : Finset J) : ℝ :=
  ∑ j ∈ S, b j

private theorem split_pos_neg_part (t : ℝ) : t = max 0 t - max 0 (-t) := by
  rcases le_total 0 t with h | h
  · rw [max_eq_right h, max_eq_left (by linarith), sub_zero]
  · rw [max_eq_left h, max_eq_right (by linarith), zero_sub, neg_neg]

private theorem sum_weighted_split {J : Type*} [Fintype J] (a f : J → ℝ) :
    (∑ j : J, a j * f j) =
      (∑ j : J, max 0 (a j) * f j) - (∑ j : J, max 0 (-a j) * f j) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [← sub_mul, ← split_pos_neg_part (a j)]

/-- Helper: `|max 0 u - max 0 v| ≤ |u - v|` (1-Lipschitzness of ReLU). -/
theorem abs_relu_sub_relu_le (u v : ℝ) : |max 0 u - max 0 v| ≤ |u - v| := by
  rcases le_total 0 u with hu | hu <;> rcases le_total 0 v with hv | hv
  · rw [max_eq_right hu, max_eq_right hv]
  · rw [max_eq_right hu, max_eq_left hv, sub_zero, abs_of_nonneg hu, abs_of_nonneg (by linarith)]
    linarith
  · rw [max_eq_left hu, max_eq_right hv, zero_sub, abs_neg, abs_of_nonneg hv,
      abs_of_nonpos (by linarith)]
    linarith
  · rw [max_eq_left hu, max_eq_left hv, sub_self, abs_zero]; exact abs_nonneg _

/-- **Exact `2^|J|`-Term Tropical Expansion of a Sum of ReLUs:**
`∑_{j ∈ J} max(0, ⟨w_j, x⟩ + b_j) = max_{S ⊆ J} (⟨∑_{j ∈ S} w_j, x⟩ + ∑_{j ∈ S} b_j)`. -/
theorem sum_relu_eq_tropicalMaxAffine {J : Type*} [Fintype J]
    (w : J → E) (b : J → ℝ) (x : E) :
    (∑ j : J, max 0 (inner ℝ (w j) x + b j)) =
      tropicalMaxAffine (dcWeights w) (dcBiases b) x := by
  classical
  have hlogit_eq : ∀ S : Finset J,
      logit (dcWeights w) (dcBiases b) S x = ∑ j ∈ S, (inner ℝ (w j) x + b j) := fun S => by
    unfold logit dcWeights dcBiases; rw [sum_inner, ← Finset.sum_add_distrib]
  apply le_antisymm
  · let Sstar : Finset J := Finset.univ.filter (fun j => 0 ≤ inner ℝ (w j) x + b j)
    have hsum_eq : (∑ j : J, max 0 (inner ℝ (w j) x + b j)) =
        ∑ j ∈ Sstar, (inner ℝ (w j) x + b j) := by
      rw [← Finset.sum_filter_add_sum_filter_not (s := Finset.univ)
        (p := fun j => 0 ≤ inner ℝ (w j) x + b j)]
      rw [Finset.sum_congr rfl fun j hj => max_eq_right (Finset.mem_filter.mp hj).2,
        Finset.sum_eq_zero fun j hj => max_eq_left (not_le.mp (Finset.mem_filter.mp hj).2).le,
        add_zero]
    rw [hsum_eq, ← hlogit_eq Sstar]
    exact logit_le_tropicalMaxAffine (dcWeights w) (dcBiases b) Sstar x
  · rw [tropicalMaxAffine_le_iff]; intro S; rw [hlogit_eq S]
    exact (Finset.sum_le_sum fun j _ => le_max_right 0 _).trans
      (Finset.sum_le_univ_sum_of_nonneg fun _ => le_max_left 0 _)

/-- Exact tropical expansion of a nonnegative weighted sum of ReLUs. -/
theorem sum_nonneg_relu_eq_tropicalMaxAffine {J : Type*} [Fintype J]
    (a : J → ℝ) (ha : ∀ j : J, 0 ≤ a j) (w : J → E) (b : J → ℝ) (x : E) :
    (∑ j : J, a j * max 0 (inner ℝ (w j) x + b j)) =
      tropicalMaxAffine (dcWeights (fun j => a j • w j)) (dcBiases (fun j => a j * b j)) x := by
  have hterm : ∀ j : J,
      a j * max 0 (inner ℝ (w j) x + b j) = max 0 (inner ℝ (a j • w j) x + a j * b j) := fun j => by
    rw [mul_max_of_nonneg _ _ (ha j), mul_zero, real_inner_smul_left, mul_add]
  simp_rw [hterm]
  exact sum_relu_eq_tropicalMaxAffine (fun j => a j • w j) (fun j => a j * b j) x

/-- One-hidden-layer ReLU MLP `c + ∑_{j ∈ J} a_j max(0, ⟨w_j, x⟩ + b_j)`. -/
noncomputable def reluMLP {J : Type*} [Fintype J]
    (a : J → ℝ) (w : J → E) (b : J → ℝ) (c : ℝ) (x : E) : ℝ :=
  c + ∑ j : J, a j * max 0 (inner ℝ (w j) x + b j)

/-- **Exact Difference-of-Convex (DC) Tropical Representation of Any 1-Hidden-Layer ReLU MLP:**
Every `reluMLP a w b c` decomposes identically as `f_+(x) - f_-(x)` where BOTH `f_+` and `f_-`
are explicit `2^|J|`-term convex tropical max-affine functions. -/
theorem reluMLP_dc_tropical_decomposition {J : Type*} [Fintype J]
    (a : J → ℝ) (w : J → E) (b : J → ℝ) (c : ℝ) :
    let fPos : E → ℝ := tropicalMaxAffine
      (dcWeights (fun j => max 0 (a j) • w j))
      (fun S => dcBiases (fun j => max 0 (a j) * b j) S + c)
    let fNeg : E → ℝ := tropicalMaxAffine
      (dcWeights (fun j => max 0 (-a j) • w j))
      (dcBiases (fun j => max 0 (-a j) * b j))
    ConvexOn ℝ Set.univ fPos ∧ ConvexOn ℝ Set.univ fNeg ∧
      ∀ x : E, reluMLP a w b c x = fPos x - fNeg x := by
  intro fPos fNeg
  refine ⟨tropicalMaxAffine_convex _ _, tropicalMaxAffine_convex _ _, fun x => ?_⟩
  have hpos := sum_nonneg_relu_eq_tropicalMaxAffine (fun j => max 0 (a j))
    (fun _ => le_max_left 0 _) w b x
  have hneg := sum_nonneg_relu_eq_tropicalMaxAffine (fun j => max 0 (-a j))
    (fun _ => le_max_left 0 _) w b x
  unfold reluMLP; dsimp only [fPos, fNeg]
  rw [tropicalMaxAffine_add_const, sum_weighted_split a, hpos, hneg]; ring

/-- **Exact Global Lipschitz Bound for Any 1-Hidden-Layer ReLU MLP:**
`|reluMLP a w b c x - reluMLP a w b c y| ≤ (∑_j |a_j| ‖w_j‖) * ‖x - y‖`. -/
theorem reluMLP_lipschitz {J : Type*} [Fintype J]
    (a : J → ℝ) (w : J → E) (b : J → ℝ) (c : ℝ) (x y : E) :
    |reluMLP a w b c x - reluMLP a w b c y| ≤ (∑ j : J, |a j| * ‖w j‖) * ‖x - y‖ := by
  unfold reluMLP
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [← mul_sub, abs_mul, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  have h1 := abs_relu_sub_relu_le (inner ℝ (w j) x + b j) (inner ℝ (w j) y + b j)
  have h2 : (inner ℝ (w j) x + b j) - (inner ℝ (w j) y + b j) = inner ℝ (w j) (x - y) := by
    rw [inner_sub_right]; ring
  exact (h2 ▸ h1).trans (abs_real_inner_le_norm (w j) (x - y))

/-- LeakyReLU activation with negative-slope parameter `α : ℝ`. -/
noncomputable def leakyRelu (α t : ℝ) : ℝ :=
  if 0 ≤ t then t else α * t

/-- Universal algebraic identity: `leakyRelu α t = α * t + (1 - α) * max 0 t` for ALL `α, t : ℝ`. -/
theorem leakyRelu_eq_linear_add_relu (α t : ℝ) :
    leakyRelu α t = α * t + (1 - α) * max 0 t := by
  unfold leakyRelu
  by_cases h : 0 ≤ t
  · rw [if_pos h, max_eq_right h]; ring
  · rw [if_neg h, max_eq_left (not_le.mp h).le]; ring

/-- One-hidden-layer LeakyReLU MLP `c + ∑_{j ∈ J} a_j leakyRelu α (⟨w_j, x⟩ + b_j)`. -/
noncomputable def leakyReluMLP {J : Type*} [Fintype J]
    (α : ℝ) (a : J → ℝ) (w : J → E) (b : J → ℝ) (c : ℝ) (x : E) : ℝ :=
  c + ∑ j : J, a j * leakyRelu α (inner ℝ (w j) x + b j)

/-- **Exact DC Tropical Representation of Any 1-Hidden-Layer LeakyReLU MLP:**
Every `leakyReluMLP α a w b c` decomposes identically as `f_+(x) - f_-(x)` where BOTH `f_+` and
`f_-` are explicit convex `tropicalMaxAffine` functions (absorbing the global linear drift
`α ∑ a_j (⟨w_j, x⟩ + b_j)` directly into `f_+`). -/
theorem leakyReluMLP_dc_tropical_decomposition {J : Type*} [Fintype J]
    (α : ℝ) (a : J → ℝ) (w : J → E) (b : J → ℝ) (c : ℝ) :
    let uLin : E := ∑ j : J, (α * a j) • w j
    let cLin : ℝ := c + ∑ j : J, α * a j * b j
    let aEff : J → ℝ := fun j => (1 - α) * a j
    let fPos : E → ℝ := tropicalMaxAffine
      (fun S => dcWeights (fun j => max 0 (aEff j) • w j) S + uLin)
      (fun S => dcBiases (fun j => max 0 (aEff j) * b j) S + cLin)
    let fNeg : E → ℝ := tropicalMaxAffine
      (dcWeights (fun j => max 0 (-aEff j) • w j))
      (dcBiases (fun j => max 0 (-aEff j) * b j))
    ConvexOn ℝ Set.univ fPos ∧ ConvexOn ℝ Set.univ fNeg ∧
      ∀ x : E, leakyReluMLP α a w b c x = fPos x - fNeg x := by
  intro uLin cLin aEff fPos fNeg
  refine ⟨tropicalMaxAffine_convex _ _, tropicalMaxAffine_convex _ _, fun x => ?_⟩
  have hdc := (reluMLP_dc_tropical_decomposition aEff w b cLin).2.2 x
  have hlin : inner ℝ uLin x = ∑ j : J, α * a j * inner ℝ (w j) x := by
    dsimp only [uLin]; rw [sum_inner]
    exact Finset.sum_congr rfl fun j _ => real_inner_smul_left _ _ _
  have hrewrite : leakyReluMLP α a w b c x = reluMLP aEff w b cLin x + inner ℝ uLin x := by
    unfold leakyReluMLP reluMLP; dsimp only [cLin, aEff]; rw [hlin]
    have hsum : (∑ j : J, a j * leakyRelu α (inner ℝ (w j) x + b j)) =
        (∑ j : J, α * a j * inner ℝ (w j) x) + (∑ j : J, α * a j * b j) +
        (∑ j : J, ((1 - α) * a j) * max 0 (inner ℝ (w j) x + b j)) := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [leakyRelu_eq_linear_add_relu]; ring
    rw [hsum]; ring
  have hfpos : fPos x =
      tropicalMaxAffine (dcWeights (fun j => max 0 (aEff j) • w j))
        (fun S => dcBiases (fun j => max 0 (aEff j) * b j) S + cLin) x + inner ℝ uLin x := by
    dsimp only [fPos]; rw [tropicalMaxAffine_add_affine, tropicalMaxAffine_add_const]; ring
  rw [hrewrite, hdc, hfpos]; ring

/-- **Exact Tropical Sum Identity (Minkowski Sum of Newton Polytopes):**
A finite sum of tropical max-affine functions `∑_{j ∈ J} max_{k ∈ K} (⟨w_{j,k}, x⟩ + b_{j,k})`
equals a single tropical max-affine function indexed by choice tuples `σ : J → K`. -/
theorem sum_tropicalMaxAffine_eq_tropicalMaxAffine
    {J K : Type*} [Fintype J] [DecidableEq J] [Fintype K] [Nonempty K]
    (w : J → K → E) (b : J → K → ℝ) (x : E) :
    (∑ j : J, tropicalMaxAffine (w j) (b j) x) =
      tropicalMaxAffine (fun σ : J → K => ∑ j : J, w j (σ j))
        (fun σ : J → K => ∑ j : J, b j (σ j)) x := by
  have hlogit : ∀ σ : J → K,
      logit (fun τ : J → K => ∑ j : J, w j (τ j))
        (fun τ : J → K => ∑ j : J, b j (τ j)) σ x =
      ∑ j : J, logit (w j) (b j) (σ j) x := fun σ => by
    unfold logit; rw [sum_inner, ← Finset.sum_add_distrib]
  apply le_antisymm
  · let σstar : J → K := fun j => Classical.choose (exists_eq_tropicalMaxAffine (w j) (b j) x)
    calc (∑ j : J, tropicalMaxAffine (w j) (b j) x)
        = ∑ j : J, logit (w j) (b j) (σstar j) x :=
          Finset.sum_congr rfl fun j _ => Classical.choose_spec (exists_eq_tropicalMaxAffine (w j) (b j) x)
      _ = logit _ _ σstar x := (hlogit σstar).symm
      _ ≤ tropicalMaxAffine _ _ x := logit_le_tropicalMaxAffine _ _ σstar x
  · rw [tropicalMaxAffine_le_iff]; intro σ; rw [hlogit σ]
    exact Finset.sum_le_sum fun j _ => logit_le_tropicalMaxAffine (w j) (b j) (σ j) x

/-- One-hidden-layer Maxout MLP `c + ∑_{j ∈ J} a_j max_{k ∈ K} (⟨w_{j,k}, x⟩ + b_{j,k})`. -/
noncomputable def maxoutMLP {J K : Type*} [Fintype J] [Fintype K] [Nonempty K]
    (a : J → ℝ) (w : J → K → E) (b : J → K → ℝ) (c : ℝ) (x : E) : ℝ :=
  c + ∑ j : J, a j * tropicalMaxAffine (w j) (b j) x

/-- Helper: nonnegative scaling distributes into `tropicalMaxAffine`. -/
theorem mul_tropicalMaxAffine_of_nonneg {ι : Type*} [Fintype ι] [Nonempty ι]
    {α : ℝ} (hα : 0 ≤ α) (w : ι → E) (b : ι → ℝ) (x : E) :
    α * tropicalMaxAffine w b x =
      tropicalMaxAffine (fun i => α • w i) (fun i => α * b i) x := by
  apply le_antisymm
  · obtain ⟨i, hi⟩ := exists_eq_tropicalMaxAffine w b x
    have hle := logit_le_tropicalMaxAffine (fun j => α • w j) (fun j => α * b j) i x
    rw [hi]; unfold logit at hle ⊢; rw [real_inner_smul_left] at hle; linarith
  · rw [tropicalMaxAffine_le_iff]; intro i
    have hle := logit_le_tropicalMaxAffine w b i x
    unfold logit at hle ⊢; rw [real_inner_smul_left, ← mul_add]
    exact mul_le_mul_of_nonneg_left hle hα

/-- **Exact DC Tropical Representation of Any 1-Hidden-Layer Maxout MLP:**
Every `maxoutMLP a w b c` decomposes identically as `f_+(x) - f_-(x)` where BOTH `f_+` and `f_-`
are explicit convex `tropicalMaxAffine` functions indexed by choice tuples `σ : J → K`. -/
theorem maxoutMLP_dc_tropical_decomposition
    {J K : Type*} [Fintype J] [DecidableEq J] [Fintype K] [Nonempty K]
    (a : J → ℝ) (w : J → K → E) (b : J → K → ℝ) (c : ℝ) :
    let fPos : E → ℝ := tropicalMaxAffine
      (fun σ : J → K => ∑ j : J, max 0 (a j) • w j (σ j))
      (fun σ : J → K => (∑ j : J, max 0 (a j) * b j (σ j)) + c)
    let fNeg : E → ℝ := tropicalMaxAffine
      (fun σ : J → K => ∑ j : J, max 0 (-a j) • w j (σ j))
      (fun σ : J → K => ∑ j : J, max 0 (-a j) * b j (σ j))
    ConvexOn ℝ Set.univ fPos ∧ ConvexOn ℝ Set.univ fNeg ∧
      ∀ x : E, maxoutMLP a w b c x = fPos x - fNeg x := by
  intro fPos fNeg
  refine ⟨tropicalMaxAffine_convex _ _, tropicalMaxAffine_convex _ _, fun x => ?_⟩
  have hpos : (∑ j : J, max 0 (a j) * tropicalMaxAffine (w j) (b j) x) =
      tropicalMaxAffine (fun σ : J → K => ∑ j : J, max 0 (a j) • w j (σ j))
        (fun σ : J → K => ∑ j : J, max 0 (a j) * b j (σ j)) x := by
    simp_rw [mul_tropicalMaxAffine_of_nonneg (le_max_left 0 _)]
    exact sum_tropicalMaxAffine_eq_tropicalMaxAffine _ _ x
  have hneg : (∑ j : J, max 0 (-a j) * tropicalMaxAffine (w j) (b j) x) =
      tropicalMaxAffine (fun σ : J → K => ∑ j : J, max 0 (-a j) • w j (σ j))
        (fun σ : J → K => ∑ j : J, max 0 (-a j) * b j (σ j)) x := by
    simp_rw [mul_tropicalMaxAffine_of_nonneg (le_max_left 0 _)]
    exact sum_tropicalMaxAffine_eq_tropicalMaxAffine _ _ x
  unfold maxoutMLP; dsimp only [fPos, fNeg]
  rw [tropicalMaxAffine_add_const, sum_weighted_split a, hpos, hneg]; ring

/-- **Exact Global Lipschitz Bound for Any 1-Hidden-Layer Maxout MLP:**
`|maxoutMLP a w b c x - maxoutMLP a w b c y| ≤ (∑_j |a_j| max_k ‖w_{j,k}‖) * ‖x - y‖`. -/
theorem maxoutMLP_lipschitz {J K : Type*} [Fintype J] [Fintype K] [Nonempty K]
    (a : J → ℝ) (w : J → K → E) (b : J → K → ℝ) (c : ℝ) (x y : E) :
    |maxoutMLP a w b c x - maxoutMLP a w b c y| ≤
      (∑ j : J, |a j| * Finset.univ.sup' Finset.univ_nonempty (fun k => ‖w j k‖)) * ‖x - y‖ := by
  unfold maxoutMLP
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [← mul_sub, abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left (tropicalMaxAffine_lipschitz (w j) (b j) x y) (abs_nonneg _)

end DCTropicalMLP

end AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
