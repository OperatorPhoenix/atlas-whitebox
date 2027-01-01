import Mathlib
import AtlasWhitebox.Superposition.TopKRouterPolytope
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

/-!
# Tropical Max-Affine Functions, Normal-Fan Polyhedral Partition & LogSumExp Limit

Sub-module 1 of `AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions`.
Establishes the convex piecewise-linear geometry, exact Lipschitz constant, affine-shift /
positive-homogeneity laws, `TopKCone` normal-fan identification, and LogSumExp zero-temperature
limit of `tropicalMaxAffine`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TopKRouterPolytope
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

section TropicalMaxAffine

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Tropical max-affine function `f(x) = max_{i ∈ ι} (⟨w_i, x⟩ + b_i)`. -/
noncomputable def tropicalMaxAffine (w : ι → E) (b : ι → ℝ) (x : E) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => logit w b i x)

theorem logit_le_tropicalMaxAffine (w : ι → E) (b : ι → ℝ) (i : ι) (x : E) :
    logit w b i x ≤ tropicalMaxAffine w b x :=
  Finset.le_sup' (fun j => logit w b j x) (Finset.mem_univ i)

theorem tropicalMaxAffine_le_iff (w : ι → E) (b : ι → ℝ) (x : E) (r : ℝ) :
    tropicalMaxAffine w b x ≤ r ↔ ∀ i : ι, logit w b i x ≤ r := by
  unfold tropicalMaxAffine
  simp [Finset.sup'_le_iff]

theorem exists_eq_tropicalMaxAffine (w : ι → E) (b : ι → ℝ) (x : E) :
    ∃ i : ι, tropicalMaxAffine w b x = logit w b i x := by
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty (fun j => logit w b j x)
  exact ⟨i, hi⟩

/-- `f(x) = ℓ_i(x)` holds **if and only if** `x` lies in the closed greedy activation cell
`ClosedGreedyCell w b i`. -/
theorem tropicalMaxAffine_eq_logit_iff (w : ι → E) (b : ι → ℝ) (i : ι) (x : E) :
    tropicalMaxAffine w b x = logit w b i x ↔ x ∈ ClosedGreedyCell w b i :=
  ⟨fun heq j => heq ▸ logit_le_tropicalMaxAffine w b j x,
   fun hmem => le_antisymm ((tropicalMaxAffine_le_iff w b x _).mpr hmem)
     (logit_le_tropicalMaxAffine w b i x)⟩

/-- The closed greedy activation cells cover the entire input space `E`. -/
theorem closedGreedyCell_iUnion_eq_univ (w : ι → E) (b : ι → ℝ) :
    (⋃ i : ι, ClosedGreedyCell w b i) = Set.univ := by
  ext x
  simp only [Set.mem_iUnion, Set.mem_univ, iff_true]
  obtain ⟨i, hi⟩ := exists_eq_tropicalMaxAffine w b x
  exact ⟨i, (tropicalMaxAffine_eq_logit_iff w b i x).mp hi⟩

omit [Fintype ι] [Nonempty ι] in
/-- Every linear activation cell of a tropical max-affine function is closed and convex. -/
theorem tropicalMaxAffine_cell_convex_and_closed (w : ι → E) (b : ι → ℝ) (i : ι) :
    Convex ℝ (ClosedGreedyCell w b i) ∧ IsClosed (ClosedGreedyCell w b i) :=
  ⟨closedGreedyCell_convex w b i, closedGreedyCell_isClosed w b i⟩

/-- Every tropical max-affine function is globally convex on `E`. -/
theorem tropicalMaxAffine_convex (w : ι → E) (b : ι → ℝ) :
    ConvexOn ℝ Set.univ (tropicalMaxAffine w b) := by
  refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
  change tropicalMaxAffine w b (α • x + β • y) ≤
    α * tropicalMaxAffine w b x + β * tropicalMaxAffine w b y
  rw [tropicalMaxAffine_le_iff]
  intro i
  rw [logit_convex_comb w b i hαβ]
  exact add_le_add
    (mul_le_mul_of_nonneg_left (logit_le_tropicalMaxAffine w b i x) hα)
    (mul_le_mul_of_nonneg_left (logit_le_tropicalMaxAffine w b i y) hβ)

/-- Exact global Lipschitz constant of a tropical max-affine function:
`|f(x) - f(y)| ≤ (max_i ‖w_i‖) * ‖x - y‖`. -/
theorem tropicalMaxAffine_lipschitz (w : ι → E) (b : ι → ℝ) (x y : E) :
    |tropicalMaxAffine w b x - tropicalMaxAffine w b y| ≤
      (Finset.univ.sup' Finset.univ_nonempty (fun i => ‖w i‖)) * ‖x - y‖ := by
  set L := Finset.univ.sup' Finset.univ_nonempty (fun i => ‖w i‖)
  have hstep : ∀ u v : E, tropicalMaxAffine w b u - tropicalMaxAffine w b v ≤ L * ‖u - v‖ := by
    intro u v
    obtain ⟨i, hi⟩ := exists_eq_tropicalMaxAffine w b u
    have hvi := logit_le_tropicalMaxAffine w b i v
    have hdiff : logit w b i u - logit w b i v = inner ℝ (w i) (u - v) := by
      unfold logit; rw [inner_sub_right]; ring
    have hcs := le_trans (le_abs_self _) (abs_real_inner_le_norm (w i) (u - v))
    have hwi : ‖w i‖ ≤ L := Finset.le_sup' (fun j => ‖w j‖) (Finset.mem_univ i)
    calc tropicalMaxAffine w b u - tropicalMaxAffine w b v
        ≤ logit w b i u - logit w b i v := by linarith
      _ = inner ℝ (w i) (u - v) := hdiff
      _ ≤ ‖w i‖ * ‖u - v‖ := hcs
      _ ≤ L * ‖u - v‖ := mul_le_mul_of_nonneg_right hwi (norm_nonneg _)
  rw [abs_sub_le_iff]
  exact ⟨hstep x y, by rw [norm_sub_rev]; exact hstep y x⟩

/-- Every tropical max-affine function is continuous on `E`. -/
theorem tropicalMaxAffine_continuous (w : ι → E) (b : ι → ℝ) :
    Continuous (tropicalMaxAffine w b) := by
  set L : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun i => ‖w i‖)
  have hL_nn : 0 ≤ L := le_trans (norm_nonneg (w (Classical.arbitrary ι)))
    (Finset.le_sup' (fun j => ‖w j‖) (Finset.mem_univ (Classical.arbitrary ι)))
  exact (lipschitzWith_iff_dist_le_mul.mpr fun x y => by
    rw [Real.dist_eq, dist_eq_norm]; exact tropicalMaxAffine_lipschitz w b x y :
    LipschitzWith ⟨L, hL_nn⟩ (tropicalMaxAffine w b)).continuous

/-- Adding a common affine term `⟨u, x⟩ + c` to every branch adds `⟨u, x⟩ + c` to
`tropicalMaxAffine`. -/
theorem tropicalMaxAffine_add_affine (w : ι → E) (b : ι → ℝ) (u : E) (c : ℝ) (x : E) :
    tropicalMaxAffine (fun i => w i + u) (fun i => b i + c) x =
      tropicalMaxAffine w b x + (inner ℝ u x + c) := by
  apply le_antisymm
  · rw [tropicalMaxAffine_le_iff]; intro i
    have hle := logit_le_tropicalMaxAffine w b i x
    unfold logit at hle ⊢; rw [inner_add_left]; linarith
  · have hle : tropicalMaxAffine w b x ≤
        tropicalMaxAffine (fun i => w i + u) (fun i => b i + c) x - (inner ℝ u x + c) := by
      rw [tropicalMaxAffine_le_iff]; intro i
      have h := logit_le_tropicalMaxAffine (fun j => w j + u) (fun j => b j + c) i x
      unfold logit at h ⊢; rw [inner_add_left] at h; linarith
    linarith

/-- Shifting every bias by a constant `c` shifts `tropicalMaxAffine` by `+ c`. -/
theorem tropicalMaxAffine_add_const (w : ι → E) (b : ι → ℝ) (c : ℝ) (x : E) :
    tropicalMaxAffine w (fun i => b i + c) x = tropicalMaxAffine w b x + c := by
  simpa using tropicalMaxAffine_add_affine w b 0 c x

/-- Positive 1-homogeneity of zero-bias (support-function) tropical max-affine maps:
`f(c • x) = c * f(x)` for all `c ≥ 0`. -/
theorem tropicalMaxAffine_pos_homog (w : ι → E) {c : ℝ} (hc : 0 ≤ c) (x : E) :
    tropicalMaxAffine w 0 (c • x) = c * tropicalMaxAffine w 0 x := by
  apply le_antisymm
  · rw [tropicalMaxAffine_le_iff]; intro i
    have hle := logit_le_tropicalMaxAffine w 0 i x
    unfold logit at hle ⊢; simp only [Pi.zero_apply, add_zero] at hle ⊢
    rw [real_inner_smul_right]; exact mul_le_mul_of_nonneg_left hle hc
  · obtain ⟨i, hi⟩ := exists_eq_tropicalMaxAffine w 0 x
    have hle := logit_le_tropicalMaxAffine w 0 i (c • x)
    unfold logit at hi hle; simp only [Pi.zero_apply, add_zero] at hi hle
    rw [hi, real_inner_smul_right] at *; exact hle

/-- Subadditivity of zero-bias tropical max-affine maps (support functions of convex hulls). -/
theorem tropicalMaxAffine_subadditive_zero_bias (w : ι → E) (x y : E) :
    tropicalMaxAffine w 0 (x + y) ≤ tropicalMaxAffine w 0 x + tropicalMaxAffine w 0 y := by
  rw [tropicalMaxAffine_le_iff]; intro i
  have hx := logit_le_tropicalMaxAffine w 0 i x
  have hy := logit_le_tropicalMaxAffine w 0 i y
  unfold logit at hx hy ⊢; simp only [Pi.zero_apply, add_zero] at hx hy ⊢
  rw [inner_add_right]; linarith

/-- **Normal-Fan / `TopKCone` Identification (`b = 0`):**
At zero bias, `i` is the unique strict maximizer of `tropicalMaxAffine w 0 x` **if and only if**
`x` lies in the strict Top-1 normal-fan cone `TopKCone w {i}`. -/
theorem tropicalMaxAffine_unique_max_iff_topKCone [DecidableEq ι] (w : ι → E) (i : ι) (x : E) :
    (∀ j : ι, j ≠ i → logit w 0 j x < tropicalMaxAffine w 0 x) ↔ x ∈ TopKCone w {i} := by
  rw [mem_topKCone_iff_logit_lt]
  constructor
  · intro hstrict k hk j hj
    obtain rfl : k = i := Finset.mem_singleton.mp hk
    have hji : j ≠ k := by simpa [Finset.mem_singleton] using hj
    obtain ⟨m, hm⟩ := exists_eq_tropicalMaxAffine w 0 x
    obtain rfl : m = k := by_contra fun hne => lt_irrefl _ (hm ▸ hstrict m hne)
    have hlt := hstrict j hji; rw [hm] at hlt
    unfold logit at hlt; simpa only [Pi.zero_apply, add_zero] using hlt
  · intro hcone j hji
    have hlt : inner ℝ (w j) x < inner ℝ (w i) x :=
      hcone i (Finset.mem_singleton_self i) j (by simpa [Finset.mem_singleton] using hji)
    have hle := logit_le_tropicalMaxAffine w 0 i x
    unfold logit at hle ⊢; simp only [Pi.zero_apply, add_zero] at hle ⊢; linarith

/-- **LogSumExp–Tropical Max-Affine Sandwich (Bridge to `TropicalSoftmaxTopKBridge`):**
For every `β > 0`, `f(x) ≤ logSumExp β (ℓ(x)) ≤ f(x) + log |ι| / β`. -/
theorem logSumExp_tropicalMaxAffine_sandwich (w : ι → E) (b : ι → ℝ) {β : ℝ} (hβ : 0 < β) (x : E) :
    tropicalMaxAffine w b x ≤ logSumExp β (fun i => logit w b i x) ∧
      logSumExp β (fun i => logit w b i x) ≤
        tropicalMaxAffine w b x + Real.log (Fintype.card ι : ℝ) / β :=
  logSumExp_sandwich hβ (fun i => logit w b i x)

/-- Exact tropical zero-temperature limit `logSumExp β (ℓ(x)) → tropicalMaxAffine w b x` as `β → ∞`. -/
theorem logSumExp_tendsto_tropicalMaxAffine (w : ι → E) (b : ι → ℝ) (x : E) :
    Filter.Tendsto (fun β : ℝ => logSumExp β (fun i => logit w b i x))
      Filter.atTop (nhds (tropicalMaxAffine w b x)) :=
  logSumExp_tendsto_max (fun i => logit w b i x)

end TropicalMaxAffine

end AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
