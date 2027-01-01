import Mathlib
import AtlasWhitebox.RDT.FiberedChartAtlasMonodromyAndDescent

/-!
# Stabilized Future-Behavior Quotients (`E_n → E_∞`) & Quantitative Metric Holonomy (`F4`/`F5` Bridge)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization lifting discrete 1-step fibered chart atlases to
multi-step stabilized quotients and quantitative metric holonomy:

1. **Finite-Horizon Equivalence Filtration (`E_n`) & Infinite-Horizon Quotient (`E_∞`) (`QH1`):**
   - `horizonEq step obs n x y`: agreement on observations over steps `0 .. n - 1`.
   - `infHorizonEq step obs x y`: agreement across all future steps `k : ℕ`.
   - `horizonEq_equivalence`, `horizonEq_antitone`, `infHorizonEq_iff_forall_horizonEq`.
   - `finite_horizon_stabilization_implies_inf_and_bisimulation`: if `E_n` stabilizes in one step
     (`E_n ≤ E_{n+1}`), then `E_n` is forward `step`-invariant (a bisimulation congruence) and
     collapses the entire infinite tower (`E_n = E_∞`).
   - `strict_refinement_before_stabilization_witness`: concrete `Fin 3` shift proving 1-step
     agreement (`E_1`) strictly fails to imply 2-step agreement (`E_2`).
2. **Quantitative Contractive vs. Secular Metric Holonomy (`QH2`):**
   - `contractive_loop_holonomy_geometric_decay`: for any `ρ`-contractive loop monodromy
     `L : M → M` (`0 ≤ ρ`, `dist (L x) (L y) ≤ ρ * dist x y`), loop iteration contracts fiber
     differences geometrically (`ρ^n * dist x y`) and satisfies the exact geometric drift bound
     `dist (L^[n] s) s ≤ (∑ k ∈ range n, ρ^k) * dist (L s) s` (and `≤ dist (L s) s / (1 - ρ)` when
     `ρ < 1`).
   - `isometric_holonomy_unbounded_drift_witness`: on `ℝ` with zero-dissipation shift `L x = x + δ`
     (`δ > 0`, `ρ = 1`), iterated loop holonomy grows linearly (`n * δ`) without bound.
3. **Approximate Overlap Cocycle Composition (`QH3`):**
   - `approximate_cocycle_triangle_composition`: if `g₂₃` is `K`-Lipschitz and pairwise overlap
     defects are bounded by `δ₁, δ₂`, then composed transport defect is bounded by `K * δ₁ + δ₂`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.StabilizedFiberQuotientsAndMetricHolonomy

open scoped BigOperators
open Finset

/-! ## Section 1: Finite-Horizon Quotients (`E_n → E_∞`) & Bisimulation Stabilization (`QH1`) -/

/-- `n`-step observational equivalence `E_n` for deterministic dynamics `(step, obs)`. -/
def horizonEq {S O : Type*} (step : S → S) (obs : S → O) (n : ℕ) (x y : S) : Prop :=
  ∀ k < n, obs (step^[k] x) = obs (step^[k] y)

/-- Infinite-horizon observational equivalence `E_∞`. -/
def infHorizonEq {S O : Type*} (step : S → S) (obs : S → O) (x y : S) : Prop :=
  ∀ k : ℕ, obs (step^[k] x) = obs (step^[k] y)

/-- Each `E_n` is an equivalence relation on `S`. -/
theorem horizonEq_equivalence {S O : Type*} (step : S → S) (obs : S → O) (n : ℕ) :
    Equivalence (horizonEq step obs n) where
  refl _ _ _ := rfl
  symm h k hk := (h k hk).symm
  trans h1 h2 k hk := (h1 k hk).trans (h2 k hk)

/-- Higher horizons refine lower horizons (`m ≤ n → E_n ≤ E_m`). -/
theorem horizonEq_antitone {S O : Type*} (step : S → S) (obs : S → O) {m n : ℕ}
    (hmn : m ≤ n) {x y : S} (h : horizonEq step obs n x y) :
    horizonEq step obs m x y :=
  fun k hk => h k (lt_of_lt_of_le hk hmn)

/-- `E_∞` is the exact intersection `⋂_n E_n` of all finite-horizon equivalences. -/
theorem infHorizonEq_iff_forall_horizonEq {S O : Type*} (step : S → S) (obs : S → O) (x y : S) :
    infHorizonEq step obs x y ↔ ∀ n : ℕ, horizonEq step obs n x y := by
  constructor
  · intro h n k _; exact h k
  · intro h k; exact h (k + 1) k (Nat.lt_succ_self k)

/-- **One-Step Stabilization Collapses `E_n → E_∞` and Certifies Forward Bisimulation (`QH1a`):**
    If `E_n` does not strictly refine at `n + 1` (`∀ x y, E_n x y → E_{n+1} x y`), then:
    1. `E_n` is a forward congruence (`E_n x y → E_n (step x) (step y)`), and
    2. `E_n x y ↔ E_∞ x y` identically for all `x, y : S`. -/
theorem finite_horizon_stabilization_implies_inf_and_bisimulation {S O : Type*}
    (step : S → S) (obs : S → O) (n : ℕ)
    (hstab : ∀ x y, horizonEq step obs n x y → horizonEq step obs (n + 1) x y) :
    (∀ x y, horizonEq step obs n x y → horizonEq step obs n (step x) (step y)) ∧
    (∀ x y, horizonEq step obs n x y ↔ infHorizonEq step obs x y) := by
  have hcong : ∀ x y, horizonEq step obs n x y → horizonEq step obs n (step x) (step y) := by
    intro x y hxy k hk
    have hnext := hstab x y hxy (k + 1) (Nat.succ_lt_succ hk)
    simpa [Function.iterate_succ_apply] using hnext
  have hiter : ∀ m x y, horizonEq step obs n x y →
      horizonEq step obs n (step^[m] x) (step^[m] y) := by
    intro m
    induction m with
    | zero => intro x y h; simpa using h
    | succ m ih =>
      intro x y h
      have h1 := ih x y h
      have h2 := hcong _ _ h1
      simpa [Function.iterate_succ_apply'] using h2
  refine ⟨hcong, fun x y => ⟨fun hxy k => ?_, fun hinf k _ => hinf k⟩⟩
  have hstepk := hiter k x y hxy
  have h0 := hstab _ _ hstepk 0 (Nat.zero_lt_succ n)
  simpa using h0

/-- **Strict Refinement Witness Before Stabilization (`QH1b`):**
    On `Fin 3` with shift `0 ↦ 1 ↦ 2 ↦ 2` and readout `obs i = (i == 2)`, states `0` and `1`
    agree at horizon `1` (`E_1`) yet separate at horizon `2` (`¬ E_2`), witnessing why 1-step
    chart winners do not determine multi-step fiber equivalence. -/
theorem strict_refinement_before_stabilization_witness :
    let step : Fin 3 → Fin 3 := fun i => if i = 0 then 1 else 2
    let obs : Fin 3 → Bool := fun i => decide (i = 2)
    horizonEq step obs 1 0 1 ∧ ¬ horizonEq step obs 2 0 1 := by
  intro step obs
  constructor
  · intro k hk
    have hk0 : k = 0 := by omega
    subst hk0
    decide
  · intro h2
    have h1 := h2 1 (by decide)
    simp [step, obs] at h1

/-! ## Section 2: Quantitative Contractive vs. Secular Metric Holonomy (`QH2`) -/

/-- **Contractive Loop Holonomy Geometric Decay & Uniform Drift Ceiling (`QH2a`):**
    If loop monodromy `L : M → M` is `ρ`-contractive (`0 ≤ ρ`, `dist (L x) (L y) ≤ ρ * dist x y`),
    then for every `n : ℕ`:
    1. `dist (L^[n] x) (L^[n] y) ≤ ρ ^ n * dist x y`,
    2. `dist (L^[n] s) s ≤ (∑ k ∈ range n, ρ ^ k) * dist (L s) s`, and
    3. when `ρ < 1`, `dist (L^[n] s) s ≤ dist (L s) s / (1 - ρ)` uniformly for all `n`. -/
theorem contractive_loop_holonomy_geometric_decay {M : Type*} [PseudoMetricSpace M]
    (L : M → M) (ρ : ℝ) (hρ0 : 0 ≤ ρ)
    (hcon : ∀ x y, dist (L x) (L y) ≤ ρ * dist x y) :
    (∀ n x y, dist (L^[n] x) (L^[n] y) ≤ ρ ^ n * dist x y) ∧
    (∀ n s, dist (L^[n] s) s ≤ (∑ k ∈ Finset.range n, ρ ^ k) * dist (L s) s) ∧
    (ρ < 1 → ∀ n s, dist (L^[n] s) s ≤ dist (L s) s / (1 - ρ)) := by
  have hpow : ∀ n x y, dist (L^[n] x) (L^[n] y) ≤ ρ ^ n * dist x y := by
    intro n
    induction n with
    | zero => intro x y; simp
    | succ n ih =>
      intro x y
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      have h1 := hcon (L^[n] x) (L^[n] y)
      have h2 := mul_le_mul_of_nonneg_left (ih x y) hρ0
      calc dist (L (L^[n] x)) (L (L^[n] y))
          ≤ ρ * dist (L^[n] x) (L^[n] y) := h1
        _ ≤ ρ * (ρ ^ n * dist x y) := h2
        _ = ρ ^ (n + 1) * dist x y := by ring
  have hsum : ∀ n s, dist (L^[n] s) s ≤ (∑ k ∈ Finset.range n, ρ ^ k) * dist (L s) s := by
    intro n s
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, add_mul]
      have hstep : dist (L^[n + 1] s) (L^[n] s) ≤ ρ ^ n * dist (L s) s := by
        simpa [Function.iterate_succ_apply] using hpow n (L s) s
      calc dist (L^[n + 1] s) s
          ≤ dist (L^[n + 1] s) (L^[n] s) + dist (L^[n] s) s := dist_triangle _ _ _
        _ ≤ ρ ^ n * dist (L s) s + (∑ k ∈ Finset.range n, ρ ^ k) * dist (L s) s :=
            add_le_add hstep ih
        _ = (∑ k ∈ Finset.range n, ρ ^ k) * dist (L s) s + ρ ^ n * dist (L s) s := by ring
  refine ⟨hpow, hsum, fun hρ1 n s => ?_⟩
  have hden : 0 < 1 - ρ := by linarith
  have hgeom : (∑ k ∈ Finset.range n, ρ ^ k) * (1 - ρ) = 1 - ρ ^ n := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, add_mul, ih]
      ring
  have hsum_le : ∑ k ∈ Finset.range n, ρ ^ k ≤ 1 / (1 - ρ) := by
    rw [le_div_iff₀ hden, hgeom]
    have hnn : 0 ≤ ρ ^ n := pow_nonneg hρ0 n
    linarith
  have hd_nn : 0 ≤ dist (L s) s := dist_nonneg
  calc dist (L^[n] s) s
      ≤ (∑ k ∈ Finset.range n, ρ ^ k) * dist (L s) s := hsum n s
    _ ≤ (1 / (1 - ρ)) * dist (L s) s := mul_le_mul_of_nonneg_right hsum_le hd_nn
    _ = dist (L s) s / (1 - ρ) := by ring

/-- **Zero-Dissipation Isometric Holonomy Produces Unbounded Secular Drift (`QH2b`):**
    On `ℝ` with `L x = x + δ` (`δ > 0`, `ρ = 1`), iterating the loop gives `dist (L^[n] s) s = n * δ`,
    exceeding every finite drift ceiling `B`. -/
theorem isometric_holonomy_unbounded_drift_witness (δ : ℝ) (hδ : 0 < δ) (s B : ℝ) :
    let L : ℝ → ℝ := fun x => x + δ
    (∀ n : ℕ, L^[n] s = s + (n : ℝ) * δ) ∧
    (∃ n : ℕ, B < dist (L^[n] s) s) := by
  intro L
  have hiter : ∀ n : ℕ, L^[n] s = s + (n : ℝ) * δ := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      dsimp only [L]
      push_cast
      ring
  refine ⟨hiter, ?_⟩
  obtain ⟨n, hn⟩ := exists_nat_gt (B / δ)
  refine ⟨n, ?_⟩
  rw [hiter n, Real.dist_eq]
  have hsub : s + (n : ℝ) * δ - s = (n : ℝ) * δ := by ring
  rw [hsub, abs_of_nonneg (mul_nonneg (Nat.cast_nonneg n) hδ.le)]
  exact (div_lt_iff₀ hδ).mp hn

/-! ## Section 3: Approximate Overlap Cocycle Composition Bound (`QH3`) -/

/-- **Approximate Overlap Cocycle Composition (`QH3`):**
    If overlap transition `g₂₃` is `K`-Lipschitz (`K ≥ 0`) and local overlap matching defects are
    bounded by `δ₁, δ₂`, then composed transport obeys `dist (g₂₃ (g₁₂ s₁)) s₃ ≤ K * δ₁ + δ₂`. -/
theorem approximate_cocycle_triangle_composition {M : Type*} [PseudoMetricSpace M]
    (g₁₂ g₂₃ : M → M) (K δ₁ δ₂ : ℝ) (hK : 0 ≤ K)
    (hlip : ∀ x y, dist (g₂₃ x) (g₂₃ y) ≤ K * dist x y)
    (s₁ s₂ s₃ : M) (h1 : dist (g₁₂ s₁) s₂ ≤ δ₁) (h2 : dist (g₂₃ s₂) s₃ ≤ δ₂) :
    dist (g₂₃ (g₁₂ s₁)) s₃ ≤ K * δ₁ + δ₂ := by
  calc dist (g₂₃ (g₁₂ s₁)) s₃
      ≤ dist (g₂₃ (g₁₂ s₁)) (g₂₃ s₂) + dist (g₂₃ s₂) s₃ := dist_triangle _ _ _
    _ ≤ K * dist (g₁₂ s₁) s₂ + δ₂ := add_le_add (hlip _ _) h2
    _ ≤ K * δ₁ + δ₂ := by linarith [mul_le_mul_of_nonneg_left h1 hK]

end AtlasWhitebox.RDT.StabilizedFiberQuotientsAndMetricHolonomy
