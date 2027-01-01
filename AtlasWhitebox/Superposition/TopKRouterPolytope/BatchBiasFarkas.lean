import Mathlib
import VerificationKernel.Kernel.Source.FarkasReduced
import AtlasWhitebox.Superposition.TopKRouterPolytope.ConeAndWallBall

/-!
# Batch Load-Bias Convex Polyhedron, Cycle Infeasibility & `FarkasReduced` Bridge

Defines the feasible batch load-balancing bias polyhedron `BatchBiasPolyhedron W X S`, proves its
convexity and uniform-shift invariance, proves directed-cycle and two-token-inversion impossibility
certificates, and bridges difference-constraint and cycle infeasibility directly to
`VerificationKernel.Kernel.Source.FarkasReduced` (`farkas_rect`).
-/

namespace AtlasWhitebox.Superposition.TopKRouterPolytope

open scoped BigOperators Matrix
open Finset

section BatchBiasPolyhedron

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι τ : Type*}

/-- Feasible batch load-balancing bias polyhedron: all expert bias vectors `b : ι → ℝ` such that
every token `t : τ` strictly routes to its target expert subset `S t`. -/
def BatchBiasPolyhedron (W : ι → V) (X : τ → V) (S : τ → Finset ι) : Set (ι → ℝ) :=
  {b : ι → ℝ | ∀ t : τ, ∀ i ∈ S t, ∀ j ∉ S t, inner ℝ (W j - W i) (X t) < b i - b j}

/-- Equivalent biased-logit characterization: `⟨W_j, x_t⟩ + b_j < ⟨W_i, x_t⟩ + b_i`. -/
theorem mem_batchBiasPolyhedron_iff_biased_logit_lt (W : ι → V) (X : τ → V) (S : τ → Finset ι)
    (b : ι → ℝ) :
    b ∈ BatchBiasPolyhedron W X S ↔
      ∀ t : τ, ∀ i ∈ S t, ∀ j ∉ S t,
        inner ℝ (W j) (X t) + b j < inner ℝ (W i) (X t) + b i := by
  constructor <;> intro h t i hi j hj
  · have hlt := h t i hi j hj; rw [inner_sub_left] at hlt; linarith
  · rw [inner_sub_left]; linarith [h t i hi j hj]

/-- Equivalent difference-constraint form: `b_j - b_i < ⟨W_i - W_j, x_t⟩`. -/
theorem mem_batchBiasPolyhedron_iff_diff_lt (W : ι → V) (X : τ → V) (S : τ → Finset ι)
    (b : ι → ℝ) :
    b ∈ BatchBiasPolyhedron W X S ↔
      ∀ t : τ, ∀ i ∈ S t, ∀ j ∉ S t,
        b j - b i < inner ℝ (W i - W j) (X t) := by
  constructor <;> intro h t i hi j hj <;>
    (have hlt := h t i hi j hj; rw [inner_sub_left] at hlt ⊢; linarith)

/-- The feasible batch load-balancing bias set is a convex polyhedron. -/
theorem batchBiasPolyhedron_convex (W : ι → V) (X : τ → V) (S : τ → Finset ι) :
    Convex ℝ (BatchBiasPolyhedron W X S) := by
  intro b₁ hb₁ b₂ hb₂ u v hu hv huv t i hi j hj
  have h1 := hb₁ t i hi j hj; have h2 := hb₂ t i hi j hj
  change inner ℝ (W j - W i) (X t) < (u * b₁ i + v * b₂ i) - (u * b₁ j + v * b₂ j)
  have hcomb : u * inner ℝ (W j - W i) (X t) + v * inner ℝ (W j - W i) (X t) =
      inner ℝ (W j - W i) (X t) := by
    rw [← add_mul, huv, one_mul]
  rw [← hcomb]
  rcases eq_or_lt_of_le hu with rfl | hu_pos
  · rw [show v = 1 by linarith]; linarith
  · linarith [mul_lt_mul_of_pos_left h1 hu_pos, mul_le_mul_of_nonneg_left h2.le hv]

/-- Uniform additive shift of all expert biases leaves `BatchBiasPolyhedron` invariant. -/
theorem batchBiasPolyhedron_shift_invariant (W : ι → V) (X : τ → V) (S : τ → Finset ι)
    (b : ι → ℝ) (c : ℝ) :
    (fun i => b i + c) ∈ BatchBiasPolyhedron W X S ↔ b ∈ BatchBiasPolyhedron W X S := by
  simp only [BatchBiasPolyhedron, Set.mem_setOf_eq, add_sub_add_right_eq_sub]

/-- If every token already lies in its target unbiased Top-`k` cone, then `b = 0` is feasible. -/
theorem zero_mem_batchBiasPolyhedron_of_topKCone {W : ι → V} {X : τ → V} {S : τ → Finset ι}
    (h : ∀ t : τ, X t ∈ TopKCone W (S t)) :
    (0 : ι → ℝ) ∈ BatchBiasPolyhedron W X S := by
  rw [mem_batchBiasPolyhedron_iff_diff_lt]
  intro t i hi j hj; simpa using h t i hi j hj

/-- Telescoping identity along any directed cycle `v : Fin (m + 1) → ι` (indices modulo `m + 1`):
`∑_k (b (v (k + 1)) - b (v k)) = 0`. -/
theorem sum_cycle_diff_eq_zero (m : ℕ) (v : Fin (m + 1) → ι) (b : ι → ℝ) :
    ∑ k : Fin (m + 1), (b (v (k + 1)) - b (v k)) = 0 := by
  rw [Finset.sum_sub_distrib]
  have hshift : ∑ k : Fin (m + 1), b (v (k + 1)) = ∑ k : Fin (m + 1), b (v k) :=
    Equiv.sum_comp (Equiv.addRight (1 : Fin (m + 1))) (fun k => b (v k))
  linarith

/-- **Negative/Non-Positive Cycle Infeasibility Certificate (Strict Difference Constraints):**
If a directed cycle of strict constraints `b_{v_{k+1}} - b_{v_k} < c_k` has total capacity
`∑_k c_k ≤ 0`, no feasible potential vector `b : ι → ℝ` exists. -/
theorem strict_diff_cycle_infeasible (m : ℕ) (v : Fin (m + 1) → ι) (c : Fin (m + 1) → ℝ)
    (hsum : ∑ k : Fin (m + 1), c k ≤ 0) :
    ¬ ∃ b : ι → ℝ, ∀ k : Fin (m + 1), b (v (k + 1)) - b (v k) < c k := by
  rintro ⟨b, hb⟩
  have hlt := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun k _ => hb k
  rw [sum_cycle_diff_eq_zero] at hlt; linarith

/-- **Batch Load-Bias Impossibility Theorem:** Any directed cycle of experts `v_0 → v_1 → … → v_m → v_0`
witnessed by batch tokens `t_k` (with `v_k ∈ S(t_k)` and `v_{k+1} ∉ S(t_k)`) whose cumulative
unbiased logit gap is `≤ 0` certifies that NO batch load-balancing bias exists. -/
theorem batchBiasPolyhedron_empty_of_nonpos_cycle (m : ℕ) (W : ι → V) (X : τ → V)
    (S : τ → Finset ι) (v : Fin (m + 1) → ι) (t : Fin (m + 1) → τ)
    (hin : ∀ k : Fin (m + 1), v k ∈ S (t k))
    (hout : ∀ k : Fin (m + 1), v (k + 1) ∉ S (t k))
    (hcyc : ∑ k : Fin (m + 1), inner ℝ (W (v k) - W (v (k + 1))) (X (t k)) ≤ 0) :
    BatchBiasPolyhedron W X S = ∅ := by
  rw [Set.eq_empty_iff_forall_notMem]
  intro b hb; rw [mem_batchBiasPolyhedron_iff_diff_lt] at hb
  exact strict_diff_cycle_infeasible m v
    (fun k => inner ℝ (W (v k) - W (v (k + 1))) (X (t k))) hcyc
    ⟨b, fun k => hb (t k) (v k) (hin k) (v (k + 1)) (hout k)⟩

/-- **Two-Token Inversion Corollary (`m = 1`):** If token `t₁` selects `i` over `j` while token `t₂`
selects `j` over `i`, yet `⟨W_i - W_j, X t₁ - X t₂⟩ ≤ 0`, then no load-balancing bias exists. -/
theorem batchBiasPolyhedron_empty_of_two_token_inversion (W : ι → V) (X : τ → V)
    (S : τ → Finset ι) {t₁ t₂ : τ} {i j : ι}
    (hi₁ : i ∈ S t₁) (hj₁ : j ∉ S t₁) (hj₂ : j ∈ S t₂) (hi₂ : i ∉ S t₂)
    (hgap : inner ℝ (W i - W j) (X t₁ - X t₂) ≤ 0) :
    BatchBiasPolyhedron W X S = ∅ := by
  let v : Fin 2 → ι := ![i, j]
  let t : Fin 2 → τ := ![t₁, t₂]
  refine batchBiasPolyhedron_empty_of_nonpos_cycle 1 W X S v t
    (fun k => by fin_cases k <;> simp [v, t, hi₁, hj₂])
    (fun k => by fin_cases k <;> simp [v, t, hj₁, hi₂]) ?_
  rw [Fin.sum_univ_two]
  change inner ℝ (W i - W j) (X t₁) + inner ℝ (W j - W i) (X t₂) ≤ 0
  rw [show W j - W i = -(W i - W j) by abel, inner_neg_left]
  rw [inner_sub_right] at hgap; linarith

end BatchBiasPolyhedron

section FarkasBridge

/-- Row-wise incidence matrix for `K` difference constraints `b (dst k) - b (src k) ≤ c k` on
`Fin E`: row `k` puts `+1` at `src k` and `-1` at `dst k`, so `(G *ᵥ b)_k = b (src k) - b (dst k)`. -/
def diffIncidenceMatrix {K E : ℕ} (src dst : Fin K → Fin E) : Matrix (Fin K) (Fin E) ℝ :=
  Matrix.of fun k e => (if e = src k then (1 : ℝ) else 0) - (if e = dst k then (1 : ℝ) else 0)

theorem diffIncidenceMatrix_mulVec {K E : ℕ} (src dst : Fin K → Fin E) (b : Fin E → ℝ) (k : Fin K) :
    (diffIncidenceMatrix src dst).mulVec b k = b (src k) - b (dst k) := by
  simp [Matrix.mulVec, dotProduct, diffIncidenceMatrix, sub_mul, Finset.sum_sub_distrib]

theorem diffIncidenceMatrix_row_nonneg_iff {K E : ℕ} (src dst : Fin K → Fin E) (c : Fin K → ℝ)
    (b : Fin E → ℝ) (k : Fin K) :
    0 ≤ (diffIncidenceMatrix src dst).mulVec b k + c k ↔ b (dst k) - b (src k) ≤ c k := by
  rw [diffIncidenceMatrix_mulVec]; constructor <;> intro h <;> linarith

/-- Incidence matrix specialized to a directed `(m + 1)`-cycle `v k → v (k + 1)`. -/
def cycleIncidenceMatrix {m E : ℕ} (v : Fin (m + 1) → Fin E) : Matrix (Fin (m + 1)) (Fin E) ℝ :=
  diffIncidenceMatrix v (fun k => v (k + 1))

/-- **Exact Farkas Left-Null Annihilation:** The cycle indicator `lam = 1` lies identically in the
left null space of `cycleIncidenceMatrix v` (`1ᵀ G = 0`, discrete flow conservation `∂γ = 0`). -/
theorem cycle_indicator_in_left_null (m E : ℕ) (v : Fin (m + 1) → Fin E) :
    Matrix.vecMul (fun _ : Fin (m + 1) => (1 : ℝ)) (cycleIncidenceMatrix v) = 0 := by
  ext e
  simp only [Matrix.vecMul, dotProduct, cycleIncidenceMatrix, diffIncidenceMatrix,
    Matrix.of_apply, one_mul, Pi.zero_apply, Finset.sum_sub_distrib]
  have hshift : ∑ k : Fin (m + 1), (if e = v (k + 1) then (1 : ℝ) else 0) =
      ∑ k : Fin (m + 1), (if e = v k then (1 : ℝ) else 0) :=
    Equiv.sum_comp (Equiv.addRight (1 : Fin (m + 1))) (fun k => if e = v k then (1 : ℝ) else 0)
  linarith

/-- **Non-Strict Negative-Cycle Infeasibility via `FarkasReduced.farkas_rect`:** Any cycle with
strictly negative weight sum `∑ c_k < 0` is directly refuted by `farkas_rect` with dual ray `1`. -/
theorem cycle_infeasible_nonstrict_via_farkas (m E : ℕ) (v : Fin (m + 1) → Fin E)
    (c : Fin (m + 1) → ℝ) (hneg : ∑ k : Fin (m + 1), c k < 0) :
    ¬ ∃ b : Fin E → ℝ, ∀ k : Fin (m + 1), b (v (k + 1)) - b (v k) ≤ c k := by
  have hfarkas := VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect (m + 1) E
    (cycleIncidenceMatrix v) c (fun _ => (1 : ℝ)) (fun _ => zero_le_one)
    (cycle_indicator_in_left_null m E v) (by simpa [dotProduct] using hneg)
  rintro ⟨b, hb⟩
  exact hfarkas ⟨b, fun k => (diffIncidenceMatrix_row_nonneg_iff v (fun j => v (j + 1)) c b k).mpr (hb k)⟩

/-- **General Circulation Farkas Infeasibility (Strict Difference Constraints):** Any nonnegative
dual circulation `lam ≥ 0` with `0 < ∑ lam`, flow conservation `lam G = 0`, and `lam · c ≤ 0`
directly discharges strict infeasibility through `FarkasReduced.farkas_rect` by absorbing the
positive minimum slack `ε > 0` into `c' = c - ε`. -/
theorem circulation_infeasible_strict_via_farkas (K E : ℕ) (src dst : Fin K → Fin E)
    (c lam : Fin K → ℝ) (hpos : ∀ k, 0 ≤ lam k) (hsum_pos : 0 < ∑ k : Fin K, lam k)
    (hker : Matrix.vecMul lam (diffIncidenceMatrix src dst) = 0) (hnonpos : lam ⬝ᵥ c ≤ 0) :
    ¬ ∃ b : Fin E → ℝ, ∀ k : Fin K, b (dst k) - b (src k) < c k := by
  have hne : (Finset.univ : Finset (Fin K)).Nonempty := by_contra fun h => by
    rw [Finset.not_nonempty_iff_eq_empty] at h; rw [h, Finset.sum_empty] at hsum_pos
    exact lt_irrefl 0 hsum_pos
  rintro ⟨b, hb⟩
  let slack : Fin K → ℝ := fun k => c k - (b (dst k) - b (src k))
  let ε : ℝ := Finset.univ.inf' hne slack
  have hε_pos : 0 < ε := by
    rw [Finset.lt_inf'_iff]; intro k _; dsimp [slack]; linarith [hb k]
  let c' : Fin K → ℝ := fun k => c k - ε
  have hdot' : lam ⬝ᵥ c' < 0 := by
    have hcalc : lam ⬝ᵥ c' = lam ⬝ᵥ c - ε * ∑ k : Fin K, lam k := by
      simp only [dotProduct, c', mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
      congr 1; exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    linarith [mul_pos hε_pos hsum_pos]
  refine VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect K E
    (diffIncidenceMatrix src dst) c' lam hpos hker hdot' ⟨b, fun k => ?_⟩
  rw [diffIncidenceMatrix_row_nonneg_iff]
  have hε_le : ε ≤ slack k := Finset.inf'_le slack (Finset.mem_univ k)
  dsimp [c', slack] at hε_le ⊢; linarith

/-- **Strict Non-Positive Cycle Infeasibility via `FarkasReduced.farkas_rect`:** Specializes
`circulation_infeasible_strict_via_farkas` to the cycle indicator `lam = 1` (`cycle_indicator_in_left_null`). -/
theorem cycle_infeasible_strict_via_farkas (m E : ℕ) (v : Fin (m + 1) → Fin E)
    (c : Fin (m + 1) → ℝ) (hnonpos : ∑ k : Fin (m + 1), c k ≤ 0) :
    ¬ ∃ b : Fin E → ℝ, ∀ k : Fin (m + 1), b (v (k + 1)) - b (v k) < c k :=
  circulation_infeasible_strict_via_farkas (m + 1) E v (fun k => v (k + 1)) c (fun _ => (1 : ℝ))
    (fun _ => zero_le_one) (by simp; positivity) (cycle_indicator_in_left_null m E v)
    (by simpa [dotProduct] using hnonpos)

/-- **Batch Load-Bias Polyhedron Empty via General Farkas Circulation:** Any nonnegative dual
circulation on `K` active batch constraints `(src k ∈ S (t k), dst k ∉ S (t k))` with
`lam G = 0` and `lam · gap ≤ 0` certifies `BatchBiasPolyhedron W X S = ∅` via `farkas_rect`. -/
theorem batchBiasPolyhedron_empty_of_farkas_circulation {V : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] {τ : Type*} (K E : ℕ) (W : Fin E → V) (X : τ → V)
    (S : τ → Finset (Fin E)) (src dst : Fin K → Fin E) (t : Fin K → τ) (lam : Fin K → ℝ)
    (hin : ∀ k : Fin K, src k ∈ S (t k))
    (hout : ∀ k : Fin K, dst k ∉ S (t k))
    (hpos : ∀ k : Fin K, 0 ≤ lam k)
    (hsum_pos : 0 < ∑ k : Fin K, lam k)
    (hker : Matrix.vecMul lam (diffIncidenceMatrix src dst) = 0)
    (hnonpos : lam ⬝ᵥ (fun k => inner ℝ (W (src k) - W (dst k)) (X (t k))) ≤ 0) :
    BatchBiasPolyhedron W X S = ∅ := by
  rw [Set.eq_empty_iff_forall_notMem]
  intro b hb; rw [mem_batchBiasPolyhedron_iff_diff_lt] at hb
  exact circulation_infeasible_strict_via_farkas K E src dst
    (fun k => inner ℝ (W (src k) - W (dst k)) (X (t k))) lam hpos hsum_pos hker hnonpos
    ⟨b, fun k => hb (t k) (src k) (hin k) (dst k) (hout k)⟩

/-- **Batch Load-Bias Polyhedron Empty via Cycle Farkas Certificate:** Discharges batch bias
impossibility for a non-positive directed cycle directly through `FarkasReduced.farkas_rect`. -/
theorem batchBiasPolyhedron_empty_of_cycle_via_farkas {V : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] {τ : Type*} (m E : ℕ) (W : Fin E → V) (X : τ → V)
    (S : τ → Finset (Fin E)) (v : Fin (m + 1) → Fin E) (t : Fin (m + 1) → τ)
    (hin : ∀ k : Fin (m + 1), v k ∈ S (t k))
    (hout : ∀ k : Fin (m + 1), v (k + 1) ∉ S (t k))
    (hcyc : ∑ k : Fin (m + 1), inner ℝ (W (v k) - W (v (k + 1))) (X (t k)) ≤ 0) :
    BatchBiasPolyhedron W X S = ∅ :=
  batchBiasPolyhedron_empty_of_farkas_circulation (m + 1) E W X S v (fun k => v (k + 1)) t
    (fun _ => (1 : ℝ)) hin hout (fun _ => zero_le_one) (by simp; positivity)
    (cycle_indicator_in_left_null m E v) (by simpa [dotProduct] using hcyc)

end FarkasBridge

end AtlasWhitebox.Superposition.TopKRouterPolytope
