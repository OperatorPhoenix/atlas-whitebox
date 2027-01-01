import AtlasWhitebox.Foundations.TopKBatchEdgeCore
import AtlasWhitebox.Superposition.TopKRouterPolytope.BatchBiasFarkas
import EconomicNetworks.Hodge.MonotoneCycleCertificate.TopKBatchBiasCompleteness

/-!
# Shared routing margins under coordinatewise edit budgets

The feasible frontier is cut out by two finite families of inequalities.
Cycles bound the margin even if every bias is free. Open paths compare the
headroom at their endpoints and can rule out a margin on an acyclic graph.
The construction reuses the package's finite Bellman–Ford potential after
changing coordinates at the upper boundary of the box.

Classical background: Dechter, Meiri and Pearl, *Temporal Constraint Networks*
(1991), doi:10.1016/0004-3702(91)90006-6. All quantities are real-valued.
-/

namespace AtlasWhitebox.Hodge.BoxedRouterMargin

open EconomicNetworks.Hodge.MonotoneCycleCertificate
open AtlasWhitebox.Foundations.TopKBatchEdgeCore
open AtlasWhitebox.Superposition.TopKRouterPolytope

variable {n K : ℕ} {src dst : Fin K → Fin n}

private theorem walkBound {w : Fin K → ℝ} {x : Fin n → ℝ}
    {u v : Fin n} {γ : List (Fin K)}
    (hx : ∀ e ∈ γ, x (dst e) - x (src e) ≤ w e)
    (hw : IsFwdWalk src dst u v γ) :
    x v - x u ≤ dirWalkSum w γ := by
  induction γ generalizing u with
  | nil => change u = v at hw; subst v; simp [dirWalkSum]
  | cons e tl ih =>
    rw [dirWalkSum_cons]
    obtain ⟨hs, ht⟩ := hw
    subst u
    linarith [hx e (by simp), ih (fun f hf => hx f (List.mem_cons_of_mem _ hf)) ht]

private theorem shiftedWalk (w : Fin K → ℝ) (hi : Fin n → ℝ) (m : ℝ)
    {u v : Fin n} {γ : List (Fin K)} (hw : IsFwdWalk src dst u v γ) :
    dirWalkSum (fun e => w e - m + hi (src e) - hi (dst e)) γ =
      dirWalkSum w γ - m * (γ.length : ℝ) + hi u - hi v := by
  induction γ generalizing u with
  | nil => change u = v at hw; subst v; simp [dirWalkSum]
  | cons e tl ih =>
    obtain ⟨hs, ht⟩ := hw
    subst u
    rw [dirWalkSum_cons, dirWalkSum_cons, ih ht]
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one]
    ring

/-- Every point of the joint box–margin frontier is decided by cycles with at
most n edges and paths with fewer than n edges. A vertex can be pinned by
giving it equal lower and upper bounds. The empty path checks the box itself. -/
theorem boxed_margin_iff_bounded_walks
    (src dst : Fin K → Fin n) (w : Fin K → ℝ) (lo hi : Fin n → ℝ) (m : ℝ) :
    (∃ x : Fin n → ℝ, (∀ v, lo v ≤ x v ∧ x v ≤ hi v) ∧
      ∀ e, x (dst e) - x (src e) + m ≤ w e) ↔
    (∀ v γ, IsFwdWalk src dst v v γ → γ.length ≤ n →
      m * (γ.length : ℝ) ≤ dirWalkSum w γ) ∧
    (∀ u v γ, IsFwdWalk src dst u v γ → γ.length < n →
      lo v + m * (γ.length : ℝ) ≤ hi u + dirWalkSum w γ) := by
  let c := fun e => w e - m + hi (src e) - hi (dst e)
  constructor
  · rintro ⟨x, hb, he⟩
    have hedge : ∀ e, (x (dst e) - hi (dst e)) - (x (src e) - hi (src e)) ≤ c e := by
      intro e
      dsimp [c]
      linarith [he e]
    have path {u v γ} (h : IsFwdWalk src dst u v γ) :
        x v - x u + m * (γ.length : ℝ) ≤ dirWalkSum w γ := by
      have hh := walkBound (x := fun v => x v - hi v) (fun e _ => hedge e) h
      rw [show dirWalkSum c γ = _ from shiftedWalk w hi m h] at hh
      linarith
    constructor
    · intro v γ h _
      simpa using path h
    · intro u v γ h _
      linarith [path h, (hb v).1, (hb u).2]
  · rintro ⟨cycles, paths⟩
    have hc : ∀ p (γ : List (Fin K)), 0 < γ.length → γ.length ≤ n →
        IsFwdWalk src dst p p γ → 0 ≤ dirWalkSum c γ := by
      intro p γ _ hl hw
      rw [show dirWalkSum c γ = _ from shiftedWalk w hi m hw]
      linarith [cycles p γ hw hl]
    let d := bfIter src dst c n
    refine ⟨fun v => hi v + d v, ?_, ?_⟩
    · intro v
      obtain ⟨u, γ, _, hw, hval⟩ := bfIter_realized_by_walk src dst c n v
      obtain ⟨short, hl, hs, hle⟩ := exists_short_walk_le c hc _ u v γ rfl hw
      have hshift := shiftedWalk w hi m hs
      change dirWalkSum c short = _ at hshift
      have hu : d v ≤ 0 := by
        simpa [d, bfIter] using bfIter_anti src dst c (Nat.zero_le n) v
      change dirWalkSum c γ = d v at hval
      exact ⟨by linarith [paths u v short hs hl], by linarith⟩
    · intro e
      have hh := bellmanFord_potential src dst c hc e
      change d (dst e) - d (src e) ≤ w e - m + hi (src e) - hi (dst e) at hh
      linarith

section Router

open AtlasWhitebox.Superposition.TopKRouterPolytope

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

private theorem robust_pair_iff {E : ℕ} (W : Fin E → V) (x : V)
    (i j : Fin E) (b : Fin E → ℝ) (r m : ℝ) (hr : 0 ≤ r) :
    (∀ δ : V, ‖δ‖ ≤ r →
      inner ℝ (W j) (x + δ) + b j + m ≤ inner ℝ (W i) (x + δ) + b i) ↔
    b j - b i + m ≤ inner ℝ (W i - W j) x - r * ‖W i - W j‖ := by
  constructor
  · intro h
    by_cases hz : W i - W j = 0
    · have he := h 0 (by simpa using hr)
      have hij : W i = W j := sub_eq_zero.mp hz
      simp only [add_zero, hij] at he
      rw [hz]
      simpa using (show b j - b i + m ≤ 0 by linarith)
    · let δ := boundaryStep W (i, j) r
      have he := h δ (le_of_eq (norm_boundaryStep hr hz))
      have hi' : inner ℝ (W i - W j) δ = -r * ‖W i - W j‖ :=
        inner_boundaryStep (W := W) (p := (i, j)) (r := r) hz
      rw [inner_sub_left] at hi' ⊢
      simp only [inner_add_right] at he
      linarith
  · intro h δ hδ
    have hcs := (neg_le_abs (inner ℝ (W i - W j) δ)).trans
      ((abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left hδ (norm_nonneg _)))
    rw [inner_sub_left] at hcs h
    simp only [inner_add_right]
    linarith

/-- A single bounded bias meets the target margins on every closed token ball
exactly when the corrected edge gaps pass all finite cycle and path tests.
For a positive margin these inequalities imply strict top-k membership. -/
theorem robust_batch_margin_iff_bounded_walks {E T : ℕ} (W : Fin E → V)
    (X : Fin T → V) (S : Fin T → Finset (Fin E)) (lo hi : Fin E → ℝ)
    (r : Fin T → ℝ) (hr : ∀ t, 0 ≤ r t) (m : ℝ) :
    let w := fun e => batchGap W X S e - r (batchTok S e) * ‖W (batchSrc S e) - W (batchDst S e)‖
    (∃ b : Fin E → ℝ, (∀ i, lo i ≤ b i ∧ b i ≤ hi i) ∧
      ∀ t i, i ∈ S t → ∀ j, j ∉ S t → ∀ δ : V, ‖δ‖ ≤ r t →
      inner ℝ (W j) (X t + δ) + b j + m ≤ inner ℝ (W i) (X t + δ) + b i) ↔
    (∀ v γ, IsFwdWalk (batchSrc S) (batchDst S) v v γ → γ.length ≤ E →
      m * (γ.length : ℝ) ≤ dirWalkSum w γ) ∧
    ∀ u v γ, IsFwdWalk (batchSrc S) (batchDst S) u v γ → γ.length < E →
      lo v + m * (γ.length : ℝ) ≤ hi u + dirWalkSum w γ := by
  dsimp only
  rw [← boxed_margin_iff_bounded_walks]
  apply exists_congr
  intro b
  apply and_congr_right
  intro _
  constructor
  · intro h e
    exact (robust_pair_iff W _ _ _ b _ m (hr _)).mp
      (h (batchTok S e) (batchSrc S e) ((batchEdgeEquiv S e).2.1)
        (batchDst S e) ((batchEdgeEquiv S e).2.2))
  · intro h t i hi' j hj
    apply (robust_pair_iff W _ _ _ b _ m (hr _)).mpr
    simpa [batchGap, batchSrc, batchDst, batchTok] using
      h ((batchEdgeEquiv S).symm ⟨(t, i, j), ⟨hi', hj⟩⟩)

end Router

/-- One batch example can impose many edges. Whenever no shared bias works,
there is already a conflict on at most as many examples as there are experts. -/
theorem boxed_feasible_iff_small_subbatches {τ : Type*} [DecidableEq τ]
    (src dst : Fin K → Fin n) (w : Fin K → ℝ) (tag : Fin K → τ) (lo hi : Fin n → ℝ) :
    (∃ b : Fin n → ℝ, (∀ v, lo v ≤ b v ∧ b v ≤ hi v) ∧
      ∀ e, b (dst e) - b (src e) ≤ w e) ↔
    ∀ s : Finset τ, s.card ≤ n → ∃ b : Fin n → ℝ,
      (∀ v, lo v ≤ b v ∧ b v ≤ hi v) ∧
      ∀ e, tag e ∈ s → b (dst e) - b (src e) ≤ w e := by
  constructor
  · rintro ⟨b, hb, he⟩ s _
    exact ⟨b, hb, fun e _ => he e⟩
  · intro h
    have localWalk {u v γ} (hw : IsFwdWalk src dst u v γ) (hl : γ.length ≤ n) :
        ∃ b : Fin n → ℝ, (∀ z, lo z ≤ b z ∧ b z ≤ hi z) ∧ b v - b u ≤ dirWalkSum w γ := by
      have hlen : (γ.map tag).toFinset.card ≤ n :=
        (List.toFinset_card_le _).trans (by simpa using hl)
      obtain ⟨b, hb, he⟩ := h _ hlen
      exact ⟨b, hb, walkBound (fun e hm => he e (by simp [List.mem_map_of_mem hm])) hw⟩
    have box := boxed_margin_iff_bounded_walks src dst w lo hi 0
    simp only [add_zero, zero_mul] at box
    apply box.mpr
    constructor
    · intro v γ hw hl
      obtain ⟨b, _, hh⟩ := localWalk hw hl
      simpa using hh
    · intro u v γ hw hl
      obtain ⟨b, hb, hh⟩ := localWalk hw hl.le
      linarith [(hb v).1, (hb u).2]

/-- The subbatch bound is sharp even for top-1 scores, one selected expert per
token, unit margin and a single finite box. Token t compares itself with its
cyclic successor. Removing one token opens the cycle. -/
theorem top_one_subbatch_bound_sharp (n : ℕ) (hn : 2 ≤ n) :
    ∃ (scores : Fin n → Fin n → ℝ) (B : ℝ), 0 ≤ B ∧ ∀ s : Finset (Fin n),
      (∃ b : Fin n → ℝ, (∀ i, |b i| ≤ B) ∧ ∀ t ∈ s, ∀ j, j ≠ t →
        scores t j + b j + 1 ≤ scores t t + b t) ↔ s ≠ Finset.univ := by
  classical
  let next (i : Fin n) : Fin n :=
    if h : i.val + 1 < n then ⟨i.val + 1, h⟩ else ⟨0, by omega⟩
  have hnext (i : Fin n) : next i ≠ i := by
    intro h
    have hv := congrArg Fin.val h
    dsimp [next] at hv
    split at hv <;> simp at hv
    omega
  let scores (t j : Fin n) : ℝ := if j = t ∨ j = next t then 0 else -(n : ℝ)
  refine ⟨scores, n, Nat.cast_nonneg _, fun s => ⟨?_, ?_⟩⟩
  · rintro ⟨b, _, hb⟩ rfl
    haveI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
    obtain ⟨t, ht, hmin⟩ := Finset.exists_min_image Finset.univ b Finset.univ_nonempty
    have hsucc := hb t ht (next t) (hnext t)
    simp [scores] at hsucc
    linarith [hmin (next t) (Finset.mem_univ _)]
  · intro hs
    obtain ⟨q, hq⟩ : ∃ q, q ∉ s := by
      by_contra! h
      exact hs (Finset.eq_univ_of_forall h)
    let dist (i : Fin n) := if i.val ≤ q.val then q.val - i.val else n + q.val - i.val
    have hdist (i : Fin n) : dist i < n := by
      simp only [dist]; split <;> omega
    have hstep {t : Fin n} (ht : t ≠ q) : dist (next t) + 1 = dist t := by
      have hne : t.val ≠ q.val := fun h => ht (Fin.ext h)
      dsimp [dist, next]
      split_ifs <;> simp_all <;> omega
    refine ⟨fun i => (dist i : ℝ), ?_, ?_⟩
    · intro i
      rw [abs_of_nonneg (Nat.cast_nonneg _)]
      change (dist i : ℝ) ≤ (n : ℝ)
      exact_mod_cast (hdist i).le
    · intro t ht j hj
      have htq : t ≠ q := fun h => hq (h ▸ ht)
      by_cases h : j = next t
      · subst j
        simpa [scores] using (show (dist (next t) : ℝ) + 1 ≤ (dist t : ℝ) by
          exact_mod_cast (hstep htq).le)
      · simp [scores, hj, h]
        have hh : (dist j : ℝ) + 1 ≤ (n : ℝ) := by exact_mod_cast hdist j
        linarith [Nat.cast_nonneg (α := ℝ) (dist t)]

end AtlasWhitebox.Hodge.BoxedRouterMargin
