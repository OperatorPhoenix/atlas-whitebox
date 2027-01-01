import AtlasWhitebox.Crystallization.CausalAbstractionCrystallization.TowerAndHorizonInheritance

/-!
# Causal Abstraction Crystallization — UnfaithfulnessAndMibBridge

Finite-path behavioral separation, Moore-bounded unfaithfulness witnesses,
exact `≥ 1/2` interchange-intervention disagreement and `L∞`/`L²` floors,
`delaySystem k` tightness, and the `MibAlgebra` `(CPR, CMD)` faithfulness-gap bridge.
-/

namespace AtlasWhitebox.Crystallization.CausalAbstractionCrystallization

set_option autoImplicit false

open scoped BigOperators
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open EconomicNetworks.Foundations.GluingObstructionSpine
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 4: Finite-Witness Unfaithfulness Obstruction & `≥ 1/2` Interchange Disagreement -/

section UnfaithfulnessObstruction

universe uSemantic uState uState'

variable {D : OutcomeDoctrine.{uSemantic}} {G : GeneratorRoster D}
  {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- Immediate outcome-head agreement: two outcomes share the same constructor (`live`/`nonlive`/
`excluded`), tag, and label/payload (ignoring successor state identity on `live`). -/
def OutcomeHeadEq
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {c : D.Color} {a : D.Generator c} (u v : D.Outcome X.State a) : Prop :=
  OutcomeDoctrine.Outcome.Rel (fun _ _ _ => True) u v

/-- Helper inverting `OutcomeHeadEq` on two `.live` outcomes without renaming successor states. -/
theorem outcomeHeadEq_live_inv
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {c : D.Color} {a : D.Generator c}
    {tx ty : D.LiveTag a} {lx : D.LiveLabel a tx} {ly : D.LiveLabel a ty}
    {nx : X.State (D.target a tx)} {ny : X.State (D.target a ty)}
    (h : OutcomeHeadEq (X := X) (OutcomeDoctrine.Outcome.live tx lx nx)
      (OutcomeDoctrine.Outcome.live ty ly ny)) :
    ∃ ht : tx = ty, ht ▸ lx = ly := by
  cases h; exact ⟨rfl, rfl⟩

/-- A finite-horizon relation `DepthRelation X n` propagates along any shared live intervention
path `p` of length `≤ n`, decreasing the remaining horizon by `p.length`. -/
theorem depthRelation_along_liveThread
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O) :
    ∀ {c d : D.Color} {p : Path G c d} {x y : X.State c} {n : ℕ},
      p.length ≤ n → DepthRelation X n c x y →
      (thx : LiveThread X p x) → (thy : LiveThread X p y) →
      DepthRelation X (n - p.length) d thx.finish thy.finish
  | _, _, .nil _, _, _, _, _, hrel, .nil _, .nil _ => by simpa [LiveThread.finish] using hrel
  | _, _, .cons edge tailPath, _, _, 0, hlen, _, .cons _ _ _ _ _ _, .cons _ _ _ _ _ _ => by simp at hlen
  | _, _, .cons edge tailPath, _, _, m + 1, hlen, hrel,
      .cons _ _ _ _ realx tailx, .cons _ _ _ _ realy taily => by
    have hstep := hrel.2 edge.generator
    rw [realx, realy] at hstep
    cases hstep with
    | live _ _ hnext =>
      simpa [LiveThread.finish, Path.length_cons, Nat.succ_sub_succ] using
        depthRelation_along_liveThread X (Nat.le_of_succ_le_succ hlen) hnext tailx taily

/-- **Exact Finite-Path Characterization of Behavioral Separation (`¬ DepthRelation X n c x y`):**
Two states `x, y : X.State c` separate by horizon `n` **if and only if** there exists a literal
finite intervention path `p : Path G c d` realized from both `x` and `y` such that EITHER:
- `p.length ≤ n` and an observation `i : O.Name d` distinguishes the endpoints
  (`X.observe i thx.finish ≠ X.observe i thy.finish`), OR
- `p.length < n` and a final intervention `a : G.Generator d` yields distinct immediate outcome
  heads (`¬ OutcomeHeadEq (X.evaluate a thx.finish) (X.evaluate a thy.finish)`). -/
theorem distinguishing_path_iff_not_depthRelation
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (n : ℕ) (c : D.Color) (x y : X.State c) :
    ¬ DepthRelation X n c x y ↔
      ∃ (d : D.Color) (p : Path G c d) (thx : LiveThread X p x) (thy : LiveThread X p y),
        (p.length ≤ n ∧ ∃ i : O.Name d, X.observe i thx.finish ≠ X.observe i thy.finish) ∨
        (p.length < n ∧ ∃ a : G.Generator d,
          ¬ OutcomeHeadEq (X.evaluate a thx.finish) (X.evaluate a thy.finish)) := by
  constructor
  · intro hnot
    induction n generalizing c x y with
    | zero =>
      have hnotObs : ¬ PresentEquivalent X c x y := hnot
      unfold PresentEquivalent at hnotObs; push Not at hnotObs
      rcases hnotObs with ⟨i, hi⟩
      exact ⟨c, .nil c, .nil x, .nil y, Or.inl ⟨le_rfl, i, hi⟩⟩
    | succ n ih =>
      by_cases hobs : PresentEquivalent X c x y
      · have hnotAll : ¬ ∀ a : G.Generator c,
            OutcomeDoctrine.Outcome.Rel (DepthRelation X n) (X.evaluate a x) (X.evaluate a y) :=
          fun hall => hnot ⟨hobs, hall⟩
        push Not at hnotAll
        rcases hnotAll with ⟨a, hnotRel⟩
        by_cases hhead : OutcomeHeadEq (X.evaluate a x) (X.evaluate a y)
        · generalize hx : X.evaluate a x = ox at hhead hnotRel
          generalize hy : X.evaluate a y = oy at hhead hnotRel
          cases hhead with
          | @live tag label nextx nexty _ =>
            have hnotNext : ¬ DepthRelation X n (D.target a.1 tag) nextx nexty :=
              fun hrel => hnotRel (OutcomeDoctrine.Outcome.Rel.live tag label hrel)
            rcases ih (D.target a.1 tag) nextx nexty hnotNext with ⟨d, p, thx, thy, hdist⟩
            let edge : LiveEdge G c := { generator := a, tag := tag }
            exact ⟨d, .cons edge p, .cons edge p label nextx hx thx, .cons edge p label nexty hy thy,
              hdist.imp (fun ⟨hl, i, hi⟩ => ⟨Nat.succ_le_succ hl, i, hi⟩)
                        (fun ⟨hl, b, hb⟩ => ⟨Nat.succ_lt_succ hl, b, hb⟩)⟩
          | nonlive tag payload => exact absurd (OutcomeDoctrine.Outcome.Rel.nonlive tag payload) hnotRel
          | excluded wx wy => exact absurd (OutcomeDoctrine.Outcome.Rel.excluded wx wy) hnotRel
        · exact ⟨c, .nil c, .nil x, .nil y, Or.inr ⟨Nat.zero_lt_succ n, a, hhead⟩⟩
      · unfold PresentEquivalent at hobs; push Not at hobs
        rcases hobs with ⟨i, hi⟩
        exact ⟨c, .nil c, .nil x, .nil y, Or.inl ⟨Nat.zero_le _, i, hi⟩⟩
  · rintro ⟨d, p, thx, thy, ⟨hlen, i, hi⟩ | ⟨hlt, a, ha⟩⟩ hrel
    · exact hi (depthRelation_le_of_le X (Nat.zero_le _)
        (depthRelation_along_liveThread X hlen hrel thx thy) i)
    · have h1 := depthRelation_le_of_le X (Nat.le_sub_of_add_le (by omega) : 1 ≤ n - p.length)
        (depthRelation_along_liveThread X (Nat.le_of_lt hlt) hrel thx thy)
      exact ha (OutcomeDoctrine.Outcome.Rel.mono (fun _ _ _ _ => trivial) (h1.2 a))

/-- **Finite-Carrier Unfaithfulness Witness Theorem (`N - 1` Moore Bound):**
On ANY finite-carrier deterministic system `X` with `N = Fintype.card (Σ c, X.State c)` states,
if a surjective proposed alignment `τ : X.State ↠ S` fails to factor through `CrystalState X`,
then there exist colliding states `x, y : X.State c` (`τ c x = τ c y`) and a literal finite
intervention path `p : Path G c d` of length `≤ N - 1` witnessing an explicit observable or
outcome-head interchange mismatch between `x` and `y`. -/
theorem unfaithful_alignment_finite_witness
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    {S : D.Color → Type uState'} (τ : (c : D.Color) → X.State c → S c)
    (hsurj : ∀ c, Function.Surjective (τ c))
    (hunfaithful : ¬ ∃ h : (c : D.Color) → S c → CrystalState X c,
      ∀ c x, h c (τ c x) = crystalQuotient X c x) :
    let N := Fintype.card (Σ c : D.Color, X.State c)
    ∃ (c : D.Color) (x y : X.State c),
      τ c x = τ c y ∧
      ∃ (d : D.Color) (p : Path G c d) (thx : LiveThread X p x) (thy : LiveThread X p y),
        (p.length ≤ N - 1 ∧ ∃ i : O.Name d, X.observe i thx.finish ≠ X.observe i thy.finish) ∨
        (p.length < N - 1 ∧ ∃ a : G.Generator d,
          ¬ OutcomeHeadEq (X.evaluate a thx.finish) (X.evaluate a thy.finish)) := by
  intro N
  have hnotker : ¬ ∀ c (x y : X.State c), τ c x = τ c y → FutureEquivalent X c x y :=
    fun hker => hunfaithful ((crystal_factors_through_iff_kernel_le_future X S τ hsurj).mpr hker)
  push Not at hnotker
  rcases hnotker with ⟨c, x, y, hcoll, hnotfe⟩
  exact ⟨c, x, y, hcoll, (distinguishing_path_iff_not_depthRelation X (N - 1) c x y).mp
    (fun h => hnotfe ((finite_carrier_moore_bound X c x y).mpr h))⟩

/-- **Split-Observation Finite-Carrier Unfaithfulness Witness Theorem (`N - 2` Moore Bound):**
Whenever `X` has at least two states with distinct present observations, every unfaithful surjective
alignment `τ` admits a colliding pair `(x, y)` with a distinguishing intervention witness of length
`≤ N - 2`. -/
theorem unfaithful_alignment_finite_witness_of_obs_split
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (hsplit : ∃ (c₀ : D.Color) (u v : X.State c₀), ¬ PresentEquivalent X c₀ u v)
    {S : D.Color → Type uState'} (τ : (c : D.Color) → X.State c → S c)
    (hsurj : ∀ c, Function.Surjective (τ c))
    (hunfaithful : ¬ ∃ h : (c : D.Color) → S c → CrystalState X c,
      ∀ c x, h c (τ c x) = crystalQuotient X c x) :
    let N := Fintype.card (Σ c : D.Color, X.State c)
    ∃ (c : D.Color) (x y : X.State c),
      τ c x = τ c y ∧
      ∃ (d : D.Color) (p : Path G c d) (thx : LiveThread X p x) (thy : LiveThread X p y),
        (p.length ≤ N - 2 ∧ ∃ i : O.Name d, X.observe i thx.finish ≠ X.observe i thy.finish) ∨
        (p.length < N - 2 ∧ ∃ a : G.Generator d,
          ¬ OutcomeHeadEq (X.evaluate a thx.finish) (X.evaluate a thy.finish)) := by
  intro N
  have hnotker : ¬ ∀ c (x y : X.State c), τ c x = τ c y → FutureEquivalent X c x y :=
    fun hker => hunfaithful ((crystal_factors_through_iff_kernel_le_future X S τ hsurj).mpr hker)
  push Not at hnotker
  rcases hnotker with ⟨c, x, y, hcoll, hnotfe⟩
  exact ⟨c, x, y, hcoll, (distinguishing_path_iff_not_depthRelation X (N - 2) c x y).mp
    (fun h => hnotfe ((finite_carrier_moore_bound_of_obs_split X hsplit c x y).mpr h))⟩

/-- On any pure-live single-tag/single-label system (where every pair of outcomes agrees in
immediate head), EVERY non-future-equivalent pair admits a literal observation-mismatch
intervention path `p` of length `≤ N - 1` (`X.observe i thx.finish ≠ X.observe i thy.finish`). -/
theorem unfaithful_obs_witness_of_uniform_head
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (hhead : ∀ {c : D.Color} (a : G.Generator c) (u v : X.State c),
      OutcomeHeadEq (X.evaluate a u) (X.evaluate a v))
    {c : D.Color} {x y : X.State c} (hnotfe : ¬ FutureEquivalent X c x y) :
    ∃ (d : D.Color) (p : Path G c d) (thx : LiveThread X p x) (thy : LiveThread X p y)
      (i : O.Name d),
      p.length ≤ Fintype.card (Σ c : D.Color, X.State c) - 1 ∧
      X.observe i thx.finish ≠ X.observe i thy.finish := by
  have hnotN : ¬ DepthRelation X (Fintype.card (Σ c : D.Color, X.State c) - 1) c x y :=
    fun h => hnotfe ((finite_carrier_moore_bound X c x y).mpr h)
  rcases (distinguishing_path_iff_not_depthRelation X _ c x y).mp hnotN with
    ⟨d, p, thx, thy, ⟨hlen, i, hi⟩ | ⟨_, a, ha⟩⟩
  · exact ⟨d, p, thx, thy, i, hlen, hi⟩
  · exact absurd (hhead a thx.finish thy.finish) ha

/-! ### Exact `≥ 1/2` Interchange-Intervention Disagreement Floor on Any Colliding Pair -/

/-- Binary 0/1 interchange-intervention disagreement indicator between actual and predicted outcome. -/
def interchangeDisagreement {α : Type*} [DecidableEq α] (actual pred : α) : ℝ :=
  if actual = pred then 0 else 1

theorem interchangeDisagreement_nonneg {α : Type*} [DecidableEq α] (actual pred : α) :
    0 ≤ interchangeDisagreement actual pred := by
  unfold interchangeDisagreement; split_ifs <;> norm_num

theorem interchangeDisagreement_le_one {α : Type*} [DecidableEq α] (actual pred : α) :
    interchangeDisagreement actual pred ≤ 1 := by
  unfold interchangeDisagreement; split_ifs <;> norm_num

/-- **Exact `≥ 1/2` Uniform Interchange-Intervention Disagreement Floor:**
Whenever two states collapsed by `τ` produce distinct post-intervention outcomes `ox ≠ oy`, EVERY
deterministic abstract prediction `pred` for their shared abstract state incurs average
interchange-intervention error at least `1 / 2` on `{x, y}` (with exact attainment `= 1 / 2` at
`pred = ox` or `pred = oy`). -/
theorem unfaithful_interchange_error_ge_half {α : Type*} [DecidableEq α]
    (ox oy pred : α) (hne : ox ≠ oy) :
    (1 : ℝ) / 2 ≤ (interchangeDisagreement ox pred + interchangeDisagreement oy pred) / 2 := by
  unfold interchangeDisagreement
  split_ifs with h1 h2
  · exact absurd (h1.trans h2.symm) hne
  all_goals norm_num

/-- Exact sharpness: picking `pred = ox` attains exactly `1 / 2` disagreement on `{x, y}`. -/
theorem unfaithful_interchange_error_attained {α : Type*} [DecidableEq α]
    (ox oy : α) (hne : ox ≠ oy) :
    (interchangeDisagreement ox ox + interchangeDisagreement oy ox) / 2 = (1 : ℝ) / 2 := by
  simp [interchangeDisagreement, hne.symm]

/-- **Weighted Distribution Interchange Error Envelope (`min w_x w_y ≤ err ≤ w_x + w_y`):**
For any non-negative weights `w_x, w_y ≥ 0` on a colliding pair `{x, y}` with distinct outcomes
`ox ≠ oy`, EVERY abstract prediction `pred` suffers weighted interchange error between `min w_x w_y`
and `w_x + w_y`. -/
theorem unfaithful_weighted_interchange_error_ge_min {α : Type*} [DecidableEq α]
    (ox oy pred : α) (hne : ox ≠ oy) {wx wy : ℝ} (hwx : 0 ≤ wx) (hwy : 0 ≤ wy) :
    min wx wy ≤
      wx * interchangeDisagreement ox pred + wy * interchangeDisagreement oy pred ∧
    wx * interchangeDisagreement ox pred + wy * interchangeDisagreement oy pred ≤ wx + wy := by
  have h1 := mul_le_mul_of_nonneg_left (interchangeDisagreement_le_one ox pred) hwx
  have h2 := mul_le_mul_of_nonneg_left (interchangeDisagreement_le_one oy pred) hwy
  refine ⟨?_, by linarith⟩
  unfold interchangeDisagreement
  split_ifs with hx hy
  · exact absurd (hx.trans hy.symm) hne
  · simp
  · simp
  · linarith [min_le_left wx wy]

/-- **Quantitative Scalar Readout Obstruction (`L∞` & `L²` Floors):**
If a real-valued readout on the colliding pair yields values `rx, ry : ℝ`, then EVERY scalar
abstract prediction `ŷ : ℝ` suffers BOTH:
1. Worst-case `L∞` error `max |rx - ŷ| |ry - ŷ| ≥ |rx - ry| / 2`, AND
2. Mean-squared `L²` error `((rx - ŷ)² + (ry - ŷ)²) / 2 ≥ (rx - ry)² / 4` (attained uniquely at
   `ŷ = (rx + ry) / 2`). -/
theorem unfaithful_scalar_readout_linf_l2_floor (rx ry yhat : ℝ) :
    |rx - ry| / 2 ≤ max |rx - yhat| |ry - yhat| ∧
    (rx - ry) ^ 2 / 4 ≤ ((rx - yhat) ^ 2 + (ry - yhat) ^ 2) / 2 := by
  refine ⟨?_, by nlinarith [sq_nonneg (yhat - (rx + ry) / 2)]⟩
  have htri : |rx - ry| ≤ |rx - yhat| + |ry - yhat| := by
    simpa [abs_sub_comm yhat ry] using abs_sub_le rx yhat ry
  linarith [le_max_left |rx - yhat| |ry - yhat|, le_max_right |rx - yhat| |ry - yhat|]

/-- **Tightness of the Moore Unfaithfulness Witness Bound (`CrystallizationDelay.delaySystem k`):**
For EVERY `k : ℕ`, on `delaySystem k` (`N = k + 3` states, split present observations), collapsing
states `k + 1` and `k + 2` is indistinguishable on EVERY intervention path of length `≤ k = N - 3`,
yet admits an observation-mismatch intervention path of length `≤ k + 1 = N - 2` forcing exact
`≥ 1 / 2` interchange error for every Boolean abstract predictor. -/
theorem unfaithful_delaySystem_tight_witness (k : ℕ) :
    let X := delaySystem k
    let x : X.State () := ⟨k + 1, by omega⟩
    let y : X.State () := ⟨k + 2, by omega⟩
    (∀ (d : delayDoctrine.Color) (p : Path delayRoster () d)
       (thx : LiveThread X p x) (thy : LiveThread X p y),
       p.length ≤ k → X.observe () thx.finish = X.observe () thy.finish) ∧
    (∃ (d : delayDoctrine.Color) (p : Path delayRoster () d)
       (thx : LiveThread X p x) (thy : LiveThread X p y),
       p.length ≤ k + 1 ∧
       (X.observe () thx.finish : Bool) ≠ (X.observe () thy.finish : Bool) ∧
       ∀ pred : Bool,
         (1 : ℝ) / 2 ≤
           (interchangeDisagreement (α := Bool) (X.observe () thx.finish) pred +
             interchangeDisagreement (α := Bool) (X.observe () thy.finish) pred) / 2) := by
  intro X x y
  refine ⟨fun d p thx thy hlen => by
    cases d
    exact depthRelation_le_of_le X (Nat.zero_le _)
      (depthRelation_along_liveThread X hlen (delaySystem_depth_k k) thx thy) (), ?_⟩
  rcases (distinguishing_path_iff_not_depthRelation X (k + 1) () x y).mp
      (delaySystem_not_depth_succ k) with ⟨d, p, thx, thy, ⟨hlen, i, hi⟩ | ⟨_, ⟨u, _⟩, ha⟩⟩
  · cases d; cases i
    exact ⟨(), p, thx, thy, hlen, hi, fun pred =>
      unfaithful_interchange_error_ge_half (α := Bool) _ _ pred hi⟩
  · cases d; cases u
    exact absurd (OutcomeDoctrine.Outcome.Rel.live (D := delayDoctrine) (a := ()) () () trivial) ha

end UnfaithfulnessObstruction

/-! ## Section 5: Direct Bridge to `MibAlgebra` (`CPR` / `CMD` Faithfulness Gap) -/

section MibFaithfulnessBridge

/-- **Exact Causal Abstraction Attains Optimal `MibAlgebra` Coordinates (`CPR = W`, `CMD = 0`):**
When an exact causal abstraction achieves perfect interchange accuracy `f ≡ 1` across every grid
point of any monotone grid `x`, its Circuit Performance Ratio equals full grid width and its
Circuit Margin Deviation vanishes identically. -/
theorem exact_causal_abstraction_cpr_cmd {n : ℕ} (x : Fin (n + 1) → ℝ) :
    cpr x (fun _ => (1 : ℝ)) = gridWidth x ∧
    cmd x (fun _ => (1 : ℝ)) = 0 :=
  ⟨trapezoid_const_one x, by simp [cmd, trapezoidIntegral]⟩

/-- **Quantitative `MibAlgebra` Faithfulness-Gap Theorem:**
Whenever an unfaithful causal abstraction suffers irreducible interchange error at least `ε ≥ 0`
across a monotone grid `x` (so faithfulness `f j ≤ 1 - ε` at every grid point `j`), its `MibAlgebra`
integrals satisfy simultaneously:
1. `cpr x f ≤ (1 - ε) * gridWidth x`,
2. `ε * gridWidth x ≤ cmd x f`, AND
3. Exact below-seam conservation `cpr x f + cmd x f = gridWidth x`. -/
theorem unfaithful_abstraction_cpr_cmd_gap {n : ℕ} (x f : Fin (n + 1) → ℝ)
    (hmono : ∀ i : Fin n, x i.castSucc ≤ x i.succ)
    (ε : ℝ) (hε : 0 ≤ ε) (hf : ∀ j : Fin (n + 1), f j ≤ 1 - ε) :
    cpr x f ≤ (1 - ε) * gridWidth x ∧
    ε * gridWidth x ≤ cmd x f ∧
    cpr x f + cmd x f = gridWidth x := by
  have hcons := cpr_add_cmd_eq_width_of_le_one x f (fun j => by linarith [hf j])
  have hcpr : cpr x f ≤ (1 - ε) * gridWidth x := by
    rw [← sum_grid_steps x, Finset.mul_sum]
    unfold cpr trapezoidIntegral
    refine Finset.sum_le_sum fun i _ => ?_
    have hdx : 0 ≤ x i.succ - x i.castSucc := sub_nonneg.mpr (hmono i)
    have havg : (f i.castSucc + f i.succ) / 2 ≤ 1 - ε := by linarith [hf i.castSucc, hf i.succ]
    nlinarith
  exact ⟨hcpr, by linarith, hcons⟩

/-- **End-to-End Unfaithful Alignment → `MibAlgebra` `(CPR, CMD)` Obstruction:**
Given any finite-carrier `DeterministicSystem X` (`N = Fintype.card (Σ c, X.State c)`) with uniform
immediate outcome heads and ANY surjective alignment `τ : X.State ↠ S` that fails to factor through
`CrystalState X`:
there exist colliding low-level states `x, y : X.State c` (`τ c x = τ c y`), a finite intervention
path `p` of length `≤ N - 1`, and an observation `i : O.Name d` such that for EVERY monotone grid
`grid : Fin (n + 1) → ℝ` and EVERY grid-indexed abstract predictor `pred : Fin (n + 1) → S c → O.Value i`
factoring through the collapsed state space `S c`, the resulting colliding-pair faithfulness curve
`f j := 1 - (err(x, pred j (τ c x)) + err(y, pred j (τ c y))) / 2` obeys:
- `cpr grid f ≤ gridWidth grid / 2`,
- `gridWidth grid / 2 ≤ cmd grid f`, AND
- `cpr grid f + cmd grid f = gridWidth grid`. -/
theorem unfaithful_colliding_pair_mib_obstruction
    {D : OutcomeDoctrine.{0}} {G : GeneratorRoster D} {O : ObservationDoctrine.{0, 0} D}
    (X : DeterministicSystem.{0, 0, 0} D G O) [Fintype (Σ c : D.Color, X.State c)]
    (hhead : ∀ {c : D.Color} (a : G.Generator c) (u v : X.State c),
      OutcomeHeadEq (X.evaluate a u) (X.evaluate a v))
    {S : D.Color → Type 0} (τ : (c : D.Color) → X.State c → S c)
    (hsurj : ∀ c, Function.Surjective (τ c))
    (hunfaithful : ¬ ∃ h : (c : D.Color) → S c → CrystalState X c,
      ∀ c x, h c (τ c x) = crystalQuotient X c x) :
    ∃ (c : D.Color) (x y : X.State c),
      τ c x = τ c y ∧
      ∃ (d : D.Color) (p : Path G c d) (thx : LiveThread X p x) (thy : LiveThread X p y)
        (i : O.Name d),
        p.length ≤ Fintype.card (Σ c : D.Color, X.State c) - 1 ∧
        ∀ {n : ℕ} [DecidableEq (O.Value i)] (grid : Fin (n + 1) → ℝ),
          (∀ k : Fin n, grid k.castSucc ≤ grid k.succ) →
          ∀ (pred : Fin (n + 1) → S c → O.Value i),
          let f : Fin (n + 1) → ℝ := fun j =>
            1 - (interchangeDisagreement (X.observe i thx.finish) (pred j (τ c x)) +
                  interchangeDisagreement (X.observe i thy.finish) (pred j (τ c y))) / 2
          cpr grid f ≤ gridWidth grid / 2 ∧
          gridWidth grid / 2 ≤ cmd grid f ∧
          cpr grid f + cmd grid f = gridWidth grid := by
  have hnotker : ¬ ∀ c (x y : X.State c), τ c x = τ c y → FutureEquivalent X c x y :=
    fun hker => hunfaithful ((crystal_factors_through_iff_kernel_le_future X S τ hsurj).mpr hker)
  push Not at hnotker
  rcases hnotker with ⟨c, x, y, hcoll, hnotfe⟩
  rcases unfaithful_obs_witness_of_uniform_head X hhead hnotfe with ⟨d, p, thx, thy, i, hlen, hi⟩
  refine ⟨c, x, y, hcoll, d, p, thx, thy, i, hlen, ?_⟩
  intro n _ grid hmono pred f
  have hf : ∀ j : Fin (n + 1), f j ≤ 1 - (1 : ℝ) / 2 := fun j => by
    dsimp only [f]; rw [hcoll]
    linarith [unfaithful_interchange_error_ge_half
      (X.observe i thx.finish) (X.observe i thy.finish) (pred j (τ c y)) hi]
  have hgap := unfaithful_abstraction_cpr_cmd_gap grid f hmono ((1 : ℝ) / 2) (by norm_num) hf
  exact ⟨by linarith [hgap.1], by linarith [hgap.2.1], hgap.2.2⟩

/-- **Concrete Non-Vacuity Witness on `delaySystem k`:**
Collapsing `(k + 1, k + 2)` in `delaySystem k` forces `CPR ≤ W / 2` and `CMD ≥ W / 2` on every
monotone grid of width `W` via a distinguishing intervention path of length `≤ k + 1`. -/
theorem unfaithful_delaySystem_mib_gap_witness (k : ℕ) :
    let X := delaySystem k
    ∃ (d : delayDoctrine.Color) (p : Path delayRoster () d)
      (thx : LiveThread X p ⟨k + 1, by omega⟩) (thy : LiveThread X p ⟨k + 2, by omega⟩),
      p.length ≤ k + 1 ∧
      ∀ {n : ℕ} (grid : Fin (n + 1) → ℝ),
        (∀ j : Fin n, grid j.castSucc ≤ grid j.succ) →
        ∀ (pred : Fin (n + 1) → Bool),
        let f : Fin (n + 1) → ℝ := fun j =>
          1 - (interchangeDisagreement (α := Bool) (X.observe () thx.finish) (pred j) +
                interchangeDisagreement (α := Bool) (X.observe () thy.finish) (pred j)) / 2
        cpr grid f ≤ gridWidth grid / 2 ∧
        gridWidth grid / 2 ≤ cmd grid f := by
  intro X
  rcases (unfaithful_delaySystem_tight_witness k).2 with ⟨d, p, thx, thy, hlen, _, herr⟩
  refine ⟨d, p, thx, thy, hlen, ?_⟩
  intro n grid hmono pred f
  have hgap := unfaithful_abstraction_cpr_cmd_gap grid f hmono ((1 : ℝ) / 2) (by norm_num)
    (fun j => by dsimp only [f]; linarith [herr (pred j)])
  exact ⟨by linarith [hgap.1], by linarith [hgap.2.1]⟩

end MibFaithfulnessBridge

end AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
