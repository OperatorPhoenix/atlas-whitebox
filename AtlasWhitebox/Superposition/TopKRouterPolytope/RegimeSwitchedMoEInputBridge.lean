import Mathlib
import VerificationKernel.Kernel.Consumer.NativeRegion.SoundBandSetSelector
import VerificationKernel.Kernel.Composition.BridgeResidual
import AtlasWhitebox.Superposition.TopKRouterPolytope.ConeAndWallBall

/-!
# Regime-Switched Top-`k` MoE Input-Bridge & Shared-Expert Jump Invariance

Bridges two previously zero-import `VerificationKernel.Kernel` modules—
`VerificationKernel.Kernel.Consumer.NativeRegion.SoundBandSetSelector` (`setModes`, `set_jump_eq`) and
`VerificationKernel.Kernel.Composition.BridgeResidual` (`input_bridge`)—with
`AtlasWhitebox.Superposition.TopKRouterPolytope.ConeAndWallBall` (`TopKCone`, `wallPairs`,
`topKRadius`, `mem_topKCone_iff_hypersimplex_normal`, `topk_metric_ball_iff`,
`exists_strict_flip_of_gt_topKRadius`) and
`VerificationKernel.Kernel.Semantics.Simulation.ModeFidelity` (`NoGateOn`).

## Main Results
1. **Tie-Breaker-Independent `NoGateOn` Ball `iff`:** For any valid Top-`k` selector
   `IsValidTopKSelector W S.card admit` (non-vacuously realized by `exists_valid_topK_selector`),
   `topk_selector_noGateOn_ball_iff` proves
   `NoGateOn admit x (Metric.ball x r) ↔ r ≤ topKRadius W S hwall x`,
   completely independent of boundary tie-breaking, alongside closed-ball sufficiency/necessity
   (`topk_selector_noGateOn_closedBall_of_lt`, `topk_selector_le_topKRadius_of_noGateOn_closedBall`)
   and an explicit tie-breaker separation on `Metric.closedBall` at `r = topKRadius`.
2. **Exact Shared-Expert Jump Invariance:** `topk_shared_expert_jump_invariant_iff` proves that
   shifting every expert map by a shared trunk `h` (`F' j y = F j y + h y`) leaves the `setModes`
   switching jump invariant iff `(|admit z| - |admit i|) • h x = 0` (and in a real vector space
   with `h x ≠ 0`, iff `|admit z| = |admit i|`, `topk_shared_expert_jump_invariant_iff_card_eq`),
   contrasted against the variable-cardinality failure `bankAdmit_shared_expert_jump_not_invariant`.
3. **Matched-Swap Jump Bound:** `topk_matched_swap_jump_le` pairs entering and leaving experts
   bijectively whenever `|admit z| = |admit i|`, bounding the jump by `|admit z \ admit i| * D_exp`
   and preserving `D_exp` verbatim under arbitrary shared-expert shifts
   (`topk_matched_swap_jump_shared_expert_le`).
4. **Regime-Switched Top-`k` MoE Input-Bridge:** Calling `BridgeResidual.input_bridge` directly,
   `moe_regime_switched_input_bridge_jump_budget` bounds end-to-end composition error by
   `(∑ j ∈ S, L j) * (ρp + ε) + ρc + |admit (b (fh x)) \ S| * D_exp`,
   `moe_regime_switched_input_bridge_interior` eliminates the jump term completely whenever
   `ρp + ε < topKRadius W S hwall (f x)`, and
   `moe_regime_switched_input_bridge_shared_expert_jump_budget` confirms that a shared expert `h`
   contributes only `|S| * Lh` to the continuous slope and zero to the swap diameter `D_exp`.

Extent: pure `NO DATA` / `law`.
-/

namespace AtlasWhitebox.Superposition.TopKRouterPolytope

set_option autoImplicit false

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open VerificationKernel.Mechanics.Recovered.SoundBand
open VerificationKernel.Mechanics.Recovered.BridgeResidual

section TopKSelectorNoGate

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*}

/-- Any tie-breaking-free Top-`k` selector for router rows `W : ι → V`: outputs a `k`-element
expert subset maximizing the total selected logit `∑_{i ∈ T} ⟨W_i, y⟩`. -/
def IsValidTopKSelector (W : ι → V) (k : ℕ) (admit : V → Finset ι) : Prop :=
  ∀ y : V, (admit y).card = k ∧
    ∀ T : Finset ι, T.card = k → ∑ j ∈ T, inner ℝ (W j) y ≤ ∑ i ∈ admit y, inner ℝ (W i) y

/-- Non-vacuity: whenever `k ≤ |ι|`, there exists a valid Top-`k` selector for any router `W`. -/
theorem exists_valid_topK_selector [Fintype ι] [DecidableEq ι] (W : ι → V) {k : ℕ}
    (hk : k ≤ Fintype.card ι) :
    ∃ admit : V → Finset ι, IsValidTopKSelector W k admit := by
  classical
  let 𝒞 : Finset (Finset ι) := (Finset.univ : Finset ι).powersetCard k
  have h𝒞 : 𝒞.Nonempty := by
    obtain ⟨T₀, hT₀sub, hT₀card⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset ι))
      (by simpa using hk)
    exact ⟨T₀, Finset.mem_powersetCard.mpr ⟨hT₀sub, hT₀card⟩⟩
  refine ⟨fun y => Classical.choose (Finset.exists_max_image 𝒞
    (fun T => ∑ j ∈ T, inner ℝ (W j) y) h𝒞), fun y => ?_⟩
  have hspec := Classical.choose_spec
    (Finset.exists_max_image 𝒞 (fun T => ∑ j ∈ T, inner ℝ (W j) y) h𝒞)
  refine ⟨(Finset.mem_powersetCard.mp hspec.1).2, fun T hTcard => ?_⟩
  exact hspec.2 T (Finset.mem_powersetCard.mpr ⟨Finset.subset_univ T, hTcard⟩)

/-- Every valid Top-`k` selector outputs a subset of constant cardinality `k`. -/
theorem IsValidTopKSelector.card_eq {W : ι → V} {k : ℕ} {admit : V → Finset ι}
    (hadm : IsValidTopKSelector W k admit) (y : V) :
    (admit y).card = k :=
  (hadm y).1

/-- Inside `TopKCone W S`, every valid Top-`|S|` selector agrees identically with `S`,
regardless of tie-breaking. -/
theorem IsValidTopKSelector.eq_of_mem_topKCone [DecidableEq ι] {W : ι → V} {S : Finset ι}
    {admit : V → Finset ι} (hadm : IsValidTopKSelector W S.card admit) {y : V}
    (hy : y ∈ TopKCone W S) :
    admit y = S := by
  by_contra hne
  have hlt := (mem_topKCone_iff_hypersimplex_normal W S y).mp hy (admit y) (hadm y).1 hne
  have hge := (hadm y).2 S rfl
  linarith

/-- Any strict cross-wall logit inversion `⟨W_i - W_j, y⟩ < 0` with `i ∈ S`, `j ∉ S` forces
every valid Top-`|S|` selector away from `S`. -/
theorem IsValidTopKSelector.ne_of_strict_wall_inversion [DecidableEq ι] {W : ι → V}
    {S : Finset ι} {admit : V → Finset ι} (hadm : IsValidTopKSelector W S.card admit)
    {y : V} {i j : ι} (hi : i ∈ S) (hj : j ∉ S) (hinv : inner ℝ (W i - W j) y < 0) :
    admit y ≠ S := by
  intro heq
  let T : Finset ι := insert j (S.erase i)
  have hj_not : j ∉ S.erase i := fun h => hj (Finset.mem_of_mem_erase h)
  have hTcard : T.card = S.card := by
    dsimp [T]
    rw [Finset.card_insert_of_notMem hj_not, Finset.card_erase_add_one hi]
  have hle := (hadm y).2 T hTcard
  rw [heq] at hle
  have hsum_T : ∑ l ∈ T, inner ℝ (W l) y =
      inner ℝ (W j) y + ∑ l ∈ S.erase i, inner ℝ (W l) y :=
    Finset.sum_insert hj_not
  have hsum_S : ∑ l ∈ S, inner ℝ (W l) y =
      inner ℝ (W i) y + ∑ l ∈ S.erase i, inner ℝ (W l) y :=
    (Finset.add_sum_erase S (fun l => inner ℝ (W l) y) hi).symm
  rw [inner_sub_left] at hinv
  linarith

/-- **Tie-Breaker-Independent `NoGateOn` Ball `iff`:** For an interior point `x ∈ TopKCone W S`
and any valid Top-`|S|` selector `admit`, `admit` is gate-free on `Metric.ball x r` if and only
if `r ≤ topKRadius W S hwall x`. -/
theorem topk_selector_noGateOn_ball_iff [Fintype ι] [DecidableEq ι]
    {W : ι → V} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : V} (hx : x ∈ TopKCone W S) {admit : V → Finset ι}
    (hadm : IsValidTopKSelector W S.card admit) (r : ℝ) :
    NoGateOn admit x (Metric.ball x r) ↔ r ≤ topKRadius W S hwall x := by
  have hx_adm : admit x = S := hadm.eq_of_mem_topKCone hx
  constructor
  · intro hno
    by_contra hnot
    have hgt : topKRadius W S hwall x < r := not_le.mp hnot
    let r_mid : ℝ := (topKRadius W S hwall x + r) / 2
    have hmid_gt : topKRadius W S hwall x < r_mid := by dsimp [r_mid]; linarith
    have hmid_lt : r_mid < r := by dsimp [r_mid]; linarith
    obtain ⟨p, hp, hnorm, hinv, _⟩ := exists_strict_flip_of_gt_topKRadius hwall hx hmid_gt
    have hp' := (mem_wallPairs_iff S p).mp hp
    let y : V := x + boundaryStep W p r_mid
    have hy_ball : y ∈ Metric.ball x r := by
      rw [Metric.mem_ball, dist_eq_norm]
      simpa [y, add_sub_cancel_left, hnorm] using hmid_lt
    have hy_eq : admit y = S := (hno y hy_ball).trans hx_adm
    exact hadm.ne_of_strict_wall_inversion hp'.1 hp'.2 hinv hy_eq
  · intro hr y hy
    have hsub : Metric.ball x r ⊆ TopKCone W S := (topk_metric_ball_iff hwall hx r).mpr hr
    rw [hadm.eq_of_mem_topKCone (hsub hy), hx_adm]

/-- Strictly inside the wall-distance radius (`r < topKRadius`), every valid Top-`|S|` selector
is gate-free on the closed ball `Metric.closedBall x r`. -/
theorem topk_selector_noGateOn_closedBall_of_lt [Fintype ι] [DecidableEq ι]
    {W : ι → V} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : V} (hx : x ∈ TopKCone W S) {admit : V → Finset ι}
    (hadm : IsValidTopKSelector W S.card admit) {r : ℝ}
    (hr : r < topKRadius W S hwall x) :
    NoGateOn admit x (Metric.closedBall x r) := by
  intro y hy
  have hsub : Metric.closedBall x r ⊆ TopKCone W S :=
    (topk_metric_closedBall_iff hwall hx r).mpr hr
  rw [hadm.eq_of_mem_topKCone (hsub hy), hadm.eq_of_mem_topKCone hx]

/-- Necessity on the closed ball: gate-freedom on `Metric.closedBall x r` implies
`r ≤ topKRadius W S hwall x`. (Equality at `r = topKRadius` is tie-breaker-dependent; see
`admitPrefer0_noGateOn_closedBall_at_radius` and `admitPrefer1_not_noGateOn_closedBall_at_radius`.) -/
theorem topk_selector_le_topKRadius_of_noGateOn_closedBall [Fintype ι] [DecidableEq ι]
    {W : ι → V} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : V} (hx : x ∈ TopKCone W S) {admit : V → Finset ι}
    (hadm : IsValidTopKSelector W S.card admit) {r : ℝ}
    (hno : NoGateOn admit x (Metric.closedBall x r)) :
    r ≤ topKRadius W S hwall x :=
  (topk_selector_noGateOn_ball_iff hwall hx hadm r).mp fun y hy =>
    hno y (Metric.ball_subset_closedBall hy)

end TopKSelectorNoGate

section SharedExpertAndMatchedSwap

/-- Exact algebraic shift of a `setModes` switching jump under adding a shared expert map
`h : α → α` to every expert: the jump shifts by `(|admit z| - |admit i|) • h x`. -/
theorem setModes_step_shared_expert_jump_eq {α ι : Type*} [AddCommGroup α]
    (admit : α → Finset ι) (F : ι → α → α) (h : α → α) (i z x : α) :
    let F' : ι → α → α := fun j y => F j y + h y
    (setModes admit F').step (admit z) x () - (setModes admit F').step (admit i) x () =
      ((setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x ()) +
        (((admit z).card : ℤ) - ((admit i).card : ℤ)) • h x := by
  dsimp only [setModes]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.sum_const,
    sub_zsmul, natCast_zsmul, natCast_zsmul]
  abel

/-- **Exact Shared-Expert Jump Invariance `iff`:** Adding a shared expert `h` to every expert
leaves the `setModes` jump between `admit z` and `admit i` at `x` unchanged if and only if
`(|admit z| - |admit i|) • h x = 0`. -/
theorem topk_shared_expert_jump_invariant_iff {α ι : Type*} [AddCommGroup α] [DecidableEq ι]
    (admit : α → Finset ι) (F : ι → α → α) (h : α → α) (i z x : α) :
    let F' : ι → α → α := fun j y => F j y + h y
    (setModes admit F').step (admit z) x () - (setModes admit F').step (admit i) x () =
      (setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x () ↔
    (((admit z).card : ℤ) - ((admit i).card : ℤ)) • h x = 0 := by
  dsimp only
  rw [setModes_step_shared_expert_jump_eq admit F h i z x]
  exact add_eq_left

/-- In any real vector space, when the shared expert value `h x` is nonzero, exact jump
invariance holds if and only if the two admitted sets have equal cardinality. -/
theorem topk_shared_expert_jump_invariant_iff_card_eq {α ι : Type*} [AddCommGroup α]
    [Module ℝ α] [DecidableEq ι]
    (admit : α → Finset ι) (F : ι → α → α) (h : α → α) {i z x : α} (hhx : h x ≠ 0) :
    let F' : ι → α → α := fun j y => F j y + h y
    (setModes admit F').step (admit z) x () - (setModes admit F').step (admit i) x () =
      (setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x () ↔
    (admit z).card = (admit i).card := by
  dsimp only
  have hiff := topk_shared_expert_jump_invariant_iff admit F h i z x
  dsimp only at hiff
  rw [hiff,
    ← Int.cast_smul_eq_zsmul ℝ (((admit z).card : ℤ) - ((admit i).card : ℤ)) (h x),
    smul_eq_zero]
  constructor
  · intro hor
    rcases hor with hzero | hzero
    · have hint : ((admit z).card : ℤ) - ((admit i).card : ℤ) = 0 := Int.cast_eq_zero.mp hzero
      omega
    · exact absurd hzero hhx
  · intro hcard
    left
    rw [hcard, sub_self, Int.cast_zero]

/-- Equal-cardinality specialization: any fixed-`k` selector has exact shared-expert jump
invariance for every shared map `h`. -/
theorem topk_shared_expert_jump_invariant_of_card_eq {α ι : Type*} [AddCommGroup α]
    [DecidableEq ι] (admit : α → Finset ι) (F : ι → α → α) (h : α → α) {i z x : α}
    (hcard : (admit z).card = (admit i).card) :
    let F' : ι → α → α := fun j y => F j y + h y
    (setModes admit F').step (admit z) x () - (setModes admit F').step (admit i) x () =
      (setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x () :=
  (topk_shared_expert_jump_invariant_iff admit F h i z x).mpr (by rw [hcard, sub_self, zero_zsmul])

/-- **Matched-Swap Jump Bound:** Whenever `|admit z| = |admit i|`, entering and leaving experts
match one-for-one, bounding the `setModes` switching jump at `x` by
`|admit z \ admit i| * D_exp` using only pairwise cross-swap differences `‖F a x - F c x‖`. -/
theorem topk_matched_swap_jump_le {α ι : Type*} [SeminormedAddCommGroup α] [DecidableEq ι]
    (admit : α → Finset ι) (F : ι → α → α) {i z x : α}
    (hcard : (admit z).card = (admit i).card) {D_exp : ℝ}
    (hpair : ∀ a ∈ admit z \ admit i, ∀ c ∈ admit i \ admit z, ‖F a x - F c x‖ ≤ D_exp) :
    ‖(setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x ()‖ ≤
      ((admit z \ admit i).card : ℝ) * D_exp := by
  have hjump :
      (setModes admit F).step (admit z) x () - (setModes admit F).step (admit i) x () =
        ∑ a ∈ admit z \ admit i, F a x - ∑ c ∈ admit i \ admit z, F c x :=
    set_jump_eq admit F i z x
  rw [hjump]
  have hz_split := Finset.card_sdiff_add_card_inter (admit z) (admit i)
  have hi_split := Finset.card_sdiff_add_card_inter (admit i) (admit z)
  have hdiff_card : (admit z \ admit i).card = (admit i \ admit z).card := by
    rw [Finset.inter_comm] at hi_split
    omega
  have hft_card :
      Fintype.card {a : ι // a ∈ admit z \ admit i} =
        Fintype.card {c : ι // c ∈ admit i \ admit z} := by
    simpa [Fintype.card_coe] using hdiff_card
  let e : {a : ι // a ∈ admit z \ admit i} ≃ {c : ι // c ∈ admit i \ admit z} :=
    Fintype.equivOfCardEq hft_card
  have hsum_left :
      ∑ a ∈ admit z \ admit i, F a x =
        ∑ a : {a : ι // a ∈ admit z \ admit i}, F a.1 x := by
    rw [← Finset.sum_attach (admit z \ admit i) (fun a => F a x)]
    rfl
  have hsum_right :
      ∑ c ∈ admit i \ admit z, F c x =
        ∑ a : {a : ι // a ∈ admit z \ admit i}, F (e a).1 x := by
    rw [← Finset.sum_attach (admit i \ admit z) (fun c => F c x)]
    exact (Fintype.sum_equiv e (fun a => F (e a).1 x) (fun c => F c.1 x) (fun _ => rfl)).symm
  rw [hsum_left, hsum_right, ← Finset.sum_sub_distrib]
  calc
    ‖∑ a : {a : ι // a ∈ admit z \ admit i}, (F a.1 x - F (e a).1 x)‖
        ≤ ∑ a : {a : ι // a ∈ admit z \ admit i}, ‖F a.1 x - F (e a).1 x‖ := norm_sum_le _ _
    _ ≤ ∑ _a : {a : ι // a ∈ admit z \ admit i}, D_exp :=
        Finset.sum_le_sum fun a _ => hpair a.1 a.2 (e a).1 (e a).2
    _ = ((admit z \ admit i).card : ℝ) * D_exp := by
        simp [Finset.sum_const, nsmul_eq_mul]

/-- **Shared-Expert-Invariant Matched-Swap Bound:** Adding an arbitrary shared trunk `h` to every
expert map preserves the matched-swap bound `|admit z \ admit i| * D_exp` with the original
unshifted pairwise diameter `D_exp` (independent of `‖h x‖`). -/
theorem topk_matched_swap_jump_shared_expert_le {α ι : Type*} [SeminormedAddCommGroup α]
    [DecidableEq ι] (admit : α → Finset ι) (F : ι → α → α) (h : α → α) {i z x : α}
    (hcard : (admit z).card = (admit i).card) {D_exp : ℝ}
    (hpair : ∀ a ∈ admit z \ admit i, ∀ c ∈ admit i \ admit z, ‖F a x - F c x‖ ≤ D_exp) :
    let F' : ι → α → α := fun j y => F j y + h y
    ‖(setModes admit F').step (admit z) x () - (setModes admit F').step (admit i) x ()‖ ≤
      ((admit z \ admit i).card : ℝ) * D_exp := by
  dsimp only
  rw [topk_shared_expert_jump_invariant_of_card_eq admit F h hcard]
  exact topk_matched_swap_jump_le admit F hcard hpair

end SharedExpertAndMatchedSwap

section RegimeSwitchedInputBridge

variable {X V : Type*} [NormedAddCommGroup V]
variable {ι : Type*}

/-- Frozen-regime Lipschitz bound: summing `L j`-Lipschitz experts over a fixed active set `S`
gives a `(∑ j ∈ S, L j)`-Lipschitz map. -/
theorem setModes_step_lipschitz (admit : V → Finset ι) (F : ι → V → V) (S : Finset ι)
    (L : ι → ℝ) (hLip : ∀ j ∈ S, ∀ y y', ‖F j y - F j y'‖ ≤ L j * ‖y - y'‖) (y y' : V) :
    ‖(setModes admit F).step S y () - (setModes admit F).step S y' ()‖ ≤
      (∑ j ∈ S, L j) * ‖y - y'‖ := by
  dsimp only [setModes]
  rw [← Finset.sum_sub_distrib, Finset.sum_mul]
  calc
    ‖∑ j ∈ S, (F j y - F j y')‖ ≤ ∑ j ∈ S, ‖F j y - F j y'‖ := norm_sum_le _ _
    _ ≤ ∑ j ∈ S, L j * ‖y - y'‖ := Finset.sum_le_sum fun j hj => hLip j hj y y'

variable [InnerProductSpace ℝ V]

/-- **Regime-Switched Top-`k` MoE Input-Bridge (General Jump-Budgeted Bound):** Composing a
realized producer `fh` (`‖f x - fh x‖ ≤ ρp`), an input-side bridge `b` (`‖b y - y‖ ≤ ε`), and a
realized Top-`k` MoE consumer `gh` (`‖next y - gh y‖ ≤ ρc`) via `BridgeResidual.input_bridge`
and `topk_matched_swap_jump_le` yields
`(∑ j ∈ S, L j) * (ρp + ε) + ρc + |admit (b (fh x)) \ S| * D_exp`. -/
theorem moe_regime_switched_input_bridge_jump_budget [Fintype ι] [DecidableEq ι]
    (W : ι → V) (S : Finset ι)
    (admit : V → Finset ι) (hadm : IsValidTopKSelector W S.card admit)
    (F : ι → V → V) (f fh : X → V) (b gh : V → V)
    (L : ι → ℝ) (ρp ρc ε D_exp : ℝ) (x : X)
    (hx : f x ∈ TopKCone W S) (hL0 : ∀ j ∈ S, 0 ≤ L j)
    (hLip : ∀ j ∈ S, ∀ y y', ‖F j y - F j y'‖ ≤ L j * ‖y - y'‖)
    (hf : ‖f x - fh x‖ ≤ ρp) (hb : ∀ y, ‖b y - y‖ ≤ ε)
    (hgc : ∀ y, ‖(setModes admit F).next y () - gh y‖ ≤ ρc)
    (hpair : ∀ a ∈ admit (b (fh x)) \ S, ∀ c ∈ S \ admit (b (fh x)),
      ‖F a (b (fh x)) - F c (b (fh x))‖ ≤ D_exp) :
    ‖(setModes admit F).next (f x) () - gh (b (fh x))‖ ≤
      (∑ j ∈ S, L j) * (ρp + ε) + ρc + ((admit (b (fh x)) \ S).card : ℝ) * D_exp := by
  classical
  let z : V := b (fh x)
  have hfx_adm : admit (f x) = S := hadm.eq_of_mem_topKCone hx
  have hcard : (admit z).card = (admit (f x)).card := by
    rw [hadm.card_eq z, hadm.card_eq (f x)]
  have hpair' :
      ∀ a ∈ admit z \ admit (f x), ∀ c ∈ admit (f x) \ admit z, ‖F a z - F c z‖ ≤ D_exp := by
    simpa [hfx_adm, z] using hpair
  have hjump :
      ‖(setModes admit F).step (admit z) z () - (setModes admit F).step S z ()‖ ≤
        ((admit z \ S).card : ℝ) * D_exp := by
    simpa [hfx_adm] using topk_matched_swap_jump_le admit F (x := z) hcard hpair'
  let g_S : V → V := fun y => (setModes admit F).step S y ()
  let gh_pt : V → V := fun y => if y = z then gh y else g_S y
  have hdiff_z : ‖g_S z - gh z‖ ≤ ρc + ((admit z \ S).card : ℝ) * D_exp := by
    have hsplit : g_S z - gh z =
        ((setModes admit F).next z () - gh z) -
          ((setModes admit F).step (admit z) z () - (setModes admit F).step S z ()) := by
      dsimp only [g_S, ModeSystem.next, setModes]
      abel
    rw [hsplit]
    exact (norm_sub_le _ _).trans (add_le_add (hgc z) hjump)
  have hrho_nonneg : 0 ≤ ρc + ((admit z \ S).card : ℝ) * D_exp :=
    (norm_nonneg (g_S z - gh z)).trans hdiff_z
  have hgc_pt : ∀ y : V, ‖g_S y - gh_pt y‖ ≤ ρc + ((admit z \ S).card : ℝ) * D_exp := by
    intro y
    by_cases hy : y = z
    · subst hy
      simpa [gh_pt] using hdiff_z
    · simp [gh_pt, hy, hrho_nonneg]
  have hbridge :=
    BridgeResidual.input_bridge (X := Unit)
      (fun _ => f x) (fun _ => fh x) g_S gh_pt b
      (∑ j ∈ S, L j) ρp (ρc + ((admit z \ S).card : ℝ) * D_exp) ε
      (Finset.sum_nonneg hL0)
      (setModes_step_lipschitz admit F S L hLip)
      (fun _ => hf) hb hgc_pt ()
  have hnext_fx : (setModes admit F).next (f x) () = g_S (f x) := by
    show (setModes admit F).step (admit (f x)) (f x) () = g_S (f x)
    rw [hfx_adm]
  have hgh_z : gh_pt (b (fh x)) = gh (b (fh x)) := by
    dsimp [gh_pt, z]
    rw [if_pos rfl]
  rw [hnext_fx, ← hgh_z]
  linarith

/-- **Regime-Switched Top-`k` MoE Input-Bridge (Interior Zero-Jump Bound):** Whenever the combined
producer-plus-bridge perturbation stays strictly inside the Euclidean wall-distance radius
`ρp + ε < topKRadius W S hwall (f x)`, no routing switch occurs (`NoGateOn`) and the switching
jump vanishes identically. -/
theorem moe_regime_switched_input_bridge_interior [Fintype ι] [DecidableEq ι]
    (W : ι → V) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    (admit : V → Finset ι) (hadm : IsValidTopKSelector W S.card admit)
    (F : ι → V → V) (f fh : X → V) (b gh : V → V)
    (L : ι → ℝ) (ρp ρc ε : ℝ) (x : X)
    (hx : f x ∈ TopKCone W S) (hL0 : ∀ j ∈ S, 0 ≤ L j)
    (hLip : ∀ j ∈ S, ∀ y y', ‖F j y - F j y'‖ ≤ L j * ‖y - y'‖)
    (hf : ‖f x - fh x‖ ≤ ρp) (hb : ∀ y, ‖b y - y‖ ≤ ε)
    (hgc : ∀ y, ‖(setModes admit F).next y () - gh y‖ ≤ ρc)
    (hint : ρp + ε < topKRadius W S hwall (f x)) :
    ‖(setModes admit F).next (f x) () - gh (b (fh x))‖ ≤
      (∑ j ∈ S, L j) * (ρp + ε) + ρc := by
  have hdist : dist (b (fh x)) (f x) < topKRadius W S hwall (f x) := by
    rw [dist_eq_norm]
    have hsplit : b (fh x) - f x = (b (fh x) - fh x) - (f x - fh x) := by abel
    have hnorm : ‖b (fh x) - f x‖ ≤ ε + ρp := by
      rw [hsplit]
      exact (norm_sub_le _ _).trans (add_le_add (hb (fh x)) hf)
    linarith
  have hno : NoGateOn admit (f x) (Metric.ball (f x) (topKRadius W S hwall (f x))) :=
    (topk_selector_noGateOn_ball_iff hwall hx hadm (topKRadius W S hwall (f x))).mpr le_rfl
  have hadm_eq : admit (b (fh x)) = S :=
    (hno (b (fh x)) hdist).trans (hadm.eq_of_mem_topKCone hx)
  have hsdiff_empty : admit (b (fh x)) \ S = ∅ := by rw [hadm_eq, Finset.sdiff_self]
  have hmain :=
    moe_regime_switched_input_bridge_jump_budget W S admit hadm F f fh b gh L ρp ρc ε 0 x
      hx hL0 hLip hf hb hgc (by simp [hsdiff_empty])
  simpa [hsdiff_empty] using hmain

/-- **Shared-Expert Regime-Switched MoE Input-Bridge:** Adding an `Lh`-Lipschitz shared expert
`h` to every routed expert contributes `|S| * Lh` to the continuous slope while leaving the
discontinuous swap diameter `D_exp` completely unchanged (independent of `‖h (b (fh x))‖`). -/
theorem moe_regime_switched_input_bridge_shared_expert_jump_budget [Fintype ι] [DecidableEq ι]
    (W : ι → V) (S : Finset ι)
    (admit : V → Finset ι) (hadm : IsValidTopKSelector W S.card admit)
    (F : ι → V → V) (h : V → V) (f fh : X → V) (b gh : V → V)
    (L : ι → ℝ) (Lh ρp ρc ε D_exp : ℝ) (x : X)
    (hx : f x ∈ TopKCone W S) (hL0 : ∀ j ∈ S, 0 ≤ L j) (hLh0 : 0 ≤ Lh)
    (hLip : ∀ j ∈ S, ∀ y y', ‖F j y - F j y'‖ ≤ L j * ‖y - y'‖)
    (hLiph : ∀ y y', ‖h y - h y'‖ ≤ Lh * ‖y - y'‖)
    (hf : ‖f x - fh x‖ ≤ ρp) (hb : ∀ y, ‖b y - y‖ ≤ ε)
    (hgc : ∀ y, ‖(setModes admit (fun j y => F j y + h y)).next y () - gh y‖ ≤ ρc)
    (hpair : ∀ a ∈ admit (b (fh x)) \ S, ∀ c ∈ S \ admit (b (fh x)),
      ‖F a (b (fh x)) - F c (b (fh x))‖ ≤ D_exp) :
    ‖(setModes admit (fun j y => F j y + h y)).next (f x) () - gh (b (fh x))‖ ≤
      ((∑ j ∈ S, L j) + (S.card : ℝ) * Lh) * (ρp + ε) + ρc +
        ((admit (b (fh x)) \ S).card : ℝ) * D_exp := by
  have hLip' : ∀ j ∈ S, ∀ y y',
      ‖(F j y + h y) - (F j y' + h y')‖ ≤ (L j + Lh) * ‖y - y'‖ := by
    intro j hj y y'
    have hsplit : (F j y + h y) - (F j y' + h y') = (F j y - F j y') + (h y - h y') := by abel
    rw [hsplit, add_mul]
    exact (norm_add_le _ _).trans (add_le_add (hLip j hj y y') (hLiph y y'))
  have hpair' : ∀ a ∈ admit (b (fh x)) \ S, ∀ c ∈ S \ admit (b (fh x)),
      ‖(F a (b (fh x)) + h (b (fh x))) - (F c (b (fh x)) + h (b (fh x)))‖ ≤ D_exp := by
    intro a ha c hc
    simpa [add_sub_add_right_eq_sub] using hpair a ha c hc
  have hsumL : ∑ j ∈ S, (L j + Lh) = (∑ j ∈ S, L j) + (S.card : ℝ) * Lh := by
    rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have hmain :=
    moe_regime_switched_input_bridge_jump_budget W S admit hadm (fun j y => F j y + h y)
      f fh b gh (fun j => L j + Lh) ρp ρc ε D_exp x hx
      (fun j hj => add_nonneg (hL0 j hj) hLh0) hLip' hf hb hgc hpair'
  simpa [hsumL] using hmain

end RegimeSwitchedInputBridge

section SharpnessAndNonVacuityWitnesses

/-- **Variable-Cardinality Counter-Witness (`SoundBand.bankAdmit`):** On the variable-cardinality
threshold bank `bankAdmit` (`|bankAdmit (9/16)| = 2 ≠ 1 = |bankAdmit (7/16)|`), adding any
nonzero constant shared expert `c` strictly breaks switching-jump invariance. -/
theorem bankAdmit_shared_expert_jump_not_invariant (F : Bool → ℝ → ℝ) {c : ℝ} (hc : c ≠ 0)
    (x : ℝ) :
    let F' : Bool → ℝ → ℝ := fun j y => F j y + c
    (setModes bankAdmit F').step (bankAdmit (7 / 16)) x () -
        (setModes bankAdmit F').step (bankAdmit (9 / 16)) x () ≠
      (setModes bankAdmit F).step (bankAdmit (7 / 16)) x () -
        (setModes bankAdmit F).step (bankAdmit (9 / 16)) x () := by
  dsimp only
  have hiff := topk_shared_expert_jump_invariant_iff_card_eq bankAdmit F (fun _ => c)
    (i := (9 / 16 : ℝ)) (z := (7 / 16 : ℝ)) (x := x) hc
  dsimp only at hiff
  rw [ne_eq, hiff]
  have a9 : bankAdmit (9 / 16) = {false, true} := by
    unfold bankAdmit
    rw [if_pos (by norm_num), if_pos (by norm_num)]
    rfl
  have a7 : bankAdmit (7 / 16) = {false} := by
    unfold bankAdmit
    rw [if_pos (by norm_num), if_neg (by norm_num)]
    rfl
  rw [a7, a9]
  decide

/-- 1-D two-expert router `W(0) = 1`, `W(1) = -1` witnessing boundary tie-breaker dependence on
`Metric.closedBall`. -/
def signRouter1D (i : Fin 2) : ℝ :=
  if i = 0 then 1 else -1

/-- Top-1 selector for `signRouter1D` breaking the tie at `y = 0` in favor of expert `0`. -/
noncomputable def admitPrefer0 (y : ℝ) : Finset (Fin 2) :=
  if (0 : ℝ) ≤ y then {0} else {1}

/-- Top-1 selector for `signRouter1D` breaking the tie at `y = 0` in favor of expert `1`. -/
noncomputable def admitPrefer1 (y : ℝ) : Finset (Fin 2) :=
  if (0 : ℝ) < y then {0} else {1}

theorem admitPrefer0_isValidTopKSelector :
    IsValidTopKSelector signRouter1D 1 admitPrefer0 := by
  intro y
  unfold admitPrefer0
  split_ifs with hy
  · refine ⟨Finset.card_singleton 0, fun T hT => ?_⟩
    obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp hT
    fin_cases j
    · simp
    · simp only [Finset.sum_singleton, signRouter1D, RCLike.inner_apply, conj_trivial]
      norm_num
      linarith
  · refine ⟨Finset.card_singleton 1, fun T hT => ?_⟩
    obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp hT
    fin_cases j
    · simp only [Finset.sum_singleton, signRouter1D, RCLike.inner_apply, conj_trivial]
      norm_num
      linarith
    · simp

theorem admitPrefer1_isValidTopKSelector :
    IsValidTopKSelector signRouter1D 1 admitPrefer1 := by
  intro y
  unfold admitPrefer1
  split_ifs with hy
  · refine ⟨Finset.card_singleton 0, fun T hT => ?_⟩
    obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp hT
    fin_cases j
    · simp
    · simp only [Finset.sum_singleton, signRouter1D, RCLike.inner_apply, conj_trivial]
      norm_num
      linarith
  · refine ⟨Finset.card_singleton 1, fun T hT => ?_⟩
    obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp hT
    fin_cases j
    · simp only [Finset.sum_singleton, signRouter1D, RCLike.inner_apply, conj_trivial]
      norm_num
      linarith
    · simp

theorem signRouter1D_one_mem_topKCone :
    (1 : ℝ) ∈ TopKCone signRouter1D ({0} : Finset (Fin 2)) := by
  intro i hi j hj
  have hi0 : i = 0 := Finset.mem_singleton.mp hi
  have hj1 : j = 1 := by
    fin_cases j
    · exact absurd (Finset.mem_singleton_self 0) hj
    · rfl
  subst hi0; subst hj1
  simp [signRouter1D, RCLike.inner_apply]

theorem signRouter1D_topKRadius_one :
    topKRadius signRouter1D ({0} : Finset (Fin 2))
      (wallPairs_nonempty_of_card (by decide) (by decide)) (1 : ℝ) = 1 := by
  have hwp : wallPairs ({0} : Finset (Fin 2)) = {(0, 1)} := by decide
  unfold topKRadius
  simp only [hwp, Finset.inf'_singleton, wallDist, signRouter1D]
  norm_num [RCLike.inner_apply, Real.norm_eq_abs]

/-- **Boundary Tie-Breaker Witness (Holds):** `admitPrefer0` IS gate-free on the closed ball of
exact radius `topKRadius = 1` around `x = 1`. -/
theorem admitPrefer0_noGateOn_closedBall_at_radius :
    NoGateOn admitPrefer0 (1 : ℝ) (Metric.closedBall (1 : ℝ) 1) := by
  intro y hy
  rw [Metric.mem_closedBall, Real.dist_eq, abs_le] at hy
  unfold admitPrefer0
  rw [if_pos (by linarith), if_pos (by norm_num)]

/-- **Boundary Tie-Breaker Witness (Fails):** `admitPrefer1` is NOT gate-free on the closed ball
of exact radius `topKRadius = 1` around `x = 1` (it flips at the boundary point `y = 0`),
demonstrating why `topk_selector_noGateOn_ball_iff` requires `Metric.ball` for exact
tie-breaker independence. -/
theorem admitPrefer1_not_noGateOn_closedBall_at_radius :
    ¬ NoGateOn admitPrefer1 (1 : ℝ) (Metric.closedBall (1 : ℝ) 1) := by
  intro hno
  have h0 : (0 : ℝ) ∈ Metric.closedBall (1 : ℝ) 1 := by
    rw [Metric.mem_closedBall, Real.dist_eq]
    norm_num
  have heq := hno 0 h0
  unfold admitPrefer1 at heq
  rw [if_neg (by norm_num), if_pos (by norm_num)] at heq
  exact absurd heq (by decide)

end SharpnessAndNonVacuityWitnesses

end AtlasWhitebox.Superposition.TopKRouterPolytope
