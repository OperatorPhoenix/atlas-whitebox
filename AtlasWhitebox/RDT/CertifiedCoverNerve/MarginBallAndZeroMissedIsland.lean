import Mathlib
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.Superposition.TopKRouterPolytope
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

/-!
# Lipschitz Margin-Ball Soundness and Zero-Missed-Island Theorem

Defines `decisionCell`, `IsStrictWinner`, `winnerMargin`, `BallCover`, and `IsCertifiedCover`,
proves Lipschitz margin-ball soundness and multi-class `(2 L_s)`-Lipschitz winner-margin soundness,
bridges to `ReadoutConvexity`, `TopKRouterPolytope`, and `ResidualBiLipschitzInvertibility`, and
establishes the Zero-Missed-Island theorem (`zero_missed_island_of_finite_cover`,
`decision_image_subset_cover_labels`, `no_hidden_class_island`, `lipschitz_cover_isCertifiedCover`,
`zero_missed_island_of_lipschitz_margin_cover`).
-/

namespace AtlasWhitebox.RDT.CertifiedCoverNerve
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

set_option autoImplicit false

open scoped BigOperators
open Finset Metric
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.Superposition.TopKRouterPolytope
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility

section MarginBallSoundness

variable {E : Type*} [NormedAddCommGroup E]

/-- Decision cell (preimage) of class `y` under decision function `D : E → Y`. -/
def decisionCell {Y : Type*} (D : E → Y) (y : Y) : Set E :=
  {x : E | D x = y}

/-- Multi-class strict winner predicate: `s y x` strictly beats every rival `j ≠ y`. -/
def IsStrictWinner {Y : Type*} (s : Y → E → ℝ) (y : Y) (x : E) : Prop :=
  ∀ j : Y, j ≠ y → s j x < s y x

/-- Multi-class winner margin `min_{j ≠ y} (s_y(x) - s_j(x))` on a finite class set `Y`
with at least one rival. -/
noncomputable def winnerMargin {Y : Type*} [Fintype Y] [DecidableEq Y]
    (s : Y → E → ℝ) (y : Y) (hy : (Finset.univ.erase y).Nonempty) (x : E) : ℝ :=
  (Finset.univ.erase y).inf' hy (fun j => s y x - s j x)

/-- **Lipschitz Margin-Ball Lower Bound (`M x₀ - L r ≤ M x`).** -/
theorem lipschitz_margin_ball_slack {M : E → ℝ} {L r : ℝ} {x₀ : E}
    (hL : 0 ≤ L) (hLip : ∀ x y : E, |M x - M y| ≤ L * ‖x - y‖) :
    ∀ x ∈ Metric.closedBall x₀ r, |M x - M x₀| ≤ L * r ∧ M x₀ - L * r ≤ M x := fun x hx => by
  rw [Metric.mem_closedBall, dist_eq_norm] at hx
  have hdev := le_trans (hLip x x₀) (mul_le_mul_of_nonneg_left hx hL)
  exact ⟨hdev, by linarith [(abs_le.mp hdev).1]⟩

/-- **Strict Lipschitz Margin-Ball Soundness.** -/
theorem lipschitz_margin_ball_slack_and_pos {M : E → ℝ} {L r : ℝ} {x₀ : E}
    (hL : 0 ≤ L) (hLip : ∀ x y : E, |M x - M y| ≤ L * ‖x - y‖)
    (hcert : L * r < M x₀) :
    ∀ x ∈ Metric.closedBall x₀ r, M x₀ - L * r ≤ M x ∧ 0 < M x := fun x hx =>
  let hsl := (lipschitz_margin_ball_slack hL hLip x hx).2
  ⟨hsl, by linarith⟩

/-- **Constant-Decision Margin-Ball Certificate.** -/
theorem lipschitz_margin_ball_const_decision {Y : Type*} {D : E → Y} {y : Y}
    {M : E → ℝ} {L r : ℝ} {x₀ : E}
    (hL : 0 ≤ L) (hLip : ∀ x y : E, |M x - M y| ≤ L * ‖x - y‖)
    (hD : ∀ x : E, 0 < M x → D x = y)
    (hcert : L * r < M x₀) :
    Metric.closedBall x₀ r ⊆ decisionCell D y := fun x hx =>
  hD x (lipschitz_margin_ball_slack_and_pos hL hLip hcert x hx).2

omit [NormedAddCommGroup E] in
/-- Strict positivity of `winnerMargin` is equivalent to `IsStrictWinner`. -/
theorem multiclass_winnerMargin_pos_iff {Y : Type*} [Fintype Y] [DecidableEq Y]
    (s : Y → E → ℝ) (y : Y) (hy : (Finset.univ.erase y).Nonempty) (x : E) :
    0 < winnerMargin s y hy x ↔ IsStrictWinner s y x := by
  unfold winnerMargin IsStrictWinner; rw [Finset.lt_inf'_iff]
  exact ⟨fun h j hj => by linarith [h j (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩)],
    fun h j hj => by linarith [h j (Finset.mem_erase.mp hj).1]⟩

/-- **Lipschitz Constant of Multi-Class Winner Margin (`2 * L_s`).** -/
theorem multiclass_winnerMargin_lipschitz {Y : Type*} [Fintype Y] [DecidableEq Y]
    (s : Y → E → ℝ) (y : Y) (hy : (Finset.univ.erase y).Nonempty) {L_s : ℝ}
    (hLip : ∀ c : Y, ∀ x₁ x₂ : E, |s c x₁ - s c x₂| ≤ L_s * ‖x₁ - x₂‖) :
    ∀ x₁ x₂ : E, |winnerMargin s y hy x₁ - winnerMargin s y hy x₂| ≤ (2 * L_s) * ‖x₁ - x₂‖ := by
  have hone : ∀ a b : E, winnerMargin s y hy a - winnerMargin s y hy b ≤ (2 * L_s) * ‖a - b‖ := fun a b => by
    obtain ⟨j₀, hj₀, hmin⟩ := Finset.exists_mem_eq_inf' hy (fun j => s y b - s j b)
    have hle_a : winnerMargin s y hy a ≤ s y a - s j₀ a :=
      Finset.inf'_le (fun j => s y a - s j a) hj₀
    have hwb : winnerMargin s y hy b = s y b - s j₀ b := hmin
    linarith [(abs_le.mp (hLip y a b)).2, (abs_le.mp (hLip j₀ a b)).1]
  intro x₁ x₂; rw [abs_le]
  have h2 := hone x₂ x₁; rw [norm_sub_rev] at h2
  exact ⟨by linarith, hone x₁ x₂⟩

/-- **Multi-Class Winner-Margin Ball Soundness.** -/
theorem multiclass_winnerMargin_ball_sound {Y : Type*} [Fintype Y] [DecidableEq Y]
    (s : Y → E → ℝ) (y : Y) (hy : (Finset.univ.erase y).Nonempty) {L_s r : ℝ} {x₀ : E}
    (hL : 0 ≤ L_s)
    (hLip : ∀ c : Y, ∀ x₁ x₂ : E, |s c x₁ - s c x₂| ≤ L_s * ‖x₁ - x₂‖)
    (hcert : (2 * L_s) * r < winnerMargin s y hy x₀) :
    ∀ x ∈ Metric.closedBall x₀ r,
      winnerMargin s y hy x₀ - (2 * L_s) * r ≤ winnerMargin s y hy x ∧
        IsStrictWinner s y x := fun x hx =>
  let h := lipschitz_margin_ball_slack_and_pos (by linarith : 0 ≤ 2 * L_s)
    (multiclass_winnerMargin_lipschitz s y hy hLip) hcert x hx
  ⟨h.1, (multiclass_winnerMargin_pos_iff s y hy x).mp h.2⟩

/-- **Bridge to `ReadoutConvexity.StrictGreedyCell`.** -/
theorem linear_readout_closedBall_in_strictGreedyCell
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {K : Type*}
    (a : K → V) (c : K → ℝ) (s : K) {x₀ : V} {r : ℝ}
    (hcert : ∀ j : K, j ≠ s → ‖a s - a j‖ * r < ReadoutConvexity.margin a c s j x₀) :
    Metric.closedBall x₀ r ⊆ StrictGreedyCell a c s := fun x hx j hjs => by
  have hLip : ∀ u v : V, |ReadoutConvexity.margin a c s j u - ReadoutConvexity.margin a c s j v| ≤
      ‖a s - a j‖ * ‖u - v‖ := fun u v => by rw [margin_sub_eq_inner]; exact abs_real_inner_le_norm _ _
  have hpos := (lipschitz_margin_ball_slack_and_pos (norm_nonneg (a s - a j)) hLip (hcert j hjs) x hx).2
  unfold ReadoutConvexity.margin at hpos; linarith

/-- **Bridge to `TopKRouterPolytope.TopKCone`.** -/
theorem topk_router_closedBall_in_topKCone
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (W : ι → V) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    {x₀ : V} {r : ℝ} (hx₀ : x₀ ∈ TopKCone W S) (hr : r < topKRadius W S hwall x₀) :
    Metric.closedBall x₀ r ⊆ TopKCone W S := fun x hx => by
  rw [Metric.mem_closedBall, dist_eq_norm] at hx
  simpa [add_sub_cancel] using mem_topKCone_of_norm_lt_topKRadius hwall hx₀ (lt_of_le_of_lt hx hr)

/-- **Bridge to `ResidualBiLipschitzInvertibility.resBlock`.** -/
theorem resBlock_preimage_margin_ball_sound {f : E → E} {M : E → ℝ} {L_f L_M r : ℝ} {x₀ : E}
    (hLf : 0 ≤ L_f) (hLM : 0 ≤ L_M)
    (hLip_f : ∀ x y : E, ‖f x - f y‖ ≤ L_f * ‖x - y‖)
    (hLip_M : ∀ x y : E, |M x - M y| ≤ L_M * ‖x - y‖)
    (hcert : (L_M * (1 + L_f)) * r < M (resBlock f x₀)) :
    ∀ x ∈ Metric.closedBall x₀ r,
      M (resBlock f x₀) - (L_M * (1 + L_f)) * r ≤ M (resBlock f x) ∧
        0 < M (resBlock f x) :=
  lipschitz_margin_ball_slack_and_pos (mul_nonneg hLM (by linarith))
    (fun x y => (hLip_M _ _).trans ((mul_le_mul_of_nonneg_left (resBlock_bilipschitz hLip_f x y).2 hLM).trans_eq (by ring)))
    hcert

end MarginBallSoundness

section ZeroMissedIsland

variable {E Y I : Type*} [NormedAddCommGroup E]

/-- A labeled family of closed metric balls indexed by `I`. -/
structure BallCover (E : Type*) [NormedAddCommGroup E] (Y I : Type*) where
  center : I → E
  radius : I → ℝ
  label : I → Y

/-- A finite subcollection `S : Finset I` of `C` is a **certified cover** of domain `K` for
decision function `D` if `K` is covered by the closed balls in `S` and every ball in `S` has
constant decision equal to its declared label. -/
def IsCertifiedCover (D : E → Y) (K : Set E) (S : Finset I) (C : BallCover E Y I) : Prop :=
  (K ⊆ ⋃ i ∈ S, Metric.closedBall (C.center i) (C.radius i)) ∧
    (∀ i ∈ S, Metric.closedBall (C.center i) (C.radius i) ⊆ decisionCell D (C.label i))

/-- **Zero-Missed-Island Theorem (`zero_missed_island_of_finite_cover`):**
Every point `x ∈ K` lies inside some certified ball `i ∈ S` and carries `D x = C.label i`. -/
theorem zero_missed_island_of_finite_cover {D : E → Y} {K : Set E} {S : Finset I}
    {C : BallCover E Y I} (hcert : IsCertifiedCover D K S C) :
    ∀ x ∈ K, ∃ i ∈ S, x ∈ Metric.closedBall (C.center i) (C.radius i) ∧ D x = C.label i := fun x hx => by
  have hmem := hcert.1 hx; simp only [Set.mem_iUnion, exists_prop] at hmem
  rcases hmem with ⟨i, hi, hball⟩; exact ⟨i, hi, hball, hcert.2 i hi hball⟩

/-- **Decision-Image Completeness:**
Every decision label attained anywhere on `K` appears in `S.image C.label`. -/
theorem decision_image_subset_cover_labels [DecidableEq Y] {D : E → Y} {K : Set E} {S : Finset I}
    {C : BallCover E Y I} (hcert : IsCertifiedCover D K S C) :
    ∀ x ∈ K, D x ∈ S.image C.label := by
  intro x hx
  rcases zero_missed_island_of_finite_cover hcert x hx with ⟨i, hi, _, heq⟩
  exact heq ▸ Finset.mem_image_of_mem C.label hi

/-- **Hidden-Class Exclusion:**
Any class `y ∉ S.image C.label` has strictly empty intersection `decisionCell D y ∩ K = ∅`. -/
theorem no_hidden_class_island [DecidableEq Y] {D : E → Y} {K : Set E} {S : Finset I}
    {C : BallCover E Y I} (hcert : IsCertifiedCover D K S C) {y : Y}
    (hy : y ∉ S.image C.label) :
    decisionCell D y ∩ K = ∅ := by
  ext x; simp only [Set.mem_inter_iff, decisionCell, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
  intro hDx hxK; exact hy (hDx ▸ decision_image_subset_cover_labels hcert x hxK)

/-- **End-to-End Lipschitz Margin Cover Constructor.** -/
theorem lipschitz_cover_isCertifiedCover {D : E → Y} {K : Set E} {S : Finset I}
    {C : BallCover E Y I} (M : I → E → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hcov : K ⊆ ⋃ i ∈ S, Metric.closedBall (C.center i) (C.radius i))
    (hLip : ∀ i ∈ S, ∀ x y : E, |M i x - M i y| ≤ L * ‖x - y‖)
    (hD : ∀ i ∈ S, ∀ x : E, 0 < M i x → D x = C.label i)
    (hmargin : ∀ i ∈ S, L * C.radius i < M i (C.center i)) :
    IsCertifiedCover D K S C :=
  ⟨hcov, fun i hi => lipschitz_margin_ball_const_decision hL (hLip i hi) (hD i hi) (hmargin i hi)⟩

/-- **Zero-Missed-Island Theorem Directly from Per-Ball Lipschitz Margins.** -/
theorem zero_missed_island_of_lipschitz_margin_cover {D : E → Y} {K : Set E} {S : Finset I}
    {C : BallCover E Y I} (M : I → E → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hcov : K ⊆ ⋃ i ∈ S, Metric.closedBall (C.center i) (C.radius i))
    (hLip : ∀ i ∈ S, ∀ x y : E, |M i x - M i y| ≤ L * ‖x - y‖)
    (hD : ∀ i ∈ S, ∀ x : E, 0 < M i x → D x = C.label i)
    (hmargin : ∀ i ∈ S, L * C.radius i < M i (C.center i)) :
    ∀ x ∈ K, ∃ i ∈ S, x ∈ Metric.closedBall (C.center i) (C.radius i) ∧ D x = C.label i :=
  zero_missed_island_of_finite_cover (lipschitz_cover_isCertifiedCover M hL hcov hLip hD hmargin)

end ZeroMissedIsland

end AtlasWhitebox.RDT.CertifiedCoverNerve
