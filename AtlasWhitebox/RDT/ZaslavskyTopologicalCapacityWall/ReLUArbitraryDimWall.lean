import Mathlib
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.Sharpness2D

/-!
# Arbitrary-Dimension `ℝ^d` 1-Layer ReLU Chamber & Disconnected-Island Capacity Wall

Sub-module of `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall` proving that any 1-hidden-layer
ReLU network with width `m` and arbitrary linear skip on a finite-dimensional real inner-product
space `E` induces at most `zaslavskySum m (Module.finrank ℝ E)` pairwise-disconnected positive
decision islands.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
open AtlasWhitebox.RDT.DecisionTopologyNerve

noncomputable section

section ReLUArbitraryDimWall

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- General 1-hidden-layer ReLU MLP with arbitrary linear skip `⟨u, x⟩` on `E`. -/
def relu1Layer {m : ℕ} (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E) (x : E) : ℝ :=
  c + inner ℝ u x + ∑ i : Fin m, a i * max (inner ℝ (w i) x + b i) 0

/-- Continuity of `relu1Layer` on any real inner-product space `E`. -/
theorem relu1Layer_continuous {m : ℕ} (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E) :
    Continuous (relu1Layer c u a b w) :=
  (continuous_const.add (continuous_const.inner continuous_id)).add
    (continuous_finsetSum _ fun _ _ =>
      continuous_const.mul
        (((continuous_const.inner continuous_id).add continuous_const).max continuous_const))

/-- Closed hyperplane sign cell `C_σ`. -/
def ClosedSignCell {m : ℕ} (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) : Set E :=
  {x : E | ∀ i : Fin m, if σ i then 0 ≤ inner ℝ (w i) x + b i else inner ℝ (w i) x + b i ≤ 0}

/-- On every `ClosedSignCell w b σ`, `relu1Layer` equals an exact affine functional. -/
theorem relu1Layer_eq_affine_on_signCell {m : ℕ} (c : ℝ) (u : E) (a b : Fin m → ℝ)
    (w : Fin m → E) (σ : Fin m → Bool) :
    ∃ (cσ : ℝ) (uσ : E), ∀ x ∈ ClosedSignCell w b σ,
      relu1Layer c u a b w x = cσ + inner ℝ uσ x := by
  refine ⟨c + ∑ i : Fin m, if σ i then a i * b i else 0,
    u + ∑ i : Fin m, if σ i then a i • w i else 0, fun x hx => ?_⟩
  unfold relu1Layer
  rw [inner_add_left, sum_inner]
  have hterm : ∀ i : Fin m,
      a i * max (inner ℝ (w i) x + b i) 0 =
        (if σ i then a i * b i else 0) + inner ℝ (if σ i then a i • w i else 0) x := fun i => by
    have hi := hx i
    cases hσ : σ i
    · simp only [hσ, Bool.false_eq_true, ↓reduceIte, inner_zero_left, add_zero] at hi ⊢
      rw [max_eq_right hi, mul_zero]
    · simp only [hσ, ↓reduceIte] at hi ⊢
      rw [max_eq_left hi, real_inner_smul_left]; ring
  simp_rw [hterm, Finset.sum_add_distrib]; ring

/-- For every sign pattern `σ`, `{x ∈ ClosedSignCell w b σ | 0 < relu1Layer ... x}` is convex. -/
theorem relu1Layer_pos_on_signCell_convex {m : ℕ} (c : ℝ) (u : E) (a b : Fin m → ℝ)
    (w : Fin m → E) (σ : Fin m → Bool) :
    Convex ℝ {x : E | x ∈ ClosedSignCell w b σ ∧ 0 < relu1Layer c u a b w x} := by
  obtain ⟨cσ, uσ, haff⟩ := relu1Layer_eq_affine_on_signCell c u a b w σ
  intro x hx y hy t₁ t₂ ht₁ ht₂ hsum
  have hcell : t₁ • x + t₂ • y ∈ ClosedSignCell w b σ := fun i => by
    have hxi := hx.1 i; have hyi := hy.1 i
    have hlin : inner ℝ (w i) (t₁ • x + t₂ • y) + b i =
        t₁ * (inner ℝ (w i) x + b i) + t₂ * (inner ℝ (w i) y + b i) := by
      rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
      linear_combination -b i * hsum
    cases hσ : σ i <;> simp only [hσ, Bool.false_eq_true, ↓reduceIte] at hxi hyi ⊢ <;>
      rw [hlin] <;> nlinarith
  refine ⟨hcell, ?_⟩
  rw [haff _ hcell, inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have hpx : 0 < cσ + inner ℝ uσ x := haff x hx.1 ▸ hx.2
  have hpy : 0 < cσ + inner ℝ uσ y := haff y hy.1 ▸ hy.2
  have hrew : cσ + (t₁ * inner ℝ uσ x + t₂ * inner ℝ uσ y) =
      t₁ * (cσ + inner ℝ uσ x) + t₂ * (cσ + inner ℝ uσ y) := by linear_combination -cσ * hsum
  rw [hrew]
  rcases eq_or_lt_of_le ht₁ with rfl | ht₁p
  · have : t₂ = 1 := by linarith
    rw [zero_mul, zero_add, this, one_mul]; exact hpy
  · linarith [mul_pos ht₁p hpx, mul_nonneg ht₂ hpy.le]

/-- Elementary algebraic avoidance: any finite set of nonzero vectors admits a direction
non-orthogonal to all of them. -/
theorem exists_vec_not_ortho_all {ι : Type*} [DecidableEq ι] (s : Finset ι) (w : ι → E)
    (hw : ∀ i ∈ s, w i ≠ 0) :
    ∃ v : E, ∀ i ∈ s, inner ℝ (w i) v ≠ 0 := by
  induction s using Finset.induction_on with
  | empty => exact ⟨0, by simp⟩
  | @insert j s hjs ih =>
    obtain ⟨v₀, hv₀⟩ := ih fun i hi => hw i (Finset.mem_insert_of_mem hi)
    by_cases hj0 : inner ℝ (w j) v₀ ≠ 0
    · exact ⟨v₀, fun i hi => (Finset.mem_insert.mp hi).elim (fun h => h ▸ hj0) (hv₀ i)⟩
    · push Not at hj0
      have hwj_pos : 0 < inner ℝ (w j) (w j) := by
        rw [real_inner_self_eq_norm_sq]
        exact sq_pos_of_pos (norm_pos_iff.mpr (hw j (Finset.mem_insert_self j s)))
      let M : ℝ := 1 + ∑ i ∈ s, |inner ℝ (w i) (w j)| / |inner ℝ (w i) v₀|
      have hM_pos : 0 < M := by
        have := Finset.sum_nonneg (s := s) fun i _ =>
          div_nonneg (abs_nonneg (inner ℝ (w i) (w j))) (abs_nonneg (inner ℝ (w i) v₀))
        dsimp only [M]; linarith
      refine ⟨v₀ + M⁻¹ • w j, fun i hi => ?_⟩
      rcases Finset.mem_insert.mp hi with rfl | his
      · rw [inner_add_right, hj0, zero_add, real_inner_smul_right]
        exact (mul_pos (inv_pos.mpr hM_pos) hwj_pos).ne'
      · rw [inner_add_right, real_inner_smul_right]
        have hvi_pos : 0 < |inner ℝ (w i) v₀| := abs_pos.mpr (hv₀ i his)
        have hle := Finset.single_le_sum (f := fun k => |inner ℝ (w k) (w j)| / |inner ℝ (w k) v₀|)
          (fun k _ => div_nonneg (abs_nonneg _) (abs_nonneg _)) his
        have hmul_lt : M⁻¹ * |inner ℝ (w i) (w j)| < |inner ℝ (w i) v₀| := by
          rw [inv_mul_lt_iff₀ hM_pos]
          have : |inner ℝ (w i) (w j)| / |inner ℝ (w i) v₀| < M := by dsimp only [M]; linarith
          linarith [(div_lt_iff₀ hvi_pos).mp this]
        intro hzero
        have habs : |inner ℝ (w i) v₀| = M⁻¹ * |inner ℝ (w i) (w j)| := by
          rw [show inner ℝ (w i) v₀ = -(M⁻¹ * inner ℝ (w i) (w j)) by linarith,
            abs_neg, abs_mul, abs_of_pos (inv_pos.mpr hM_pos)]
        linarith

/-- Elementary open-ball hyperplane avoidance: every open ball `Metric.ball x₀ r` (`r > 0`)
contains a point avoiding finitely many proper affine hyperplanes. -/
theorem exists_ball_point_avoiding_hyperplanes {ι : Type*} [DecidableEq ι] (s : Finset ι)
    (w : ι → E) (b : ι → ℝ) (hw : ∀ i ∈ s, w i ≠ 0) (x₀ : E) {r : ℝ} (hr : 0 < r) :
    ∃ y ∈ Metric.ball x₀ r, ∀ i ∈ s, inner ℝ (w i) y + b i ≠ 0 := by
  by_cases hs : s.Nonempty
  · obtain ⟨v, hv⟩ := exists_vec_not_ortho_all s w hw
    obtain ⟨i₀, hi₀⟩ := hs
    have hvn_pos : 0 < ‖v‖ := norm_pos_iff.mpr fun h0 => hv i₀ hi₀ (by rw [h0, inner_zero_right])
    let s₁ : Finset ι := s.filter (fun i => inner ℝ (w i) x₀ + b i ≠ 0)
    let M : ℝ := 1 + (‖v‖ / r) + ∑ i ∈ s₁, |inner ℝ (w i) v| / |inner ℝ (w i) x₀ + b i|
    have hsum_nn : 0 ≤ ∑ i ∈ s₁, |inner ℝ (w i) v| / |inner ℝ (w i) x₀ + b i| :=
      Finset.sum_nonneg fun _ _ => div_nonneg (abs_nonneg _) (abs_nonneg _)
    have hvr_pos : 0 < ‖v‖ / r := div_pos hvn_pos hr
    have hM_pos : 0 < M := by dsimp only [M]; linarith
    refine ⟨x₀ + M⁻¹ • v, ?_, ?_⟩
    · rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs,
        abs_of_pos (inv_pos.mpr hM_pos), inv_mul_lt_iff₀ hM_pos]
      linarith [(div_lt_iff₀ hr).mp (show ‖v‖ / r < M by dsimp only [M]; linarith)]
    · intro i hi
      rw [inner_add_right, real_inner_smul_right]
      by_cases h0 : inner ℝ (w i) x₀ + b i = 0
      · rw [show inner ℝ (w i) x₀ + M⁻¹ * inner ℝ (w i) v + b i = M⁻¹ * inner ℝ (w i) v by linarith]
        exact mul_ne_zero (inv_pos.mpr hM_pos).ne' (hv i hi)
      · have hi1 : i ∈ s₁ := Finset.mem_filter.mpr ⟨hi, h0⟩
        have hle := Finset.single_le_sum (f := fun k => |inner ℝ (w k) v| / |inner ℝ (w k) x₀ + b k|)
          (fun _ _ => div_nonneg (abs_nonneg _) (abs_nonneg _)) hi1
        have hmul_lt : M⁻¹ * |inner ℝ (w i) v| < |inner ℝ (w i) x₀ + b i| := by
          rw [inv_mul_lt_iff₀ hM_pos]
          linarith [(div_lt_iff₀ (abs_pos.mpr h0)).mp (show |inner ℝ (w i) v| / |inner ℝ (w i) x₀ + b i| < M by dsimp only [M]; linarith)]
        intro hzero
        have habs : |inner ℝ (w i) x₀ + b i| = M⁻¹ * |inner ℝ (w i) v| := by
          rw [show inner ℝ (w i) x₀ + b i = -(M⁻¹ * inner ℝ (w i) v) by linarith,
            abs_neg, abs_mul, abs_of_pos (inv_pos.mpr hM_pos)]
        linarith
  · rw [Finset.not_nonempty_iff_eq_empty] at hs; subst hs
    exact ⟨x₀, Metric.mem_ball_self hr, by simp⟩

/-- **Arbitrary-Dimension `ℝ^d` 1-Layer ReLU Disconnected-Island Capacity Wall:**
any `N` pairwise-disconnected positive decision islands of a 1-hidden-layer ReLU MLP on `E`
satisfy `N ≤ zaslavskySum m (Module.finrank ℝ E)`. -/
theorem relu1Layer_disconnected_islands_le_zaslavsky [FiniteDimensional ℝ E] {m N : ℕ}
    (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E) (pts : Fin N → E)
    (hpos : ∀ k : Fin N, 0 < relu1Layer c u a b w (pts k))
    (hdisconn : ∀ j k : Fin N, j ≠ k →
      ¬ CellJoined (fun x => @decide (0 < relu1Layer c u a b w x) (Classical.propDecidable _))
          true (pts j) (pts k)) :
    N ≤ zaslavskySum m (Module.finrank ℝ E) := by
  classical
  let D : E → Bool := fun x => @decide (0 < relu1Layer c u a b w x) (Classical.propDecidable _)
  let act : Finset (Fin m) := Finset.univ.filter fun i => w i ≠ 0
  have hopen : IsOpen (DecisionCell D true) := by
    have : DecisionCell D true = (relu1Layer c u a b w) ⁻¹' Set.Ioi 0 := by ext x; simp [DecisionCell, D]
    rw [this]; exact isOpen_Ioi.preimage (relu1Layer_continuous c u a b w)
  have hex_int : ∀ k : Fin N, ∃ y : E,
      CellJoined D true (pts k) y ∧ 0 < relu1Layer c u a b w y ∧
      ∀ i ∈ act, inner ℝ (w i) y + b i ≠ 0 := fun k => by
    obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hopen (pts k) (by simp [DecisionCell, D, hpos k])
    obtain ⟨y, hy_ball, hy_avoid⟩ := exists_ball_point_avoiding_hyperplanes act w b
      (fun _ hi => (Finset.mem_filter.mp hi).2) (pts k) hr
    have hj := ((convex_ball (pts k) r).isPathConnected ⟨pts k, Metric.mem_ball_self hr⟩).joinedIn
      (pts k) (Metric.mem_ball_self hr) y hy_ball
    exact ⟨y, hj.mono hball, by simpa [DecisionCell, D] using hball hy_ball, hy_avoid⟩
  choose y hy_join hy_pos hy_avoid using hex_int
  let kAct : ℕ := act.card
  let eAct : Fin kAct ≃ {i : Fin m // i ∈ act} := (Fintype.equivFinOfCardEq (Fintype.card_coe act)).symm
  let wAct : Fin kAct → E := fun j => w (eAct j).1
  let bAct : Fin kAct → ℝ := fun j => b (eAct j).1
  let sig : Fin N → (Fin kAct → Bool) := fun p j => decide (0 < inner ℝ (wAct j) (y p) + bAct j)
  have hsig_inj : Function.Injective sig := fun p₁ p₂ hEq => by_contra fun hne => by
    let σFull : Fin m → Bool := fun i => decide (0 ≤ inner ℝ (w i) (y p₁) + b i)
    have hp1 : y p₁ ∈ ClosedSignCell w b σFull := fun i => by
      dsimp only [σFull]
      by_cases h : 0 ≤ inner ℝ (w i) (y p₁) + b i
      · simp [h]
      · simp [h]; linarith
    have hp2 : y p₂ ∈ ClosedSignCell w b σFull := fun i => by
      dsimp only [σFull]
      by_cases hact : i ∈ act
      · let j := eAct.symm ⟨i, hact⟩
        have hsig_j := congrFun hEq j
        have hj_eq : (eAct j).1 = i := congrArg Subtype.val (eAct.apply_symm_apply ⟨i, hact⟩)
        simp only [sig, wAct, bAct, hj_eq] at hsig_j
        by_cases h1 : 0 < inner ℝ (w i) (y p₁) + b i
        · have h2 : 0 < inner ℝ (w i) (y p₂) + b i :=
            of_decide_eq_true (hsig_j ▸ decide_eq_true h1)
          simp [h1.le, h2.le]
        · have hlt1 : inner ℝ (w i) (y p₁) + b i < 0 := lt_of_le_of_ne (not_lt.mp h1) (hy_avoid p₁ i hact)
          have h2 : ¬ 0 < inner ℝ (w i) (y p₂) + b i :=
            of_decide_eq_false (hsig_j ▸ decide_eq_false h1)
          have hlt2 : inner ℝ (w i) (y p₂) + b i < 0 := lt_of_le_of_ne (not_lt.mp h2) (hy_avoid p₂ i hact)
          simp [not_le.mpr hlt1, hlt2.le]
      · have hw0 : w i = 0 := by_contra fun h => hact (Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩)
        simp only [hw0, inner_zero_left, zero_add]
        by_cases hbi : 0 ≤ b i
        · simp [hbi]
        · simp [hbi]; linarith
    have hjoin_y : CellJoined D true (y p₁) (y p₂) :=
      (((relu1Layer_pos_on_signCell_convex c u a b w σFull).isPathConnected
        ⟨y p₁, hp1, hy_pos p₁⟩).joinedIn (y p₁) ⟨hp1, hy_pos p₁⟩ (y p₂) ⟨hp2, hy_pos p₂⟩).mono
        fun z hz => by simp [DecisionCell, D, hz.2]
    exact hdisconn p₁ p₂ hne
      (cellJoined_trans (hy_join p₁) (cellJoined_trans hjoin_y (cellJoined_symm (hy_join p₂))))
  let S : Finset (Fin kAct → Bool) := Finset.univ.image sig
  have hS_card : S.card = N := by rw [Finset.card_image_of_injective _ hsig_inj, Finset.card_fin]
  have hS_real : ∀ σ ∈ S, ∃ x : E,
      ∀ j : Fin kAct, if σ j then 0 < inner ℝ (wAct j) x + bAct j else inner ℝ (wAct j) x + bAct j < 0 := by
    intro σ hσ; obtain ⟨p, _, rfl⟩ := Finset.mem_image.mp hσ
    refine ⟨y p, fun j => ?_⟩
    dsimp only [sig]; by_cases h : 0 < inner ℝ (wAct j) (y p) + bAct j
    · simp [h]
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact lt_of_le_of_ne (not_lt.mp h) (hy_avoid p (eAct j).1 (eAct j).2)
  exact le_trans (hS_card ▸ zaslavsky_inner_product_bound kAct (Module.finrank ℝ E) le_rfl wAct bAct S hS_real)
    (zaslavskySum_mono_left ((Finset.card_le_univ act).trans_eq (Fintype.card_fin m)) (Module.finrank ℝ E))

/-- Strict open chamber bound for any 1-layer ReLU network in `E` (`dim E = d`). -/
theorem relu1Layer_strict_chambers_le_zaslavsky [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (S : Finset (Fin m → Bool))
    (hS : ∀ σ ∈ S, ∃ x : E,
      ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0) :
    S.card ≤ zaslavskySum m (Module.finrank ℝ E) :=
  zaslavsky_inner_product_bound m (Module.finrank ℝ E) le_rfl w b S hS

end ReLUArbitraryDimWall

end

end AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
