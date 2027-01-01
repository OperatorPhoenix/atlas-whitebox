import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Integral
import Mathlib.Tactic

/-! # Exposed two-route wall after the retained Wave 38 feedback update

The two endpoint matrices supply the four prediction vectors. The target is a
conditional readout coordinate. A realized later dispatch would also require a
matching reference, two paid reads and a paid dispatch. -/

namespace AtlasWhitebox.RDT.FeedbackDecisionWall

open Set MeasureTheory
noncomputable section

/-- L1 error to the prediction `(a,0,b,a)` at target `(x,y,z,w)`. -/
def err (x y z w a b : ℝ) : ℝ := |x-a| + |y| + |z-b| + |w-a|

def hinge (δ u : ℝ) : ℝ := max 0 (u-1+δ/2)

def wall (δ x w : ℝ) : ℝ := 1/2-δ+hinge δ x+hinge δ w

def width (δ x w : ℝ) : ℝ := δ-hinge δ x-hinge δ w

inductive Disposition | b2 | b3 | tied | declined deriving DecidableEq

/-- The valid two-route score readout, expressed in error units at threshold 0. -/
def dispatch (B e₂ e₃ : ℝ) : Disposition :=
  if B < min e₂ e₃ then .declined else
  if e₂ < e₃ then .b2 else if e₃ < e₂ then .b3 else .tied

private theorem dispatch_b2 (B a b : ℝ) : dispatch B a b = .b2 ↔ a < b ∧ a ≤ B := by
  unfold dispatch
  split_ifs <;> simp_all
  all_goals grind

private theorem dispatch_b3 (B a b : ℝ) : dispatch B a b = .b3 ↔ b < a ∧ b ≤ B := by
  unfold dispatch
  split_ifs <;> simp_all
  all_goals grind

private theorem dispatch_tied (B a b : ℝ) : dispatch B a b = .tied ↔ a = b ∧ b ≤ B := by
  unfold dispatch
  split_ifs <;> simp_all <;> grind

private theorem hinge_coord (δ x : ℝ) : |x-(1-δ/2)| = 1-x-δ/2+2*hinge δ x := by
  rcases le_total 0 (x-1+δ/2) with h | h
  · rw [hinge,max_eq_right h,abs_of_nonneg (by linarith)]; ring
  · rw [hinge,max_eq_left h,abs_of_nonpos (by linarith)]; ring

private theorem coord_min (z b : ℝ) : |z-b| = b+z-2*min z b := by
  rcases le_total z b with h | h
  · rw [min_eq_left h,abs_of_nonpos (by linarith)]; ring
  · rw [min_eq_right h,abs_of_nonneg (by linarith)]; ring

private theorem old_diff {δ x y z w : ℝ} (hd : 0 ≤ δ) (hx : x ≤ 1) (hz : z ≤ 1) (hw : w ≤ 1) :
    err x y z w 1 1 - err x y z w (1+δ) (2*δ) = if 2*δ ≤ z then 1-2*z else 1-4*δ := by
  unfold err
  rw [abs_of_nonpos (sub_nonpos.mpr hx),abs_of_nonpos (sub_nonpos.mpr hz),abs_of_nonpos (sub_nonpos.mpr hw),
    abs_of_nonpos (show x-(1+δ) ≤ 0 by linarith),abs_of_nonpos (show w-(1+δ) ≤ 0 by linarith)]
  split_ifs with h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]; ring
  · rw [abs_of_nonpos (show z-2*δ ≤ 0 by linarith)]; ring

private theorem new_diff {δ x y z w : ℝ} (hx : x ≤ 1) (hz : 0 ≤ z) (hw : w ≤ 1) :
    err x y z w (1-δ/2) (1-δ) - err x y z w 1 0 = 2*(wall δ x w - min z (1-δ)) := by
  unfold err wall
  rw [hinge_coord δ x,hinge_coord δ w,coord_min z (1-δ),abs_of_nonpos (sub_nonpos.mpr hx),
    abs_of_nonpos (sub_nonpos.mpr hw),sub_zero,abs_of_nonneg hz]
  ring

private theorem wall_bounds {δ x w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6) (hx : x ≤ 1) (hw : w ≤ 1) :
    2*δ ≤ wall δ x w ∧ wall δ x w ≤ 1/2 ∧ wall δ x w < 1-δ := by
  have hh (u : ℝ) (hu : u ≤ 1) : 0 ≤ hinge δ u ∧ hinge δ u ≤ δ/2 :=
    ⟨le_max_left ..,max_le (by linarith) (by linarith)⟩
  obtain ⟨hx₁,hx₂⟩ := hh x hx
  obtain ⟨hw₁,hw₂⟩ := hh w hw
  unfold wall
  constructor <;> [linarith; constructor <;> linarith]

/-- Old and new strict and tied pairwise comparisons on the entire target cube. -/
theorem paid_l1_feedback_wall_position {δ x y z w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (hx : x ∈ Icc 0 1) (hz : z ∈ Icc 0 1) (hw : w ∈ Icc 0 1) :
    let E := err x y z w
    (E 1 1 < E (1+δ) (2*δ) ↔ 1/2 < z) ∧ (E 1 1 = E (1+δ) (2*δ) ↔ z = 1/2) ∧
    (E (1-δ/2) (1-δ) < E 1 0 ↔ wall δ x w < z) ∧ (E (1-δ/2) (1-δ) = E 1 0 ↔ z = wall δ x w) := by
  dsimp only
  have ho := old_diff (y := y) hd.le hx.2 hz.2 hw.2
  have hn := new_diff (δ := δ) (y := y) hx.2 hz.1 hw.2
  have hlim := (wall_bounds hd hδ hx.2 hw.2).2.2
  split_ifs at ho <;> rcases le_total z (1-δ) with hl | hl <;>
    first | (rw [min_eq_left hl] at hn) | (rw [min_eq_right hl] at hn)
  all_goals constructor <;> [constructor <;> intro hh <;> linarith; skip]
  all_goals constructor <;> [constructor <;> intro hh <;> linarith; skip]
  all_goals constructor <;> constructor <;> intro hh <;> linarith

private theorem exposed_errors {δ x y z w : ℝ} (hd : 0 ≤ δ) (hx : x ≤ 1) (hy : 0 ≤ y)
    (hz : 2*δ ≤ z) (hw : w ≤ 1) :
    err x y z w (1+δ) (2*δ) = 2-x-w+y+z ∧ err x y z w 1 0 = 2-x-w+y+z := by
  simp only [err,abs_of_nonneg hy,sub_zero,abs_of_nonneg (show 0 ≤ z by linarith),
    abs_of_nonneg (sub_nonneg.mpr hz),abs_of_nonpos (sub_nonpos.mpr hx),abs_of_nonpos (sub_nonpos.mpr hw),
    abs_of_nonpos (show x-(1+δ) ≤ 0 by linarith),abs_of_nonpos (show w-(1+δ) ≤ 0 by linarith)]
  constructor <;> ring

/-- Necessary and sufficient conditions for the complete valid resolver to
engage b3 before and b2 after, including equality at the admission floor. -/
theorem complete_abstaining_route_flip {δ x y z w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (hx : x ∈ Icc 0 1) (hy : 0 ≤ y) (hz : z ∈ Icc 0 1) (hw : w ∈ Icc 0 1) (B : ℝ) :
    let E := err x y z w
    dispatch B (E 1 1) (E (1+δ) (2*δ)) = .b3 ∧ dispatch B (E (1-δ/2) (1-δ)) (E 1 0) = .b2 ↔
      wall δ x w < z ∧ z < 1/2 ∧ 2-x-w+y+z ≤ B := by
  dsimp only
  rw [dispatch_b3,dispatch_b2]
  obtain ⟨ho,he,hn,_⟩ := paid_l1_feedback_wall_position (y := y) hd hδ hx hz hw
  have hlt : err x y z w (1+δ) (2*δ) < err x y z w 1 1 ↔ z < 1/2 := by grind
  have hlim := (wall_bounds hd hδ hx.2 hw.2).1
  constructor
  · rintro ⟨⟨ha,hb⟩,⟨hc,_⟩⟩
    have hh := hn.mp hc
    obtain ⟨heo,_⟩ := exposed_errors hd.le hx.2 hy (hlim.trans hh.le) hw.2
    exact ⟨hh,hlt.mp ha,heo ▸ hb⟩
  · rintro ⟨hh,hz',hB⟩
    obtain ⟨heo,hen⟩ := exposed_errors hd.le hx.2 hy (hlim.trans hh.le) hw.2
    exact ⟨⟨hlt.mpr hz',heo.symm ▸ hB⟩,hn.mpr hh,(hn.mpr hh).le.trans (hen.symm ▸ hB)⟩

/-- First nonzero reception into a blank reference pays the L1 baseline. -/
theorem blank_reference_route_flip {δ x y z w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (hx : x ∈ Icc 0 1) (hy : 0 ≤ y) (hz : z ∈ Icc 0 1) (hw : w ∈ Icc 0 1) :
    let E := err x y z w
    let B := x+y+z+w
    dispatch B (E 1 1) (E (1+δ) (2*δ)) = .b3 ∧ dispatch B (E (1-δ/2) (1-δ)) (E 1 0) = .b2 ↔
      wall δ x w < z ∧ z < 1/2 ∧ 1 ≤ x+w := by
  dsimp only
  apply (complete_abstaining_route_flip hd hδ hx hy hz hw (x+y+z+w)).trans
  constructor <;> rintro ⟨ha,hb,hc⟩ <;> exact ⟨ha,hb,by linarith⟩

/-- At each exact pair wall, reaching the threshold produces a tie rather
than engagement. A wall below the threshold is masked by abstention. -/
theorem exposed_tied_walls {δ x y z w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (hx : x ∈ Icc 0 1) (hy : 0 ≤ y) (hz : z ∈ Icc 0 1) (hw : w ∈ Icc 0 1) (B : ℝ) :
    let E := err x y z w
    (dispatch B (E 1 1) (E (1+δ) (2*δ)) = .tied ↔ z = 1/2 ∧ 2-x-w+y+z ≤ B) ∧
    (dispatch B (E (1-δ/2) (1-δ)) (E 1 0) = .tied ↔ z = wall δ x w ∧ 2-x-w+y+z ≤ B) := by
  dsimp only
  obtain ⟨_,heo,_,hen⟩ := paid_l1_feedback_wall_position (y := y) hd hδ hx hz hw
  rw [dispatch_tied,dispatch_tied,heo,hen]
  have hlim := (wall_bounds hd hδ hx.2 hw.2).1
  constructor
  · constructor <;> rintro ⟨ha,hb⟩ <;> refine ⟨ha,?_⟩ <;>
      have h := (exposed_errors hd.le hx.2 hy (show 2*δ ≤ z by linarith) hw.2).1 <;> linarith
  · constructor <;> rintro ⟨ha,hb⟩ <;> refine ⟨ha,?_⟩ <;>
      have h := (exposed_errors hd.le hx.2 hy (show 2*δ ≤ z by linarith) hw.2).2 <;> linarith

/-- M15's selected prediction exceeds one by this amount in rows 0 and 3
of the retained Wave 38 event. -/
def wave38Delta : ℝ := 48949/629856

/-- Target coordinate in each of rows 0 and 3 of the retained reference. -/
def wave38TargetOuter : ℝ := 129/256

/-- Target coordinate in row 2 of the retained reference. Row 1 is zero. -/
def wave38TargetMiddle : ℝ := 5/32

/-- Paid first-reception magnitude at the sole retained target. -/
def wave38Baseline : ℝ := 149/128

/-- Replay of the sole retained target. The selected-route score remains
1/64, and the competing score improves by exactly 2δ. -/
theorem wave38_retained_target_score_replay :
    let δ := wave38Delta
    let S := fun a b => wave38Baseline-err wave38TargetOuter 0 wave38TargetMiddle wave38TargetOuter a b
    S (1+δ) (2*δ) = 1/64 ∧ S 1 0 = 1/64 ∧ S (1-δ/2) (1-δ) = S 1 1+2*δ ∧ S (1-δ/2) (1-δ) < 1/64 ∧
    dispatch 0 (-S 1 1) (-S (1+δ) (2*δ)) = .b3 ∧ dispatch 0 (-S (1-δ/2) (1-δ)) (-S 1 0) = .b3 := by
  norm_num [wave38Delta,wave38Baseline,wave38TargetOuter,wave38TargetMiddle,err,dispatch,min_def,
    abs_of_nonneg,abs_of_nonpos]

/-- At a different coherently priced target, b3 stays the preferred route
but its score reaches zero; decline changes into engagement. -/
theorem wave38_decline_to_b3 :
    let δ := wave38Delta
    let E := err (1/2) 0 0 (1/2)
    E (1+δ) (2*δ) < E 1 1 ∧ dispatch 1 (E 1 1) (E (1+δ) (2*δ)) = .declined ∧ E 1 0 = 1 ∧
    dispatch 1 (E (1-δ/2) (1-δ)) (E 1 0) = .b3 := by
  norm_num [wave38Delta,err,dispatch,min_def,abs_of_nonneg,abs_of_nonpos]

private def primitive (A B C u : ℝ) : ℝ := A*u^3/3+B*u^2/2+C*u

private theorem integrate_quadratic (f : ℝ → ℝ) {a b : ℝ} (hab : a ≤ b) (A B C : ℝ)
    (hf : ∀ u ∈ Icc a b, f u = A*u^2+B*u+C) :
    (∫ u in a..b, f u) = primitive A B C b - primitive A B C a := by
  calc
    _ = ∫ u in a..b, A*u^2+B*u+C := intervalIntegral.integral_congr (by rwa [uIcc_of_le hab])
    _ = _ := by
      have h₁ : Continuous (fun u : ℝ => A*u^2) := by fun_prop
      have h₂ : Continuous (fun u : ℝ => B*u) := by fun_prop
      have hab : Continuous (fun u : ℝ => A*u^2+B*u) := h₁.add h₂
      rw [intervalIntegral.integral_add (hab.intervalIntegrable ..) (continuous_const.intervalIntegrable ..),
        intervalIntegral.integral_add (h₁.intervalIntegrable ..) (h₂.intervalIntegrable ..),
        intervalIntegral.integral_const_mul,intervalIntegral.integral_const_mul,integral_pow,integral_id,
        intervalIntegral.integral_const, smul_eq_mul]
      unfold primitive
      norm_num
      ring

private theorem hinge_cont (δ : ℝ) : Continuous (hinge δ) := by unfold hinge; fun_prop

private theorem integral_hinge {δ v : ℝ} (hd : 0 < δ) (hv : v ≤ 1) :
    (∫ u in v..1, hinge δ u) = ((δ/2)^2 - (hinge δ v)^2)/2 := by
  let c := 1-δ/2
  have hc : c ≤ 1 := by dsimp [c]; linarith
  have tail (v : ℝ) (hv : c ≤ v) (hv1 : v ≤ 1) :
      (∫ u in v..1, hinge δ u) = primitive 0 1 (-c) 1 - primitive 0 1 (-c) v := by
    apply integrate_quadratic _ hv1
    intro u hu
    have hu' : 0 ≤ u-1+δ/2 := by have := hv.trans hu.1; dsimp [c] at this; linarith
    rw [hinge,max_eq_right hu']; dsimp [c]; ring
  rcases le_total v c with h | h
  · have hz := integrate_quadratic (hinge δ) h 0 0 0 (by
      intro u hu
      have hu' : u-1+δ/2 ≤ 0 := by have := hu.2; dsimp [c] at this; linarith
      simp [hinge,max_eq_left hu'])
    rw [←intervalIntegral.integral_add_adjacent_intervals ((hinge_cont δ).intervalIntegrable v c)
      ((hinge_cont δ).intervalIntegrable c 1),hz,tail c le_rfl hc]
    have hv' : v-1+δ/2 ≤ 0 := by dsimp [c] at h; linarith
    rw [hinge,max_eq_left hv']; dsimp [primitive,c]; ring
  · rw [tail v h hv,hinge,max_eq_right (show 0 ≤ v-1+δ/2 by dsimp [c] at h; linarith)]
    dsimp [primitive,c]; ring

private theorem section_integral {δ : ℝ} (hd : 0 < δ) (x : ℝ) {v : ℝ} (hv : v ≤ 1) :
    (∫ w in v..1, width δ x w) = (1-v)*(δ-hinge δ x)-((δ/2)^2-(hinge δ v)^2)/2 := by
  unfold width
  rw [intervalIntegral.integral_sub (continuous_const.intervalIntegrable ..) ((hinge_cont δ).intervalIntegrable ..),
    intervalIntegral.integral_const, smul_eq_mul, integral_hinge hd hv]

/-- Integrating the exact switched sections over the square gives the entire
pairwise-order change. Restricting to the blank-reference admission triangle
gives the volume actually switching from ENGAGED(b3) to ENGAGED(b2). The y
coordinate has unit length and is free on both comparisons. -/
theorem raw_and_exposed_swept_volumes {δ : ℝ} (hd : 0 < δ) (hδ : δ < 1/6) :
    (∫ x in (0:ℝ)..1, ∫ w in (0:ℝ)..1, width δ x w) = δ-δ^2/4 ∧
    (∫ x in (0:ℝ)..1, ∫ w in (1-x)..1, width δ x w) = δ/2-δ^2/4+δ^3/24 := by
  let a := δ/2
  let c := 1-a
  have ha : 0 ≤ a := by dsimp [a]; linarith
  have hac : a ≤ c := by dsimp [c,a]; linarith
  have hc : c ≤ 1 := by dsimp [c]; linarith
  have hzero : hinge δ 0 = 0 := by rw [hinge,max_eq_left]; linarith
  constructor
  · simp_rw [section_integral hd _ (by norm_num : (0:ℝ) ≤ 1),hzero,zero_pow (by decide : 2 ≠ 0),sub_zero,
      one_mul]
    have hcon : Continuous (fun x => δ-hinge δ x) := continuous_const.sub (hinge_cont δ)
    rw [intervalIntegral.integral_sub (hcon.intervalIntegrable ..)
      (continuous_const.intervalIntegrable ..),intervalIntegral.integral_sub (continuous_const.intervalIntegrable ..)
      ((hinge_cont δ).intervalIntegrable ..),integral_hinge hd (by norm_num : (0:ℝ) ≤ 1),hzero,
      intervalIntegral.integral_const,intervalIntegral.integral_const]
    simp [smul_eq_mul]; ring
  · let F := fun x : ℝ => x*(δ-hinge δ x)-(a^2-(hinge δ (1-x))^2)/2
    have hF : Continuous F := by unfold F hinge; fun_prop
    have hint : (∫ x in (0:ℝ)..1, ∫ w in (1-x)..1, width δ x w) = ∫ x in (0:ℝ)..1, F x := by
      apply intervalIntegral.integral_congr
      rw [uIcc_of_le (by norm_num : (0:ℝ) ≤ 1)]
      intro x hx
      change (∫ w in (1-x)..1, width δ x w) = F x
      rw [section_integral hd x (by linarith [hx.1] : 1-x ≤ 1)]
      dsimp [F,a]; ring
    have lo (x : ℝ) (hx : x ≤ c) : hinge δ x = 0 := by
      rw [hinge,max_eq_left]; dsimp [c,a] at hx; linarith
    have hi (x : ℝ) (hx : c ≤ x) : hinge δ x = x-c := by
      dsimp [c,a] at *; rw [hinge,max_eq_right (by linarith)]; ring
    have mirror_lo (x : ℝ) (hx : x ≤ a) : hinge δ (1-x) = a-x := by
      rw [hinge,max_eq_right]; dsimp [a] at *; ring; dsimp [a] at hx; linarith
    have mirror_hi (x : ℝ) (hx : a ≤ x) : hinge δ (1-x) = 0 := by
      rw [hinge,max_eq_left]; dsimp [a] at hx; linarith
    have part₁ := integrate_quadratic F ha (1/2) (δ-a) 0 (by
      intro x hx; dsimp [F]; rw [lo x (hx.2.trans hac),mirror_lo x hx.2]; ring)
    have part₂ := integrate_quadratic F hac 0 δ (-a^2/2) (by
      intro x hx; dsimp [F]; rw [lo x hx.2,mirror_hi x hx.1]; ring)
    have part₃ := integrate_quadratic F hc (-1) (δ+c) (-a^2/2) (by
      intro x hx; dsimp [F]; rw [hi x hx.1,mirror_hi x (hac.trans hx.1)]; ring)
    rw [hint,←intervalIntegral.integral_add_adjacent_intervals (hF.intervalIntegrable 0 a) (hF.intervalIntegrable a 1),
      ←intervalIntegral.integral_add_adjacent_intervals (hF.intervalIntegrable a c) (hF.intervalIntegrable c 1),
      part₁,part₂,part₃]
    dsimp [primitive,c,a]; ring

private def base (v : ℝ → ℝ) : Set (ℝ × ℝ) :=
  {p | p.1 ∈ Icc 0 1 ∧ p.2 ∈ Icc (v p.1) 1}

/-- Coordinates are ordered as `(y,((x,w),z))`. Taking `v=0` selects raw
preference reversals, and `v x = 1-x` selects their exposed subset. -/
def sweptTargets (δ : ℝ) (v : ℝ → ℝ) : Set (ℝ × ((ℝ × ℝ) × ℝ)) :=
  Icc 0 1 ×ˢ regionBetween (fun p : ℝ × ℝ => wall δ p.1 p.2) (fun _ => 1/2) (base v)

/-- Membership in the measured sets is the corresponding raw or full
dispatch change for every point in the declared cube, including all faces. -/
theorem mem_sweptTargets_iff {δ x y z w : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (hx : x ∈ Icc 0 1) (hy : y ∈ Icc 0 1) (hz : z ∈ Icc 0 1) (hw : w ∈ Icc 0 1) :
    let P := (y,((x,w),z))
    let E := err x y z w
    let B := x+y+z+w
    (P ∈ sweptTargets δ (fun _ => 0) ↔ E (1+δ) (2*δ) < E 1 1 ∧ E (1-δ/2) (1-δ) < E 1 0) ∧
    (P ∈ sweptTargets δ (fun x => 1-x) ↔ dispatch B (E 1 1) (E (1+δ) (2*δ)) = .b3 ∧
      dispatch B (E (1-δ/2) (1-δ)) (E 1 0) = .b2) := by
  dsimp only
  obtain ⟨ho,he,hn,_⟩ := paid_l1_feedback_wall_position (y := y) hd hδ hx hz hw
  have hold : err x y z w (1+δ) (2*δ) < err x y z w 1 1 ↔ z < 1/2 := by grind
  have hdispatch := blank_reference_route_flip hd hδ hx hy.1 hz hw
  dsimp only at hdispatch
  rw [hold,hn,hdispatch]
  change (y ∈ Icc 0 1 ∧ (x ∈ Icc 0 1 ∧ w ∈ Icc 0 1) ∧ wall δ x w < z ∧ z < 1/2 ↔ _) ∧
    (y ∈ Icc 0 1 ∧ (x ∈ Icc 0 1 ∧ 1-x ≤ w ∧ w ≤ 1) ∧ wall δ x w < z ∧ z < 1/2 ↔ _)
  have hbound : 1-x ≤ w ↔ 1 ≤ x+w := by constructor <;> intro hh <;> linarith
  simp [hx,hy,hw,hw.2,hbound,and_comm]
  exact and_assoc.symm

private theorem target_volume {δ : ℝ} (hd : 0 < δ) (hδ : δ < 1/6)
    (v : ℝ → ℝ) (hc : Continuous v) (hv : ∀ x ∈ Icc 0 1, v x ∈ Icc 0 1) :
    volume (sweptTargets δ v) = ENNReal.ofReal (∫ x in (0:ℝ)..1, ∫ w in (v x)..1, width δ x w) := by
  let K : Set (ℝ × ℝ) := (Icc 0 1) ×ˢ (Icc 0 1)
  have hK : IsCompact K := isCompact_Icc.prod isCompact_Icc
  have hsub : base v ⊆ K := fun p hp => ⟨hp.1, (hv p.1 hp.1).1.trans hp.2.1, hp.2.2⟩
  have hmeas : MeasurableSet (base v) :=
    (measurable_fst measurableSet_Icc).inter ((measurableSet_le (hc.measurable.comp measurable_fst)
      measurable_snd).inter (measurable_snd measurableSet_Iic))
  let f := fun p : ℝ × ℝ => wall δ p.1 p.2
  let g := fun _ : ℝ × ℝ => (1/2 : ℝ)
  let W := fun p : ℝ × ℝ => width δ p.1 p.2
  have hf : Continuous f := by unfold f wall hinge; fun_prop
  have hw : Continuous W := by unfold W width hinge; fun_prop
  have hg : Continuous g := continuous_const
  have hW : ∀ p, (g-f) p = W p := by intro p; dsimp [g,f,W,wall,width]; ring
  have hreg := volume_regionBetween_eq_integral (μ := (volume : Measure (ℝ × ℝ)))
    ((hf.continuousOn.integrableOn_compact hK).mono_set hsub)
    ((hg.continuousOn.integrableOn_compact hK).mono_set hsub) hmeas
    (fun p hp => (wall_bounds hd hδ (hsub hp).1.2 (hsub hp).2.2).2.1)
  change volume (Icc (0:ℝ) 1 ×ˢ regionBetween f g (base v)) = _
  rw [Measure.volume_eq_prod,Measure.prod_prod,Real.volume_Icc,sub_zero,ENNReal.ofReal_one,one_mul,
    Measure.volume_eq_prod,hreg,funext hW]
  congr 1
  have hWi : IntegrableOn W (base v) := (hw.continuousOn.integrableOn_compact hK).mono_set hsub
  rw [←integral_indicator hmeas,Measure.volume_eq_prod]
  rw [Measure.volume_eq_prod] at hWi
  rw [integral_prod _ ((integrable_indicator_iff hmeas).2 hWi)]
  rw [intervalIntegral.integral_of_le (by norm_num : (0:ℝ) ≤ 1),←integral_Icc_eq_integral_Ioc,
    ←integral_indicator measurableSet_Icc]
  apply integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  by_cases hx : x ∈ Icc (0:ℝ) 1
  · simp only [Set.indicator_of_mem hx, intervalIntegral.integral_of_le (hv x hx).2,
      ←integral_Icc_eq_integral_Ioc,←integral_indicator measurableSet_Icc]
    apply integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    by_cases hmem : w ∈ Icc (v x) 1
    · have hp : (x,w) ∈ base v := ⟨hx,hmem⟩
      simp [hp,hmem,W]
    · have hp : (x,w) ∉ base v := fun hm => hmem hm.2
      simp [hp,hmem]
  · have hp (w : ℝ) : (x,w) ∉ base v := fun hm => hx hm.1
    simp [hx,hp]

/-- Actual four-dimensional Lebesgue volumes of the two geometric switch sets. -/
theorem target_space_volumes {δ : ℝ} (hd : 0 < δ) (hδ : δ < 1/6) :
    volume (sweptTargets δ (fun _ => 0)) = ENNReal.ofReal (δ-δ^2/4) ∧
    volume (sweptTargets δ (fun x => 1-x)) = ENNReal.ofReal (δ/2-δ^2/4+δ^3/24) := by
  obtain ⟨h₁,h₂⟩ := raw_and_exposed_swept_volumes hd hδ
  constructor
  · rw [target_volume hd hδ _ continuous_const (fun _ _ => ⟨le_rfl,zero_le_one⟩),h₁]
  · rw [target_volume hd hδ (fun x : ℝ => 1-x) (by fun_prop) (fun _ hx => by
      constructor <;> linarith [hx.1,hx.2]),h₂]

end
end AtlasWhitebox.RDT.FeedbackDecisionWall
