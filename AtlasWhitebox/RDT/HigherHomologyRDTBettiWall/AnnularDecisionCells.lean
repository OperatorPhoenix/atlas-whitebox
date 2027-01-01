import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall.CycleNerveH1

/-!
# Explicit 2-D Annular Decision Cells (`β₀ = 1`, Non-Convex & Exact `C₄` Convex Open Covers)

Sub-module 2 of `AtlasWhitebox.RDT.HigherHomologyRDTBettiWall`.
Proves path-connectedness (`β₀ = 1`) via trig-free radial + chord-projection arcs, non-convexity,
and explicit 4-chart convex open covers with hollow `C₄` Čech nerve for both `boxAnnulus` (`L∞`)
and `euclidAnnulus` (`L₂`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherHomologyRDTBettiWall

open scoped BigOperators
open Finset

section AnnularDecisionCells

private theorem convex_comb_gt {α β u v c : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (hu : c < u) (hv : c < v) : c < α * u + β * v := by
  rcases eq_or_lt_of_le hα with rfl | hαp
  · rw [show β = 1 by linarith]; linarith
  · have h1 := mul_lt_mul_of_pos_left hu hαp
    have h2 := mul_le_mul_of_nonneg_left hv.le hβ
    have h3 : α * c + β * c = c := by rw [← add_mul, hαβ, one_mul]
    linarith

private theorem convex_comb_lt {α β u v c : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (hu : u < c) (hv : v < c) : α * u + β * v < c := by
  linarith [convex_comb_gt hα hβ hαβ (neg_lt_neg hu) (neg_lt_neg hv)]

/-- Open norm annulus `{x : E | r₁ < ‖x‖ ∧ ‖x‖ < r₂}` in any real normed space `E`. -/
def normAnnulus (E : Type*) [NormedAddCommGroup E] (r₁ r₂ : ℝ) : Set E :=
  {x : E | r₁ < ‖x‖ ∧ ‖x‖ < r₂}

private theorem radial_joinedIn_annulus {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) {x : E} (hx : x ∈ normAnnulus E r₁ r₂) :
    JoinedIn (normAnnulus E r₁ r₂) x ((((r₁ + r₂) / 2) / ‖x‖) • x) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_lo : r₁ < rm := by dsimp only [rm]; linarith
  have hrm_hi : rm < r₂ := by dsimp only [rm]; linarith
  have hrm_pos : 0 < rm := lt_trans hr₁ hrm_lo
  have hx_pos : 0 < ‖x‖ := lt_trans hr₁ hx.1
  refine ⟨{
    toFun := fun t => ((1 - (t : ℝ)) + (t : ℝ) * (rm / ‖x‖)) • x
    continuous_toFun :=
      ((continuous_const.sub continuous_subtype_val).add
        (continuous_subtype_val.mul continuous_const)).smul continuous_const
    source' := by simp
    target' := by simp [rm] }, fun t => ?_⟩
  have ht0 : (0 : ℝ) ≤ (t : ℝ) := t.2.1
  have ht1 : (t : ℝ) ≤ 1 := t.2.2
  have hcoeff_pos : 0 < (1 - (t : ℝ)) + (t : ℝ) * (rm / ‖x‖) := by
    have hdiv : 0 < rm / ‖x‖ := div_pos hrm_pos hx_pos
    rcases eq_or_lt_of_le ht0 with ht0' | ht0'
    · rw [← ht0']; norm_num
    · nlinarith
  have hnorm : ‖((1 - (t : ℝ)) + (t : ℝ) * (rm / ‖x‖)) • x‖ =
      (1 - (t : ℝ)) * ‖x‖ + (t : ℝ) * rm := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hcoeff_pos]; field_simp [hx_pos.ne']
  change r₁ < ‖((1 - (t : ℝ)) + (t : ℝ) * (rm / ‖x‖)) • x‖ ∧
    ‖((1 - (t : ℝ)) + (t : ℝ) * (rm / ‖x‖)) • x‖ < r₂
  rw [hnorm]
  exact ⟨convex_comb_gt (by linarith) ht0 (by ring) hx.1 hrm_lo,
    convex_comb_lt (by linarith) ht0 (by ring) hx.2 hrm_hi⟩

private theorem chord_joinedIn_annulus {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) {u v : E}
    (hu : ‖u‖ = (r₁ + r₂) / 2) (hv : ‖v‖ = (r₁ + r₂) / 2) (huv : u ≠ -v) :
    JoinedIn (normAnnulus E r₁ r₂) u v := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_lo : r₁ < rm := by dsimp only [rm]; linarith
  have hrm_hi : rm < r₂ := by dsimp only [rm]; linarith
  have hrm_pos : 0 < rm := lt_trans hr₁ hrm_lo
  let w : unitInterval → E := fun t => (1 - (t : ℝ)) • u + (t : ℝ) • v
  have hw_cont : Continuous w :=
    ((continuous_const.sub continuous_subtype_val).smul continuous_const).add
      (continuous_subtype_val.smul continuous_const)
  have hw_ne : ∀ t : unitInterval, w t ≠ 0 := by
    intro t h0
    rcases eq_or_lt_of_le t.2.1 with ht0' | ht0'
    · have hu0 : u = 0 := by simpa [w, ← ht0'] using h0
      rw [hu0, norm_zero] at hu; linarith
    · rcases eq_or_lt_of_le t.2.2 with ht1' | ht1'
      · have hv0 : v = 0 := by simpa [w, ht1'] using h0
        rw [hv0, norm_zero] at hv; linarith
      · have heq_smul : (1 - (t : ℝ)) • u = (-(t : ℝ)) • v := by
          rw [neg_smul]; exact eq_neg_of_add_eq_zero_left h0
        have hnorms := congrArg norm heq_smul
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_pos (by linarith), abs_neg, abs_of_pos ht0', hu, hv] at hnorms
        have ht_half : (t : ℝ) = 1 / 2 := by nlinarith
        rw [ht_half] at heq_smul
        have h2 : ((1 : ℝ) / 2) • u = ((1 : ℝ) / 2) • (-v) := by
          rw [smul_neg, ← neg_smul]; convert heq_smul using 2; norm_num
        exact huv (smul_right_injective E (by norm_num : ((1 : ℝ) / 2) ≠ 0) h2)
  refine ⟨{
    toFun := fun t => (rm / ‖w t‖) • w t
    continuous_toFun :=
      (continuous_const.div hw_cont.norm (fun t => norm_ne_zero_iff.mpr (hw_ne t))).smul hw_cont
    source' := by rw [show w 0 = u by simp [w], hu, div_self hrm_pos.ne', one_smul]
    target' := by rw [show w 1 = v by simp [w], hv, div_self hrm_pos.ne', one_smul] }, fun t => ?_⟩
  have hwn_pos : 0 < ‖w t‖ := norm_pos_iff.mpr (hw_ne t)
  have hnorm : ‖(rm / ‖w t‖) • w t‖ = rm := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hrm_pos hwn_pos),
      div_mul_cancel₀ _ hwn_pos.ne']
  change r₁ < ‖(rm / ‖w t‖) • w t‖ ∧ ‖(rm / ‖w t‖) • w t‖ < r₂
  exact ⟨hnorm.symm ▸ hrm_lo, hnorm.symm ▸ hrm_hi⟩

/-- **Trig-Free Radial + Chord-Projection Path-Connectedness of Any Norm Annulus (`β₀ = 1`):**
In ANY real normed space `E` admitting two points `p₀, p₁` on the mid-radius sphere
`‖p₀‖ = ‖p₁‖ = (r₁ + r₂) / 2` with `p₀ ≠ p₁` and `p₀ ≠ -p₁`, `normAnnulus E r₁ r₂` is
**path-connected (`IsPathConnected`)**! -/
theorem normAnnulus_isPathConnected_of_noncollinear_pair {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂)
    {p₀ p₁ : E}
    (hp₀ : ‖p₀‖ = (r₁ + r₂) / 2) (hp₁ : ‖p₁‖ = (r₁ + r₂) / 2)
    (hne : p₀ ≠ p₁) (hanti : p₀ ≠ -p₁) :
    IsPathConnected (normAnnulus E r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_pos : 0 < rm := by dsimp only [rm]; linarith
  refine ⟨p₀, ⟨by linarith, by linarith⟩, fun x hx => ?_⟩
  have hx_pos : 0 < ‖x‖ := lt_trans hr₁ hx.1
  let u : E := (rm / ‖x‖) • x
  have hu_norm : ‖u‖ = rm := by
    dsimp only [u]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hrm_pos hx_pos),
      div_mul_cancel₀ _ hx_pos.ne']
  have h2 : JoinedIn (normAnnulus E r₁ r₂) u p₀ := by
    by_cases hup : u = -p₀
    · have hup1 : u ≠ -p₁ := fun heq => hne (neg_inj.mp (hup.symm.trans heq))
      have hp10 : p₁ ≠ -p₀ := fun heq => hanti (by rw [heq, neg_neg])
      exact (chord_joinedIn_annulus hr₁ hr hu_norm hp₁ hup1).trans
        (chord_joinedIn_annulus hr₁ hr hp₁ hp₀ hp10)
    · exact chord_joinedIn_annulus hr₁ hr hu_norm hp₀ hup
  exact ((radial_joinedIn_annulus hr₁ hr hx).trans h2).symm

/-- Any norm annulus admitting a point on the mid-radius sphere is strictly non-convex (`0 ∉ A`). -/
theorem normAnnulus_not_convex_of_sphere_point {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂)
    {p : E} (hp : ‖p‖ = (r₁ + r₂) / 2) :
    ¬ Convex ℝ (normAnnulus E r₁ r₂) := by
  intro hconv
  have hp_mem : p ∈ normAnnulus E r₁ r₂ := ⟨by linarith, by linarith⟩
  have hnp_mem : -p ∈ normAnnulus E r₁ r₂ := ⟨by rw [norm_neg]; linarith, by rw [norm_neg]; linarith⟩
  have hmid := hconv hp_mem hnp_mem (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num : (1 : ℝ) / 2 + 1 / 2 = 1)
  rw [show ((1 : ℝ) / 2) • p + ((1 : ℝ) / 2) • (-p) = 0 by rw [smul_neg, add_neg_cancel]] at hmid
  have h0 : r₁ < ‖(0 : E)‖ := hmid.1
  rw [norm_zero] at h0; linarith

/-- Explicit 2-D Euclidean annulus `A₂(r₁, r₂) = {x : EuclideanSpace ℝ (Fin 2) | r₁ < ‖x‖ ∧ ‖x‖ < r₂}`. -/
def euclidAnnulus (r₁ r₂ : ℝ) : Set (EuclideanSpace ℝ (Fin 2)) :=
  normAnnulus (EuclideanSpace ℝ (Fin 2)) r₁ r₂

/-- Explicit 2-D `L∞` (Chebyshev) annulus `A_∞(r₁, r₂) = {x : Fin 2 → ℝ | r₁ < ‖x‖ ∧ ‖x‖ < r₂}`. -/
def boxAnnulus (r₁ r₂ : ℝ) : Set (Fin 2 → ℝ) :=
  normAnnulus (Fin 2 → ℝ) r₁ r₂

private theorem pi_fin2_norm_eq (x : Fin 2 → ℝ) : ‖x‖ = max |x 0| |x 1| := by
  rw [Pi.norm_def]
  have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
  have h1 : (Finset.univ.sup (fun i : Fin 2 => ‖x i‖₊) : NNReal) = max ‖x 0‖₊ ‖x 1‖₊ := by
    rw [huniv, Finset.sup_insert, Finset.sup_singleton]
  rw [h1, NNReal.coe_max, coe_nnnorm, coe_nnnorm, Real.norm_eq_abs, Real.norm_eq_abs]

/-- **`β₀ = 1` Path-Connectedness of the 2-D Euclidean Annulus (`euclidAnnulus_isPathConnected`).** -/
theorem euclidAnnulus_isPathConnected {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    IsPathConnected (euclidAnnulus r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_pos : 0 < rm := by dsimp only [rm]; linarith
  let p₀ : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 rm
  let p₁ : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 rm
  have hp₀ : ‖p₀‖ = rm := by dsimp only [p₀]; rw [PiLp.norm_single, Real.norm_eq_abs, abs_of_pos hrm_pos]
  have hp₁ : ‖p₁‖ = rm := by dsimp only [p₁]; rw [PiLp.norm_single, Real.norm_eq_abs, abs_of_pos hrm_pos]
  have hne : p₀ ≠ p₁ := fun h => by
    have h0 := congrFun (congrArg WithLp.ofLp h) 0; simp [p₀, p₁] at h0; linarith
  have hanti : p₀ ≠ -p₁ := fun h => by
    have h0 := congrFun (congrArg WithLp.ofLp h) 0; simp [p₀, p₁] at h0; linarith
  exact normAnnulus_isPathConnected_of_noncollinear_pair hr₁ hr hp₀ hp₁ hne hanti

/-- **Non-Convexity of the 2-D Euclidean Annulus (`euclidAnnulus_not_convex`).** -/
theorem euclidAnnulus_not_convex {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    ¬ Convex ℝ (euclidAnnulus r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_pos : 0 < rm := by dsimp only [rm]; linarith
  exact normAnnulus_not_convex_of_sphere_point hr₁ hr
    (p := (EuclideanSpace.single 0 rm : EuclideanSpace ℝ (Fin 2)))
    (by rw [PiLp.norm_single, Real.norm_eq_abs, abs_of_pos hrm_pos])

/-- **`β₀ = 1` Path-Connectedness of the 2-D `L∞` Box Annulus (`boxAnnulus_isPathConnected`).** -/
theorem boxAnnulus_isPathConnected {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    IsPathConnected (boxAnnulus r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_pos : 0 < rm := by dsimp only [rm]; linarith
  let p₀ : Fin 2 → ℝ := ![rm, 0]; let p₁ : Fin 2 → ℝ := ![0, rm]
  have hp₀ : ‖p₀‖ = rm := by rw [pi_fin2_norm_eq]; simp [p₀, abs_of_pos hrm_pos, hrm_pos.le]
  have hp₁ : ‖p₁‖ = rm := by rw [pi_fin2_norm_eq]; simp [p₁, abs_of_pos hrm_pos, hrm_pos.le]
  have hne : p₀ ≠ p₁ := fun h => by have h0 := congrFun h 0; simp [p₀, p₁] at h0; linarith
  have hanti : p₀ ≠ -p₁ := fun h => by have h0 := congrFun h 0; simp [p₀, p₁] at h0; linarith
  exact normAnnulus_isPathConnected_of_noncollinear_pair hr₁ hr hp₀ hp₁ hne hanti

/-- **Non-Convexity of the 2-D `L∞` Box Annulus (`boxAnnulus_not_convex`).** -/
theorem boxAnnulus_not_convex {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    ¬ Convex ℝ (boxAnnulus r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  have hrm_pos : 0 < rm := by dsimp only [rm]; linarith
  exact normAnnulus_not_convex_of_sphere_point hr₁ hr (p := (![rm, 0] : Fin 2 → ℝ))
    (by rw [pi_fin2_norm_eq]; simp [abs_of_pos hrm_pos, hrm_pos.le, rm])

/-- Explicit 4-chart convex open cover `U₀..U₃` of the 2-D `L∞` annulus `boxAnnulus r₁ r₂`:
right, top, left, and bottom open rectangles whose Čech nerve is the exact hollow 4-cycle `C₄`. -/
def boxAnnulusChart (r₁ r₂ : ℝ) : Fin 4 → Set (Fin 2 → ℝ)
  | ⟨0, _⟩ => {x | r₁ < x 0 ∧ x 0 < r₂ ∧ -r₂ < x 1 ∧ x 1 < r₂}
  | ⟨1, _⟩ => {x | -r₂ < x 0 ∧ x 0 < r₂ ∧ r₁ < x 1 ∧ x 1 < r₂}
  | ⟨2, _⟩ => {x | -r₂ < x 0 ∧ x 0 < -r₁ ∧ -r₂ < x 1 ∧ x 1 < r₂}
  | ⟨3, _⟩ => {x | -r₂ < x 0 ∧ x 0 < r₂ ∧ -r₂ < x 1 ∧ x 1 < -r₁}

theorem boxAnnulusChart_isOpen_and_convex (r₁ r₂ : ℝ) (i : Fin 4) :
    IsOpen (boxAnnulusChart r₁ r₂ i) ∧ Convex ℝ (boxAnnulusChart r₁ r₂ i) := by
  have hbox : ∀ a₀ b₀ a₁ b₁ : ℝ,
      IsOpen {x : Fin 2 → ℝ | a₀ < x 0 ∧ x 0 < b₀ ∧ a₁ < x 1 ∧ x 1 < b₁} ∧
      Convex ℝ {x : Fin 2 → ℝ | a₀ < x 0 ∧ x 0 < b₀ ∧ a₁ < x 1 ∧ x 1 < b₁} := fun a₀ b₀ a₁ b₁ => by
    refine ⟨?_, fun x hx y hy α β hα hβ hαβ => ?_⟩
    · have heq : {x : Fin 2 → ℝ | a₀ < x 0 ∧ x 0 < b₀ ∧ a₁ < x 1 ∧ x 1 < b₁} =
          ((fun x : Fin 2 → ℝ => x 0) ⁻¹' Set.Ioo a₀ b₀) ∩
          ((fun x : Fin 2 → ℝ => x 1) ⁻¹' Set.Ioo a₁ b₁) := Set.ext fun x => by simp [Set.Ioo, and_assoc]
      rw [heq]
      exact (isOpen_Ioo.preimage (continuous_apply 0)).inter
        (isOpen_Ioo.preimage (continuous_apply 1))
    · simp only [Set.mem_setOf_eq, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hx hy ⊢
      exact ⟨convex_comb_gt hα hβ hαβ hx.1 hy.1, convex_comb_lt hα hβ hαβ hx.2.1 hy.2.1,
        convex_comb_gt hα hβ hαβ hx.2.2.1 hy.2.2.1, convex_comb_lt hα hβ hαβ hx.2.2.2 hy.2.2.2⟩
  fin_cases i <;> exact hbox _ _ _ _

/-- The 4 convex open charts `boxAnnulusChart r₁ r₂` cover **100% of `boxAnnulus r₁ r₂`** for EVERY
`0 < r₁ < r₂`. -/
theorem boxAnnulusChart_iUnion_eq {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) :
    (⋃ i : Fin 4, boxAnnulusChart r₁ r₂ i) = boxAnnulus r₁ r₂ := by
  ext x
  simp only [Set.mem_iUnion, boxAnnulus, normAnnulus, Set.mem_setOf_eq, pi_fin2_norm_eq]
  constructor
  · rintro ⟨i, hi⟩
    fin_cases i <;> simp only [boxAnnulusChart, Set.mem_setOf_eq] at hi
    · exact ⟨lt_of_lt_of_le (lt_of_lt_of_le hi.1 (le_abs_self _)) (le_max_left _ _),
        max_lt (abs_lt.mpr ⟨by linarith, hi.2.1⟩) (abs_lt.mpr ⟨hi.2.2.1, hi.2.2.2⟩)⟩
    · exact ⟨lt_of_lt_of_le (lt_of_lt_of_le hi.2.2.1 (le_abs_self _)) (le_max_right _ _),
        max_lt (abs_lt.mpr ⟨hi.1, hi.2.1⟩) (abs_lt.mpr ⟨by linarith, hi.2.2.2⟩)⟩
    · exact ⟨lt_of_lt_of_le (by linarith [neg_le_abs (x 0)]) (le_max_left _ _),
        max_lt (abs_lt.mpr ⟨hi.1, by linarith⟩) (abs_lt.mpr ⟨hi.2.2.1, hi.2.2.2⟩)⟩
    · exact ⟨lt_of_lt_of_le (by linarith [neg_le_abs (x 1)]) (le_max_right _ _),
        max_lt (abs_lt.mpr ⟨hi.1, hi.2.1⟩) (abs_lt.mpr ⟨hi.2.2.1, by linarith⟩)⟩
  · rintro ⟨hlo, hhi⟩
    have h0b := abs_lt.mp (lt_of_le_of_lt (le_max_left _ _) hhi)
    have h1b := abs_lt.mp (lt_of_le_of_lt (le_max_right _ _) hhi)
    rcases lt_max_iff.mp hlo with h0gt | h1gt
    · rcases lt_abs.mp h0gt with hpos | hneg
      · exact ⟨0, by simp [boxAnnulusChart]; exact ⟨hpos, h0b.2, h1b.1, h1b.2⟩⟩
      · exact ⟨2, by simp [boxAnnulusChart]; exact ⟨h0b.1, by linarith, h1b.1, h1b.2⟩⟩
    · rcases lt_abs.mp h1gt with hpos | hneg
      · exact ⟨1, by simp [boxAnnulusChart]; exact ⟨h0b.1, h0b.2, hpos, h1b.2⟩⟩
      · exact ⟨3, by simp [boxAnnulusChart]; exact ⟨h0b.1, h0b.2, h1b.1, by linarith⟩⟩

/-- **Exact Hollow 4-Cycle `C₄` Čech Nerve of `boxAnnulusChart` (`boxAnnulusChart_isHollowCycleNerve`):**
For EVERY `0 < r₁ < r₂`, the 4 convex open charts have the exact hollow 4-cycle nerve `C₄`
(all 4 adjacent pairs overlap, opposite pairs are empty, and all triple intersections vanish)! -/
theorem boxAnnulusChart_isHollowCycleNerve {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr : r₁ < r₂) :
    IsHollowCycleNerve (by decide : 0 < 4) (boxAnnulusChart r₁ r₂) := by
  let rm : ℝ := (r₁ + r₂) / 2
  constructor
  · intro i
    fin_cases i
    · refine ⟨![rm, rm], ?_, ?_⟩ <;> simp only [boxAnnulusChart, cycNext, Set.mem_setOf_eq,
        Matrix.cons_val_zero, Matrix.cons_val_one, rm] <;>
        exact ⟨by linarith, by linarith, by linarith, by linarith⟩
    · refine ⟨![-rm, rm], ?_, ?_⟩ <;> simp only [boxAnnulusChart, cycNext, Set.mem_setOf_eq,
        Matrix.cons_val_zero, Matrix.cons_val_one, rm] <;>
        exact ⟨by linarith, by linarith, by linarith, by linarith⟩
    · refine ⟨![-rm, -rm], ?_, ?_⟩ <;> simp only [boxAnnulusChart, cycNext, Set.mem_setOf_eq,
        Matrix.cons_val_zero, Matrix.cons_val_one, rm] <;>
        exact ⟨by linarith, by linarith, by linarith, by linarith⟩
    · refine ⟨![rm, -rm], ?_, ?_⟩ <;> simp only [boxAnnulusChart, cycNext, Set.mem_setOf_eq,
        Matrix.cons_val_zero, Matrix.cons_val_one, rm] <;>
        exact ⟨by linarith, by linarith, by linarith, by linarith⟩
  · intro i j hij h1 h2
    fin_cases i <;> fin_cases j <;>
      first | exact absurd rfl hij | exact absurd rfl h1 | exact absurd rfl h2
            | (ext x; simp [boxAnnulusChart]; intros; linarith)

/-- Explicit 4-chart convex open half-disk slices inside `euclidAnnulus r₁ r₂`. -/
def euclidAnnulusChart (r₁ r₂ : ℝ) : Fin 4 → Set (EuclideanSpace ℝ (Fin 2))
  | ⟨0, _⟩ => {x | r₁ < x 0 ∧ ‖x‖ < r₂}
  | ⟨1, _⟩ => {x | r₁ < x 1 ∧ ‖x‖ < r₂}
  | ⟨2, _⟩ => {x | x 0 < -r₁ ∧ ‖x‖ < r₂}
  | ⟨3, _⟩ => {x | x 1 < -r₁ ∧ ‖x‖ < r₂}

theorem euclidAnnulusChart_isOpen_convex_subset (r₁ r₂ : ℝ) (i : Fin 4) :
    IsOpen (euclidAnnulusChart r₁ r₂ i) ∧
    Convex ℝ (euclidAnnulusChart r₁ r₂ i) ∧
    euclidAnnulusChart r₁ r₂ i ⊆ euclidAnnulus r₁ r₂ := by
  have hcoord_le : ∀ (x : EuclideanSpace ℝ (Fin 2)) (k : Fin 2), |x k| ≤ ‖x‖ := fun x k => by
    simpa [Real.norm_eq_abs] using PiLp.norm_apply_le x k
  have hopen_ball : IsOpen {x : EuclideanSpace ℝ (Fin 2) | ‖x‖ < r₂} :=
    isOpen_lt continuous_norm continuous_const
  have hconv_ball : Convex ℝ {x : EuclideanSpace ℝ (Fin 2) | ‖x‖ < r₂} := by
    have heq : {x : EuclideanSpace ℝ (Fin 2) | ‖x‖ < r₂} = Metric.ball 0 r₂ :=
      Set.ext fun x => by simp [Metric.mem_ball, dist_eq_norm]
    rw [heq]; exact convex_ball 0 r₂
  have hpos_slice : ∀ k : Fin 2,
      IsOpen {x : EuclideanSpace ℝ (Fin 2) | r₁ < x k ∧ ‖x‖ < r₂} ∧
      Convex ℝ {x : EuclideanSpace ℝ (Fin 2) | r₁ < x k ∧ ‖x‖ < r₂} ∧
      {x : EuclideanSpace ℝ (Fin 2) | r₁ < x k ∧ ‖x‖ < r₂} ⊆ euclidAnnulus r₁ r₂ := fun k =>
    ⟨(isOpen_lt continuous_const (PiLp.continuous_apply 2 _ k)).inter hopen_ball,
     fun x hx y hy α β hα hβ hαβ =>
       ⟨by simp only [Set.mem_setOf_eq, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul] at hx hy ⊢
           exact convex_comb_gt hα hβ hαβ hx.1 hy.1,
        hconv_ball hx.2 hy.2 hα hβ hαβ⟩,
     fun x hx => ⟨lt_of_lt_of_le (lt_of_lt_of_le hx.1 (le_abs_self (x k))) (hcoord_le x k), hx.2⟩⟩
  have hneg_slice : ∀ k : Fin 2,
      IsOpen {x : EuclideanSpace ℝ (Fin 2) | x k < -r₁ ∧ ‖x‖ < r₂} ∧
      Convex ℝ {x : EuclideanSpace ℝ (Fin 2) | x k < -r₁ ∧ ‖x‖ < r₂} ∧
      {x : EuclideanSpace ℝ (Fin 2) | x k < -r₁ ∧ ‖x‖ < r₂} ⊆ euclidAnnulus r₁ r₂ := fun k =>
    ⟨(isOpen_lt (PiLp.continuous_apply 2 _ k) continuous_const).inter hopen_ball,
     fun x hx y hy α β hα hβ hαβ =>
       ⟨by simp only [Set.mem_setOf_eq, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul] at hx hy ⊢
           exact convex_comb_lt hα hβ hαβ hx.1 hy.1,
        hconv_ball hx.2 hy.2 hα hβ hαβ⟩,
     fun x hx => ⟨lt_of_lt_of_le (by linarith [hx.1, neg_le_abs (x k)]) (hcoord_le x k), hx.2⟩⟩
  fin_cases i
  · exact hpos_slice 0
  · exact hpos_slice 1
  · exact hneg_slice 0
  · exact hneg_slice 1

/-- The 4 convex open slices `euclidAnnulusChart r₁ r₂` cover the entire Euclidean sub-annulus
`euclidAnnulus (√2 · r₁) r₂ ⊆ euclidAnnulus r₁ r₂`. -/
theorem euclidAnnulusChart_covers_subAnnulus {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) :
    euclidAnnulus (Real.sqrt 2 * r₁) r₂ ⊆ ⋃ i : Fin 4, euclidAnnulusChart r₁ r₂ i := by
  intro x hx
  simp only [Set.mem_iUnion]
  have hnorm_sq : ‖x‖ ^ 2 = x 0 ^ 2 + x 1 ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]; simp [Real.norm_eq_abs, sq_abs]
  have hgt : 2 * r₁ ^ 2 < x 0 ^ 2 + x 1 ^ 2 := by
    have hpos : 0 ≤ Real.sqrt 2 * r₁ := by positivity
    have hsq : (Real.sqrt 2 * r₁) ^ 2 < ‖x‖ ^ 2 := by nlinarith [hx.1]
    have h2 : (Real.sqrt 2 * r₁) ^ 2 = 2 * r₁ ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    linarith
  have hor : r₁ ^ 2 < x 0 ^ 2 ∨ r₁ ^ 2 < x 1 ^ 2 := by by_contra h; push Not at h; linarith
  rcases hor with h0 | h1
  · have h0abs : r₁ < |x 0| := by
      have : r₁ ^ 2 < |x 0| ^ 2 := by rwa [sq_abs]
      nlinarith [abs_nonneg (x 0)]
    rcases lt_abs.mp h0abs with hpos | hneg
    · exact ⟨0, ⟨hpos, hx.2⟩⟩
    · exact ⟨2, ⟨by linarith, hx.2⟩⟩
  · have h1abs : r₁ < |x 1| := by
      have : r₁ ^ 2 < |x 1| ^ 2 := by rwa [sq_abs]
      nlinarith [abs_nonneg (x 1)]
    rcases lt_abs.mp h1abs with hpos | hneg
    · exact ⟨1, ⟨hpos, hx.2⟩⟩
    · exact ⟨3, ⟨by linarith, hx.2⟩⟩

/-- **Exact Hollow 4-Cycle `C₄` Čech Nerve of `euclidAnnulusChart` (`euclidAnnulusChart_isHollowCycleNerve`):**
Whenever `0 < r₁` and `√2 · r₁ < r₂`, the 4 convex open slices inside `euclidAnnulus r₁ r₂` have
the exact hollow 4-cycle Čech nerve `C₄`! -/
theorem euclidAnnulusChart_isHollowCycleNerve {r₁ r₂ : ℝ} (hr₁ : 0 < r₁)
    (hr : Real.sqrt 2 * r₁ < r₂) :
    IsHollowCycleNerve (by decide : 0 < 4) (euclidAnnulusChart r₁ r₂) := by
  have hsq2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hlt_div : r₁ < r₂ / Real.sqrt 2 := (lt_div_iff₀ hsq2_pos).mpr (by linarith)
  let a : ℝ := (r₁ + r₂ / Real.sqrt 2) / 2
  have ha_lo : r₁ < a := by dsimp only [a]; linarith
  have ha_hi : a < r₂ / Real.sqrt 2 := by dsimp only [a]; linarith
  have ha_pos : 0 < a := lt_trans hr₁ ha_lo
  have hpair_norm : ∀ (s₀ s₁ : ℝ), |s₀| = a → |s₁| = a →
      ‖(WithLp.toLp 2 ![s₀, s₁] : EuclideanSpace ℝ (Fin 2))‖ < r₂ := by
    intro s₀ s₁ hs₀ hs₁
    have hsq : ‖(WithLp.toLp 2 ![s₀, s₁] : EuclideanSpace ℝ (Fin 2))‖ ^ 2 = 2 * a ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]; simp [Real.norm_eq_abs, hs₀, hs₁]; ring
    have ha_mul : Real.sqrt 2 * a < r₂ := by linarith [(lt_div_iff₀ hsq2_pos).mp ha_hi]
    have hsq_eq : (Real.sqrt 2 * a) ^ 2 = 2 * a ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    have hpos1 : 0 < Real.sqrt 2 * a := mul_pos hsq2_pos ha_pos
    nlinarith [norm_nonneg (WithLp.toLp 2 ![s₀, s₁] : EuclideanSpace ℝ (Fin 2))]
  have ha_abs : |a| = a := abs_of_pos ha_pos
  have hna_abs : |-a| = a := by rw [abs_neg, ha_abs]
  constructor
  · intro i
    fin_cases i
    · exact ⟨WithLp.toLp 2 ![a, a], ⟨by simpa using ha_lo, hpair_norm _ _ ha_abs ha_abs⟩,
        ⟨by simpa using ha_lo, hpair_norm _ _ ha_abs ha_abs⟩⟩
    · exact ⟨WithLp.toLp 2 ![-a, a], ⟨by simpa using ha_lo, hpair_norm _ _ hna_abs ha_abs⟩,
        ⟨by simpa using neg_lt_neg ha_lo, hpair_norm _ _ hna_abs ha_abs⟩⟩
    · exact ⟨WithLp.toLp 2 ![-a, -a], ⟨by simpa using neg_lt_neg ha_lo, hpair_norm _ _ hna_abs hna_abs⟩,
        ⟨by simpa using neg_lt_neg ha_lo, hpair_norm _ _ hna_abs hna_abs⟩⟩
    · exact ⟨WithLp.toLp 2 ![a, -a], ⟨by simpa using neg_lt_neg ha_lo, hpair_norm _ _ ha_abs hna_abs⟩,
        ⟨by simpa using ha_lo, hpair_norm _ _ ha_abs hna_abs⟩⟩
  · intro i j hij h1 h2
    fin_cases i <;> fin_cases j <;>
      first | exact absurd rfl hij | exact absurd rfl h1 | exact absurd rfl h2
            | (ext x; simp [euclidAnnulusChart]; intros; linarith)

end AnnularDecisionCells

end AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
