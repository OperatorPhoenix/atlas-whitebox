import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.BoundaryAlgebra

/-!
# Normalized mechanics inhabitant: full additive-write system (`0-D` / `1-D` / `d-D` trichotomy)

Unrestricted additive-write normalized residual stream exhibiting exact saturation (`0-D`),
unbiased scale invariance (`1-D`), and active biased full-space separation (`d-D`).
-/

namespace AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant

noncomputable section

/-! ## System 1: Full Additive-Write Normalized Residual Stream (`0-D` / `1-D` / `d-D` Trichotomy) -/

section FullWriteSystem

open Classical in
/-- Normalized residual-stream deterministic system under unrestricted additive writes `x ↦ x + δ`
and binary threshold observation `decide (c < NormalizedReadBall.read D eps A b e x)`. -/
def normalizedReadSystem {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E) :
    DeterministicSystem (residualDoctrine E) (allWritesRoster E) (signObservation E) where
  State := fun _ => E
  observe := fun _ x => decide (c < NormalizedReadBall.read D eps A b e x)
  evaluate := fun {_} a x =>
    let δ : E := a.1
    OutcomeDoctrine.Outcome.live () () (x + δ)

/-- Trivial constant-observation 0-D system (`State := Unit`). -/
def constantUnitSystem (E : Type) (val : Bool) :
    DeterministicSystem (residualDoctrine E) (allWritesRoster E) (signObservation E) where
  State := fun _ => Unit
  observe := fun _ _ => val
  evaluate := fun {_} _ _ => OutcomeDoctrine.Outcome.live () () ()

/-- **Regime 0 (Saturated 0-D Collapse):** When `A * √D ≤ |c - b|`, every two residual states are
`FutureEquivalent` under all additive writes. -/
theorem saturated_futureEquivalent {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hsat : A * Real.sqrt D ≤ |c - b|) :
    FutureEquivalent (normalizedReadSystem D eps A b c e) () x y := by
  have hconst : ∃ val : Bool, ∀ z : E,
      (normalizedReadSystem D eps A b c e).observe (c := ()) () z = val := by
    by_cases hbc : b ≤ c
    · refine ⟨false, fun z => ?_⟩
      have hbd := abs_read_sub_bias_lt D eps A b e z hD heps hA he
      have hcb : A * Real.sqrt D ≤ c - b := by rwa [abs_of_nonneg (sub_nonneg.mpr hbc)] at hsat
      have hnot : ¬ (c < NormalizedReadBall.read D eps A b e z) := by
        have hlt := (abs_lt.mp hbd).2
        linarith
      simp [normalizedReadSystem, hnot]
    · refine ⟨true, fun z => ?_⟩
      have hbd := abs_read_sub_bias_lt D eps A b e z hD heps hA he
      have hcb : A * Real.sqrt D ≤ b - c := by
        rw [abs_of_neg (sub_neg.mpr (not_le.mp hbc))] at hsat
        linarith
      have hlt : c < NormalizedReadBall.read D eps A b e z := by
        have hlow := (abs_lt.mp hbd).1
        linarith
      simp [normalizedReadSystem, hlt]
  rcases hconst with ⟨val, hval⟩
  let proj : Hom (normalizedReadSystem D eps A b c e) (constantUnitSystem E val) := {
    toState := fun _ _ => ()
    observe_naturality := by
      intro k i z
      cases k
      cases i
      exact (hval z).symm
    evaluate_naturality := fun _ _ => rfl
  }
  exact soundCongruence_le_futureEquivalent (homKernel_sound proj) () x y rfl

/-- **Saturated 0-D Crystal Equivalence (`CrystalState ≃ Unit`).** -/
def saturated_crystal_equiv_unit {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hsat : A * Real.sqrt D ≤ |c - b|) :
    CrystalState (normalizedReadSystem D eps A b c e) () ≃ Unit where
  toFun := fun _ => ()
  invFun := fun _ => crystalQuotient (normalizedReadSystem D eps A b c e) () (0 : E)
  left_inv := fun q => Quotient.inductionOn q fun (x : E) =>
    (crystalQuotient_eq_iff (normalizedReadSystem D eps A b c e) () (0 : E) x).mpr
      (saturated_futureEquivalent D eps A b c e 0 x hD heps hA he hsat)
  right_inv := fun _ => rfl

open Classical in
/-- Real-valued 1-D linear margin system (for the unbiased scale-invariant regime `c = b`). -/
def realLinearMarginSystem {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (e : E) :
    DeterministicSystem (residualDoctrine E) (allWritesRoster E) (signObservation E) where
  State := fun _ => ℝ
  observe := fun _ s => decide (0 < s)
  evaluate := fun {_} a s =>
    let δ : E := a.1
    OutcomeDoctrine.Outcome.live () () (s + inner ℝ e δ)

/-- Morphism projecting `normalizedReadSystem` at `c = b` onto the 1-D linear margin system. -/
def unbiasedLinearProjection {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) :
    Hom (normalizedReadSystem D eps A b b e) (realLinearMarginSystem e) where
  toState := fun _ x => inner ℝ e x
  observe_naturality := by
    intro k i x
    simp only [normalizedReadSystem, realLinearMarginSystem]
    congr 1
    exact propext (read_gt_bias_iff D eps A b e x hD heps hA).symm
  evaluate_naturality := by
    intro k a x
    let x' : E := x
    let δ : E := a.1
    change OutcomeDoctrine.Outcome.live (D := residualDoctrine E)
        (X := (realLinearMarginSystem e).State) (a := a.1) () () (inner ℝ e (x' + δ)) =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine E)
        (X := (realLinearMarginSystem e).State) (a := a.1) () () (inner ℝ e x' + inner ℝ e δ)
    rw [inner_add_right]

/-- **Regime 1 (Unbiased 1-D Recovery at `c = b`):** When the threshold equals the bias,
normalization cancels completely and `FutureEquivalent x y ↔ ⟪e, x⟫ = ⟪e, y⟫` (for ANY `e : E`). -/
theorem unbiased_futureEquivalent_iff {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e x y : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) :
    FutureEquivalent (normalizedReadSystem D eps A b b e) () x y ↔
      inner ℝ e x = inner ℝ e y := by
  constructor
  · intro hfe
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have h1 := (hfe 1).2 ⟨-x, trivial⟩
      cases h1 with
      | live _ _ hrel =>
        have hobs := hrel ()
        simp only [normalizedReadSystem] at hobs
        have hiff : (b < NormalizedReadBall.read D eps A b e (x + -x)) ↔
            (b < NormalizedReadBall.read D eps A b e (y + -x)) := by
          simpa using congrArg (· = true) hobs
        rw [read_gt_bias_iff D eps A b e _ hD heps hA,
          read_gt_bias_iff D eps A b e _ hD heps hA, add_neg_cancel, inner_zero_right,
          inner_add_right, inner_neg_right] at hiff
        have hpos : 0 < inner ℝ e y + -(inner ℝ e x) := by linarith
        exact (lt_irrefl (0 : ℝ)) (hiff.mpr hpos)
    · have h1 := (hfe 1).2 ⟨-y, trivial⟩
      cases h1 with
      | live _ _ hrel =>
        have hobs := hrel ()
        simp only [normalizedReadSystem] at hobs
        have hiff : (b < NormalizedReadBall.read D eps A b e (x + -y)) ↔
            (b < NormalizedReadBall.read D eps A b e (y + -y)) := by
          simpa using congrArg (· = true) hobs
        rw [read_gt_bias_iff D eps A b e _ hD heps hA,
          read_gt_bias_iff D eps A b e _ hD heps hA, add_neg_cancel, inner_zero_right,
          inner_add_right, inner_neg_right] at hiff
        have hpos : 0 < inner ℝ e x + -(inner ℝ e y) := by linarith
        exact (lt_irrefl (0 : ℝ)) (hiff.mp hpos)
  · intro heq
    exact soundCongruence_le_futureEquivalent
      (homKernel_sound (unbiasedLinearProjection D eps A b e hD heps hA)) () x y heq

/-- Unbiased 1-D realized quotient (`‖e‖ = 1`). -/
def unbiasedRealizedQuotient {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    DeterministicRealizedQuotient (normalizedReadSystem D eps A b b e) where
  target := realLinearMarginSystem e
  projection := unbiasedLinearProjection D eps A b e hD heps hA
  effective := {
    surjective := fun _ (s : ℝ) => ⟨s • e, by
      change inner ℝ e (s • e) = s
      rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]
      ring⟩
    descend := fun _ f _ k (s : ℝ) => f k (s • e)
    descend_comp := fun _ _ h k (x : E) => h k ((inner ℝ e x) • e) x (by
      change inner ℝ e ((inner ℝ e x) • e) = inner ℝ e x
      rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]
      ring)
  }

/-- Instantiation of `crystal_terminal_effective_quotient` on the unbiased 1-D quotient. -/
theorem unbiased_crystal_terminal {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    ∃ h : Hom (realLinearMarginSystem e) (crystalSystem (normalizedReadSystem D eps A b b e)),
      Hom.comp h (unbiasedLinearProjection D eps A b e hD heps hA) =
        crystalProjection (normalizedReadSystem D eps A b b e) ∧
      ∀ h' : Hom (realLinearMarginSystem e) (crystalSystem (normalizedReadSystem D eps A b b e)),
        Hom.comp h' (unbiasedLinearProjection D eps A b e hD heps hA) =
          crystalProjection (normalizedReadSystem D eps A b b e) →
          h' = h :=
  crystal_terminal_effective_quotient (unbiasedRealizedQuotient D eps A b e hD heps hA he)

/-- **Unbiased 1-D Crystal Equivalence (`CrystalState ≃ ℝ`).** -/
def unbiased_crystal_equiv_real {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b : ℝ) (e : E) (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    CrystalState (normalizedReadSystem D eps A b b e) () ≃ ℝ where
  toFun := Quotient.lift (fun (x : E) => inner ℝ e x) (fun x y hfe =>
    (unbiased_futureEquivalent_iff D eps A b e x y hD heps hA).mp hfe)
  invFun := fun s => crystalQuotient (normalizedReadSystem D eps A b b e) () (s • e)
  left_inv := fun q => Quotient.inductionOn q fun (x : E) =>
    (crystalQuotient_eq_iff (normalizedReadSystem D eps A b b e) () ((inner ℝ e x) • e) x).mpr
      ((unbiased_futureEquivalent_iff D eps A b e ((inner ℝ e x) • e) x hD heps hA).mpr (by
        rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring))
  right_inv := fun s => by
    change inner ℝ e (s • e) = s
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring

/-- Helper: 1-step separation of `x, y : E` under a write `t • e - x` whenever
`critThreshold 0 ≠ critThreshold ‖(y - x)_⊥‖ - ⟪e, y - x⟫`. -/
private theorem active_fullWrite_separate_from_left {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hne : critThreshold D eps A b c 0 ≠
      critThreshold D eps A b c ‖(y - x) - (inner ℝ e (y - x)) • e‖ - inner ℝ e (y - x)) :
    ∃ δ : E,
      (normalizedReadSystem D eps A b c e).observe (c := ()) () (x + δ) ≠
        (normalizedReadSystem D eps A b c e).observe (c := ()) () (y + δ) := by
  let w := y - x
  let a := inner ℝ e w
  let wp := w - a • e
  let t := (critThreshold D eps A b c 0 + (critThreshold D eps A b c ‖wp‖ - a)) / 2
  refine ⟨t • e - x, ?_⟩
  intro hobs
  have hiff : (c < NormalizedReadBall.read D eps A b e (x + (t • e - x))) ↔
      (c < NormalizedReadBall.read D eps A b e (y + (t • e - x))) := by
    simpa [normalizedReadSystem] using congrArg (· = true) hobs
  rw [read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact,
    read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact] at hiff
  have hx_eq : x + (t • e - x) = t • e := by abel
  have hy_eq : y + (t • e - x) = (t + a) • e + wp := by
    obtain ⟨_, hrep⟩ := NormalizedReadBall.chart e w he
    have : y + (t • e - x) = t • e + w := by dsimp [w]; abel
    rw [this, ← hrep, add_smul]
    dsimp [a, wp]
    abel
  have hdot_x : inner ℝ e (t • e) = t := by
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
  have hperp_x : t • e - (inner ℝ e (t • e)) • e = 0 := by rw [hdot_x, sub_self]
  obtain ⟨hwp_orth, _⟩ := NormalizedReadBall.chart e w he
  have hdot_y : inner ℝ e ((t + a) • e + wp) = t + a := by
    rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he, hwp_orth]
    ring
  have hperp_y : ((t + a) • e + wp) - (inner ℝ e ((t + a) • e + wp)) • e = wp := by
    rw [hdot_y]; abel
  rw [hx_eq, hy_eq, hperp_x, hdot_x, norm_zero, hperp_y, hdot_y] at hiff
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have h1 : critThreshold D eps A b c 0 < t := by dsimp [t]; linarith
    have h2 : ¬ (critThreshold D eps A b c ‖wp‖ < t + a) := by dsimp [t]; linarith
    exact h2 (hiff.mp h1)
  · have h1 : ¬ (critThreshold D eps A b c 0 < t) := by dsimp [t]; linarith
    have h2 : critThreshold D eps A b c ‖wp‖ < t + a := by dsimp [t]; linarith
    exact h1 (hiff.mpr h2)

/-- **1-Step Complete Separation for Unrestricted Additive Writes:**
In the active biased regime `0 < |c - b| < A * √D`, ANY two distinct vectors `x ≠ y` in `E`
are separated in a single additive write step `δ : E`. -/
theorem active_fullWrite_exists_separating_write {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) (hne : x ≠ y) :
    ∃ δ : E,
      (normalizedReadSystem D eps A b c e).observe (c := ()) () (x + δ) ≠
        (normalizedReadSystem D eps A b c e).observe (c := ()) () (y + δ) := by
  let w := y - x
  let a := inner ℝ e w
  let wp := w - a • e
  by_cases h1 : critThreshold D eps A b c 0 ≠ critThreshold D eps A b c ‖wp‖ - a
  · exact active_fullWrite_separate_from_left D eps A b c e x y hD heps hA he hgap hact h1
  · push Not at h1
    have h2 : critThreshold D eps A b c 0 ≠
        critThreshold D eps A b c ‖(x - y) - (inner ℝ e (x - y)) • e‖ - inner ℝ e (x - y) := by
      have hneg_w : x - y = -w := by dsimp [w]; abel
      have hneg_a : inner ℝ e (x - y) = -a := by rw [hneg_w, inner_neg_right]
      have hneg_wp : (x - y) - (inner ℝ e (x - y)) • e = -wp := by
        rw [hneg_a, hneg_w, neg_smul]; dsimp [wp]; abel
      rw [hneg_wp, norm_neg, hneg_a]
      intro h2eq
      have ha0 : a = 0 := by linarith
      have hct : critThreshold D eps A b c ‖wp‖ = critThreshold D eps A b c 0 := by linarith
      have hwp0 : ‖wp‖ = 0 := critThreshold_inj_nonneg D eps A b c ‖wp‖ 0
        hD heps hgap hact (norm_nonneg _) le_rfl hct
      have hwp_eq : wp = 0 := norm_eq_zero.mp hwp0
      obtain ⟨_, hrep⟩ := NormalizedReadBall.chart e w he
      have hw0 : w = 0 := by
        calc
          w = a • e + wp := hrep.symm
          _ = 0 := by rw [ha0, zero_smul, hwp_eq, add_zero]
      exact hne (sub_eq_zero.mp hw0).symm
    rcases active_fullWrite_separate_from_left D eps A b c e y x hD heps hA he hgap hact h2 with
      ⟨δ, hδ⟩
    exact ⟨δ, Ne.symm hδ⟩

/-- **Regime 2 (Full-Space `d`-D Crystallization Jump):**
Under unrestricted additive writes `x ↦ x + δ` in the active biased regime
`0 < |c - b| < A * √D`, two states are `FutureEquivalent` **if and only if** `x = y`. -/
theorem active_fullWrite_futureEquivalent_iff {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (normalizedReadSystem D eps A b c e) () x y ↔ x = y := by
  constructor
  · intro hfe
    by_contra hne
    rcases active_fullWrite_exists_separating_write D eps A b c e x y hD heps hA he hgap hact hne
      with ⟨δ, hδ⟩
    have h1 := (hfe 1).2 ⟨δ, trivial⟩
    cases h1 with
    | live _ _ hrel => exact hδ (hrel ())
  · rintro rfl
    exact futureEquivalent_refl (X := normalizedReadSystem D eps A b c e) () x

/-- Under unrestricted additive writes in the active biased regime, `normalizedReadSystem` is
already `FutureSeparated`. -/
theorem active_fullWrite_futureSeparated {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureSeparated (normalizedReadSystem D eps A b c e) := by
  intro c' x y hfe
  cases c'
  exact (active_fullWrite_futureEquivalent_iff D eps A b c e x y hD heps hA he hgap hact).mp hfe

/-- **Exact Full-Space Crystal Equivalence (`CrystalState ≃ E`)** under unrestricted writes. -/
def active_fullWrite_crystal_equiv_state {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    CrystalState (normalizedReadSystem D eps A b c e) () ≃ E where
  toFun := Quotient.lift (fun (x : E) => x) (fun x y hfe =>
    (active_fullWrite_futureEquivalent_iff D eps A b c e x y hD heps hA he hgap hact).mp hfe)
  invFun := crystalQuotient (normalizedReadSystem D eps A b c e) ()
  left_inv := fun q => Quotient.inductionOn q fun _ => rfl
  right_inv := fun _ => rfl

/-- **1-D Sufficiency Failure (Separation Theorem) under Full Additive Writes:**
Identical linear readout `⟪e, x⟫ = ⟪e, y⟫` with distinct squared norms `‖x‖² ≠ ‖y‖²` implies
`¬ FutureEquivalent x y` (with a 1-step separating write). -/
theorem active_fullWrite_1D_sufficiency_failure {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hnorm : ‖x‖ ^ 2 ≠ ‖y‖ ^ 2) :
    ¬ FutureEquivalent (normalizedReadSystem D eps A b c e) () x y := by
  intro hfe
  have hxy := (active_fullWrite_futureEquivalent_iff D eps A b c e x y hD heps hA he hgap hact).mp hfe
  exact hnorm (congrArg (fun z => ‖z‖ ^ 2) hxy)

/-- **Why Unrestricted Additive Writes Shatter Even 2-D `(⟪e, x⟫, ‖x‖²)`:**
For any nonzero orthogonal vector `v` (`⟪e, v⟫ = 0`, `v ≠ 0`), the antipodal pair `(v, -v)` has
identical linear readout (`0 = 0`) AND identical squared norm (`‖v‖² = ‖-v‖²`), yet is separated in
1 step under `normalizedReadSystem` (because an off-axis write breaks `O(e⊥)` symmetry via the
cross-term `2⟪x_⊥, δ_⊥⟫`). -/
theorem active_fullWrite_2D_antipodal_break {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e v : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hv_orth : inner ℝ e v = 0) (hv_ne : v ≠ 0) :
    inner ℝ e v = inner ℝ e (-v) ∧
      ‖v‖ ^ 2 = ‖-v‖ ^ 2 ∧
      ¬ FutureEquivalent (normalizedReadSystem D eps A b c e) () v (-v) := by
  refine ⟨by rw [inner_neg_right, hv_orth, neg_zero], by rw [norm_neg], ?_⟩
  intro hfe
  have hveq := (active_fullWrite_futureEquivalent_iff D eps A b c e v (-v) hD heps hA he hgap hact).mp hfe
  have h2v : (2 : ℝ) • v = 0 := by
    calc
      (2 : ℝ) • v = v + v := two_smul ℝ v
      _ = v + -v := by conv_lhs => rhs; rw [hveq]
      _ = 0 := add_neg_cancel v
  rcases smul_eq_zero.mp h2v with h2 | hv0
  · norm_num at h2
  · exact hv_ne hv0

end FullWriteSystem

end

end AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
