import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.BoundaryAlgebra

/-!
# Normalized mechanics inhabitant: exact 2-D slice crystallization & `NormalizedReadBall` bridge

Slice-preserving generator system (`x ↦ lam • x + α • e`, `lam > 0`), realized
2-D `NormalizedReadSlice` quotient, exact 2-D crystallization theorem
(`slice_futureEquivalent_iff_coords`), and explicit ball-certificate invariance
bridge to `VerificationKernel.Kernel.Decisions.NormalizedRead`.
-/

namespace AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant

noncomputable section

section Slice2DSystem

/-- Generators of the orthogonal-invariant / slice-preserving residual group:
`(α, lam)` acts by `x ↦ lam • x + α • e` (readout-axis shift + positive radial scaling). -/
def sliceDoctrine : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => ℝ × {lam : ℝ // 0 < lam}
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

def sliceRoster : GeneratorRoster sliceDoctrine where
  Admitted := fun _ => True

def sliceObs : ObservationDoctrine sliceDoctrine where
  Name := fun _ => Unit
  Value := fun _ => Bool

open Classical in
/-- Normalized residual-stream deterministic system under slice-preserving generators
`x ↦ lam • x + α • e` (`lam > 0`). -/
def sliceNormalizedSystem {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E) :
    DeterministicSystem sliceDoctrine sliceRoster sliceObs where
  State := fun _ => E
  observe := fun _ x => decide (c < NormalizedReadBall.read D eps A b e x)
  evaluate := fun {_} a x =>
    OutcomeDoctrine.Outcome.live () () (a.1.2.1 • x + a.1.1 • e)

/-- The 2-D `(t, s)` coordinate carrier `ℝ × {s : ℝ // 0 ≤ s}` of `NormalizedReadSlice`. -/
abbrev SliceCoord : Type := ℝ × {s : ℝ // 0 ≤ s}

open Classical in
/-- The realized 2-D quotient system directly observing `NormalizedReadSlice.score D eps A b t s`. -/
def sliceCoordinateSystem (D eps A b c : ℝ) :
    DeterministicSystem sliceDoctrine sliceRoster sliceObs where
  State := fun _ => SliceCoord
  observe := fun _ p => decide (c < NormalizedReadSlice.score D eps A b p.1 p.2.1)
  evaluate := fun {_} a p =>
    OutcomeDoctrine.Outcome.live () ()
      (a.1.2.1 * p.1 + a.1.1, ⟨a.1.2.1 * p.2.1, mul_nonneg (le_of_lt a.1.2.2) p.2.2⟩)

/-- Canonical 2-D projection `x ↦ (⟪e, x⟫, ‖x - ⟪e, x⟫ • e‖)` into `NormalizedReadSlice` coordinates. -/
def sliceCoords {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (e : E) (x : E) :
    SliceCoord :=
  (inner ℝ e x, ⟨‖x - (inner ℝ e x) • e‖, norm_nonneg _⟩)

private theorem slice_affine_coords {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (e z : E) (he : ‖e‖ = 1) (α lam : ℝ) (hlam : 0 < lam) :
    inner ℝ e (lam • z + α • e) = lam * inner ℝ e z + α ∧
      ‖(lam • z + α • e) - (inner ℝ e (lam • z + α • e)) • e‖ = lam * ‖z - (inner ℝ e z) • e‖ := by
  have hdot : inner ℝ e (lam • z + α • e) = lam * inner ℝ e z + α := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
  refine ⟨hdot, ?_⟩
  have hsub : (lam • z + α • e) - (inner ℝ e (lam • z + α • e)) • e = lam • (z - (inner ℝ e z) • e) := by
    rw [hdot, add_smul, mul_smul, smul_sub]; abel
  rw [hsub, norm_smul, Real.norm_eq_abs, abs_of_pos hlam]

/-- System morphism from `sliceNormalizedSystem` onto the 2-D `sliceCoordinateSystem`,
witnessed directly by `NormalizedReadBall.chart` and `NormalizedReadBall.read_chart`. -/
def sliceProjection {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E) (he : ‖e‖ = 1) :
    Hom (sliceNormalizedSystem D eps A b c e) (sliceCoordinateSystem D eps A b c) where
  toState := fun _ x => sliceCoords e x
  observe_naturality := by
    intro _ _ x
    let x' : E := x
    simp only [sliceNormalizedSystem, sliceCoordinateSystem, sliceCoords]
    obtain ⟨hw, hrep⟩ := NormalizedReadBall.chart e x' he
    have hread : NormalizedReadBall.read D eps A b e x' =
        NormalizedReadSlice.score D eps A b (inner ℝ e x') ‖x' - (inner ℝ e x') • e‖ := by
      conv_lhs => rw [← hrep]
      exact NormalizedReadBall.read_chart D eps A b (inner ℝ e x') e (x' - (inner ℝ e x') • e) he hw
    rw [hread]
  evaluate_naturality := by
    intro _ a x
    let x' : E := x
    obtain ⟨hdot, hperp⟩ := slice_affine_coords e x' he a.1.1 a.1.2.1 a.1.2.2
    change OutcomeDoctrine.Outcome.live (D := sliceDoctrine)
        (X := (sliceCoordinateSystem D eps A b c).State) (a := a.1) () ()
        (sliceCoords e (a.1.2.1 • x' + a.1.1 • e)) =
      OutcomeDoctrine.Outcome.live (D := sliceDoctrine)
        (X := (sliceCoordinateSystem D eps A b c).State) (a := a.1) () ()
        (a.1.2.1 * (sliceCoords e x').1 + a.1.1,
          ⟨a.1.2.1 * (sliceCoords e x').2.1, mul_nonneg (le_of_lt a.1.2.2) (sliceCoords e x').2.2⟩)
    exact congrArg _ (Prod.ext hdot (Subtype.ext hperp))

/-- Explicit right-inverse lifting `(t, s) ↦ t • e + s • u` using a perpendicular unit witness `u`. -/
theorem sliceCoords_lift {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (e u : E) (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) (p : SliceCoord) :
    sliceCoords e (p.1 • e + p.2.1 • u) = p := by
  have hdot : inner ℝ e (p.1 • e + p.2.1 • u) = p.1 := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, he, heu]; ring
  refine Prod.ext hdot (Subtype.ext ?_)
  change ‖(p.1 • e + p.2.1 • u) - (inner ℝ e (p.1 • e + p.2.1 • u)) • e‖ = p.2.1
  rw [hdot, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg p.2.2, hu, mul_one]

/-- When `E` has a perpendicular unit witness `u` (`dim E ≥ 2`), `sliceProjection` is an
`EffectiveQuotientMap` onto `SliceCoord`. -/
def sliceEffectiveQuotient {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e u : E)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    EffectiveQuotientMap (sliceNormalizedSystem D eps A b c e).State
      (sliceCoordinateSystem D eps A b c).State
      (sliceProjection D eps A b c e he).toState where
  surjective := fun _ (p : SliceCoord) => ⟨p.1 • e + p.2.1 • u, sliceCoords_lift e u he hu heu p⟩
  descend := fun _ f _ k (p : SliceCoord) => f k (p.1 • e + p.2.1 • u)
  descend_comp := fun _ _ h k (x : E) => h k _ x (sliceCoords_lift e u he hu heu (sliceCoords e x))

/-- The 2-D `(t, s)` `NormalizedReadSlice` coordinate system as a `DeterministicRealizedQuotient`
of `sliceNormalizedSystem` inside `VerificationKernel.Mechanics`. -/
def sliceRealizedQuotient {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e u : E)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    DeterministicRealizedQuotient (sliceNormalizedSystem D eps A b c e) where
  target := sliceCoordinateSystem D eps A b c
  projection := sliceProjection D eps A b c e he
  effective := sliceEffectiveQuotient D eps A b c e u he hu heu

/-- **Instantiation of `VerificationKernel.Mechanics.Core.DeterministicSystem.crystal_terminal_effective_quotient`**
on the realized 2-D `NormalizedReadSlice` quotient. -/
theorem slice_crystal_terminal {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e u : E)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    ∃ h : Hom (sliceCoordinateSystem D eps A b c)
        (crystalSystem (sliceNormalizedSystem D eps A b c e)),
      Hom.comp h (sliceProjection D eps A b c e he) =
        crystalProjection (sliceNormalizedSystem D eps A b c e) ∧
      ∀ h' : Hom (sliceCoordinateSystem D eps A b c)
          (crystalSystem (sliceNormalizedSystem D eps A b c e)),
        Hom.comp h' (sliceProjection D eps A b c e he) =
          crystalProjection (sliceNormalizedSystem D eps A b c e) →
          h' = h :=
  crystal_terminal_effective_quotient (sliceRealizedQuotient D eps A b c e u he hu heu)

/-- **Exact 2-D Crystallization Theorem (`(⟪e, x⟫, ‖x_⊥‖)` form):**
Under slice-preserving generators (`x ↦ lam • x + α • e`, `lam > 0`) in the active biased regime
`0 < |c - b| < A * √D`, two residual states are `FutureEquivalent` **if and only if** their
2-D `NormalizedReadSlice` coordinates `(⟪e, x⟫, ‖x_⊥‖)` are identical. -/
theorem slice_futureEquivalent_iff_coords {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (sliceNormalizedSystem D eps A b c e) () x y ↔
      sliceCoords e x = sliceCoords e y := by
  constructor
  · intro hfe
    let tx := inner ℝ e x; let sx := ‖x - tx • e‖
    let ty := inner ℝ e y; let sy := ‖y - ty • e‖
    have hshift : ∀ lam : ℝ, 0 < lam →
        critThreshold D eps A b c (lam * sx) - lam * tx =
          critThreshold D eps A b c (lam * sy) - lam * ty := by
      intro lam hlam; by_contra hne
      let α := ((critThreshold D eps A b c (lam * sx) - lam * tx) +
        (critThreshold D eps A b c (lam * sy) - lam * ty)) / 2
      cases (hfe 1).2 ⟨(α, ⟨lam, hlam⟩), trivial⟩ with
      | live _ _ hrel =>
        have hiff : (c < NormalizedReadBall.read D eps A b e (lam • x + α • e)) ↔
            (c < NormalizedReadBall.read D eps A b e (lam • y + α • e)) := by
          simpa [sliceNormalizedSystem] using congrArg (· = true) (hrel ())
        rw [read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact,
          read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact] at hiff
        obtain ⟨hdx, hpx⟩ := slice_affine_coords e x he α lam hlam
        obtain ⟨hdy, hpy⟩ := slice_affine_coords e y he α lam hlam
        rw [hpx, hdx, hpy, hdy] at hiff
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · exact (show ¬ (critThreshold D eps A b c (lam * sy) < lam * ty + α) by dsimp [α]; linarith)
            (hiff.mp (by dsimp [α]; linarith))
        · exact (show ¬ (critThreshold D eps A b c (lam * sx) < lam * tx + α) by dsimp [α]; linarith)
            (hiff.mpr (by dsimp [α]; linarith))
    have h1 := hshift 1 (by norm_num); simp only [one_mul] at h1
    have h2 := hshift 2 (by norm_num)
    have hrad_rel : critRadius D eps A b c (2 * sx) - critRadius D eps A b c (2 * sy) =
        2 * (critRadius D eps A b c sx - critRadius D eps A b c sy) := by
      unfold critThreshold at h1 h2; split_ifs at h1 h2 <;> linarith
    have hk := kappa_pos D A b c hD hgap hact
    have h2r : ∀ s : ℝ, 2 * critRadius D eps A b c s =
        Real.sqrt (4 * (D * eps / kappa D A b c) + 4 * s ^ 2 / kappa D A b c) := fun s => by
      unfold critRadius
      rw [show 4 * (D * eps / kappa D A b c) + 4 * s ^ 2 / kappa D A b c =
        2 ^ 2 * ((D * eps + s ^ 2) / kappa D A b c) by ring,
        Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    have hr2 : ∀ s : ℝ, critRadius D eps A b c (2 * s) =
        Real.sqrt (D * eps / kappa D A b c + 4 * s ^ 2 / kappa D A b c) := fun s => by
      unfold critRadius; congr 1; ring
    have huv : 4 * sx ^ 2 / kappa D A b c = 4 * sy ^ 2 / kappa D A b c :=
      sqrt_scale_diff_inj (div_pos (mul_pos hD heps) hk) (by positivity) (by positivity)
        (by rw [← hr2 sx, ← hr2 sy, ← h2r sx, ← h2r sy]; linarith)
    have hsx_sq : sx ^ 2 = sy ^ 2 := by
      have hmul := congrArg (· * kappa D A b c) huv
      simp only [div_mul_cancel₀ _ (ne_of_gt hk)] at hmul; linarith
    have hs_eq : sx = sy := by
      nlinarith [sq_nonneg (sx - sy), norm_nonneg (x - tx • e), norm_nonneg (y - ty • e)]
    have ht_eq : tx = ty := by rw [hs_eq] at h1; linarith
    exact Prod.ext ht_eq (Subtype.ext hs_eq)
  · intro heq
    exact soundCongruence_le_futureEquivalent
      (homKernel_sound (sliceProjection D eps A b c e he)) () x y heq

/-- **Exact 2-D Crystallization Theorem (`(⟪e, x⟫, ‖x‖²)` form):**
`FutureEquivalent x y ↔ ⟪e, x⟫ = ⟪e, y⟫ ∧ ‖x‖² = ‖y‖²`. -/
theorem slice_futureEquivalent_iff_dot_normSq {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (sliceNormalizedSystem D eps A b c e) () x y ↔
      inner ℝ e x = inner ℝ e y ∧ ‖x‖ ^ 2 = ‖y‖ ^ 2 := by
  rw [slice_futureEquivalent_iff_coords D eps A b c e x y hD heps hA he hgap hact]
  have hprod : sliceCoords e x = sliceCoords e y ↔
      inner ℝ e x = inner ℝ e y ∧ ‖x - (inner ℝ e x) • e‖ = ‖y - (inner ℝ e y) • e‖ :=
    ⟨fun h => ⟨congrArg Prod.fst h, congrArg (fun p => p.2.1) h⟩,
     fun ⟨h1, h2⟩ => Prod.ext h1 (Subtype.ext h2)⟩
  rw [hprod]
  exact dot_perpNorm_eq_iff_dot_normSq_eq e x y he

/-- **1-D Sufficiency Failure under Slice-Preserving Generators.** -/
theorem slice_1D_sufficiency_failure {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hnorm : ‖x‖ ^ 2 ≠ ‖y‖ ^ 2) :
    ¬ FutureEquivalent (sliceNormalizedSystem D eps A b c e) () x y := fun hfe =>
  hnorm ((slice_futureEquivalent_iff_dot_normSq D eps A b c e x y hD heps hA he hgap hact).mp hfe).2

/-- **Exact 2-D Crystal Equivalence (`CrystalState ≃ ℝ × {s : ℝ // 0 ≤ s}`):**
With any perpendicular unit witness `u` (`dim E ≥ 2`), the terminal crystallized state space of
`sliceNormalizedSystem` is canonically bijective to the 2-D `NormalizedReadSlice` plane. -/
def slice_crystal_equiv_2d {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    CrystalState (sliceNormalizedSystem D eps A b c e) () ≃ SliceCoord where
  toFun := Quotient.lift (fun (x : E) => sliceCoords e x) (fun x y hfe =>
    (slice_futureEquivalent_iff_coords D eps A b c e x y hD heps hA he hgap hact).mp hfe)
  invFun := fun p => crystalQuotient (sliceNormalizedSystem D eps A b c e) () (p.1 • e + p.2.1 • u)
  left_inv := fun q => Quotient.inductionOn q fun (x : E) =>
    (crystalQuotient_eq_iff (sliceNormalizedSystem D eps A b c e) ()
      ((sliceCoords e x).1 • e + (sliceCoords e x).2.1 • u) x).mpr
      ((slice_futureEquivalent_iff_coords D eps A b c e _ x hD heps hA he hgap hact).mpr
        (sliceCoords_lift e u he hu heu (sliceCoords e x)))
  right_inv := fun p => sliceCoords_lift e u he hu heu p

/-! ### Explicit Bridge to `VerificationKernel.Kernel.Decisions.NormalizedRead` (`NormalizedReadBall`) -/

/-- **Bridge Theorem 1 (Weak Ball-Certificate Invariance via `NormalizedReadBall.threshold_iff`):**
If two residual states `x, y : E` are `FutureEquivalent` in the 2-D crystallized normalized system,
then they share identical ball-wide normalized-read certifications for EVERY radius `r` and EVERY
threshold `c'`. -/
theorem slice_futureEquivalent_ball_threshold_iff {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c r c' : ℝ) (e u x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hfe : FutureEquivalent (sliceNormalizedSystem D eps A b c e) () x y) :
    (∀ z : E, ‖z - x‖ ^ 2 ≤ r ^ 2 → c' ≤ NormalizedReadBall.read D eps A b e z) ↔
      (∀ z : E, ‖z - y‖ ^ 2 ≤ r ^ 2 → c' ≤ NormalizedReadBall.read D eps A b e z) := by
  have hcoords := (slice_futureEquivalent_iff_coords D eps A b c e x y hD heps hA he hgap hact).mp hfe
  have hdot : inner ℝ e x = inner ℝ e y := congrArg Prod.fst hcoords
  have hperp : ‖x - (inner ℝ e x) • e‖ = ‖y - (inner ℝ e y) • e‖ := congrArg (fun p => p.2.1) hcoords
  obtain ⟨hwx, hrepx⟩ := NormalizedReadBall.chart e x he
  obtain ⟨hwy, hrepy⟩ := NormalizedReadBall.chart e y he
  have hx := NormalizedReadBall.threshold_iff D eps A b r (inner ℝ e x) c'
    e (x - (inner ℝ e x) • e) u hD heps (le_of_lt hA) he hwx hu heu
  have hy := NormalizedReadBall.threshold_iff D eps A b r (inner ℝ e y) c'
    e (y - (inner ℝ e y) • e) u hD heps (le_of_lt hA) he hwy hu heu
  rw [hrepx] at hx; rw [hrepy] at hy; rw [hx, hy, hperp, hdot]

/-- **Bridge Theorem 2 (Strict Ball-Certificate Invariance via `NormalizedReadBall.strict_threshold_iff`).** -/
theorem slice_futureEquivalent_ball_strict_threshold_iff {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c r c' : ℝ) (e u x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hfe : FutureEquivalent (sliceNormalizedSystem D eps A b c e) () x y) :
    (∀ z : E, ‖z - x‖ ^ 2 ≤ r ^ 2 → c' < NormalizedReadBall.read D eps A b e z) ↔
      (∀ z : E, ‖z - y‖ ^ 2 ≤ r ^ 2 → c' < NormalizedReadBall.read D eps A b e z) := by
  have hcoords := (slice_futureEquivalent_iff_coords D eps A b c e x y hD heps hA he hgap hact).mp hfe
  have hdot : inner ℝ e x = inner ℝ e y := congrArg Prod.fst hcoords
  have hperp : ‖x - (inner ℝ e x) • e‖ = ‖y - (inner ℝ e y) • e‖ := congrArg (fun p => p.2.1) hcoords
  obtain ⟨hwx, hrepx⟩ := NormalizedReadBall.chart e x he
  obtain ⟨hwy, hrepy⟩ := NormalizedReadBall.chart e y he
  have hx := NormalizedReadBall.strict_threshold_iff D eps A b r (inner ℝ e x) c'
    e (x - (inner ℝ e x) • e) u hD heps (le_of_lt hA) he hwx hu heu
  have hy := NormalizedReadBall.strict_threshold_iff D eps A b r (inner ℝ e y) c'
    e (y - (inner ℝ e y) • e) u hD heps (le_of_lt hA) he hwy hu heu
  rw [hrepx] at hx; rw [hrepy] at hy; rw [hx, hy, hperp, hdot]

/-- Well-defined descent of the ball-certification predicate onto the 2-D `CrystalState`. -/
def crystalBallCertified {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c r c' : ℝ) (e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    CrystalState (sliceNormalizedSystem D eps A b c e) () → Prop :=
  Quotient.lift
    (fun (x : E) => ∀ z : E, ‖z - x‖ ^ 2 ≤ r ^ 2 → c' ≤ NormalizedReadBall.read D eps A b e z)
    (fun x y hfe => propext (slice_futureEquivalent_ball_threshold_iff
      D eps A b c r c' e u x y hD heps hA he hu heu hgap hact hfe))

/-- Evaluating the descended crystal ball-certificate at `crystalQuotient x` equals the exact
1-D `NormalizedReadSlice.envelope` criterion. -/
theorem crystalBallCertified_mk_iff_envelope {E : Type}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c r c' : ℝ) (e u x : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    crystalBallCertified D eps A b c r c' e u hD heps hA he hu heu hgap hact
        (crystalQuotient (sliceNormalizedSystem D eps A b c e) () x) ↔
      (∀ t : ℝ, (t - inner ℝ e x) ^ 2 ≤ r ^ 2 →
        c' ≤ NormalizedReadSlice.envelope D eps A b r (inner ℝ e x)
          ‖x - (inner ℝ e x) • e‖ t) := by
  change (∀ z : E, ‖z - x‖ ^ 2 ≤ r ^ 2 → c' ≤ NormalizedReadBall.read D eps A b e z) ↔ _
  obtain ⟨hw, hrep⟩ := NormalizedReadBall.chart e x he
  have h := NormalizedReadBall.threshold_iff D eps A b r (inner ℝ e x) c'
    e (x - (inner ℝ e x) • e) u hD heps (le_of_lt hA) he hw hu heu
  rwa [hrep] at h

end Slice2DSystem

end

end AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
