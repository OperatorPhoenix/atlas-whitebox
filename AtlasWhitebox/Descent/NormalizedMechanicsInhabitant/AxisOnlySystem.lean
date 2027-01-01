import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant.BoundaryAlgebra

/-!
# Normalized mechanics inhabitant: readout-axis-only system (`1-D` nonlinear crystal)

Purely readout-axis additive writes (`x ↦ x + α • e`) crystallizing onto the nonlinear
hyperboloid-offset invariant `⟪e, x⟫ - critThreshold ‖x_⊥‖`.
-/

namespace AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant

noncomputable section

/-! ## System 2: Purely Readout-Axis Writes (`1-D` Nonlinear Hyperboloid-Offset Crystal) -/

section AxisOnlySystem

/-- Single-color doctrine whose generators are readout-axis shifts `α : ℝ` (`x ↦ x + α • e`). -/
def axisDoctrine : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => ℝ
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

def axisRoster : GeneratorRoster axisDoctrine where
  Admitted := fun _ => True

def axisObs : ObservationDoctrine axisDoctrine where
  Name := fun _ => Unit
  Value := fun _ => Bool

open Classical in
/-- Normalized residual stream under readout-axis writes `x ↦ x + α • e`. -/
def axisOnlySystem {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E) :
    DeterministicSystem axisDoctrine axisRoster axisObs where
  State := fun _ => E
  observe := fun _ x => decide (c < NormalizedReadBall.read D eps A b e x)
  evaluate := fun {_} a x =>
    let α : ℝ := a.1
    OutcomeDoctrine.Outcome.live () () (x + α • e)

/-- Nonlinear hyperboloid-offset coordinate `θ(x) = critThreshold(‖x_⊥‖) - ⟪e, x⟫`:
the exact minimal shift `α` needed to cross the normalized decision boundary along `e`. -/
def hyperboloidOffset {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x : E) : ℝ :=
  critThreshold D eps A b c ‖x - (inner ℝ e x) • e‖ - inner ℝ e x

open Classical in
/-- 1-D nonlinear quotient system carried by `hyperboloidOffset`. -/
def hyperboloidOffsetSystem : DeterministicSystem axisDoctrine axisRoster axisObs where
  State := fun _ => ℝ
  observe := fun _ θ => decide (θ < 0)
  evaluate := fun {_} a θ =>
    let α : ℝ := a.1
    OutcomeDoctrine.Outcome.live () () (θ - α)

/-- Morphism from `axisOnlySystem` to `hyperboloidOffsetSystem`. -/
def hyperboloidOffsetProjection {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    Hom (axisOnlySystem D eps A b c e) hyperboloidOffsetSystem where
  toState := fun _ x => hyperboloidOffset D eps A b c e x
  observe_naturality := by
    intro k i x
    simp only [axisOnlySystem, hyperboloidOffsetSystem, hyperboloidOffset]
    congr 1
    exact propext ((read_gt_iff_critThreshold D eps A b c e x hD heps hA he hgap hact).trans
      sub_neg.symm).symm
  evaluate_naturality := by
    intro k a x
    let x' : E := x
    let α : ℝ := a.1
    change OutcomeDoctrine.Outcome.live (D := axisDoctrine)
        (X := hyperboloidOffsetSystem.State) (a := a.1) () ()
        (hyperboloidOffset D eps A b c e (x' + α • e)) =
      OutcomeDoctrine.Outcome.live (D := axisDoctrine)
        (X := hyperboloidOffsetSystem.State) (a := a.1) () ()
        (hyperboloidOffset D eps A b c e x' - α)
    congr 1
    unfold hyperboloidOffset
    have hdot : inner ℝ e (x' + α • e) = inner ℝ e x' + α := by
      rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
    have hperp : (x' + α • e) - (inner ℝ e (x' + α • e)) • e = x' - (inner ℝ e x') • e := by
      rw [hdot, add_smul]; abel
    rw [hperp, hdot]
    show (_ : ℝ) = _
    ring

/-- **Exact Nonlinear 1-D Crystallization under Readout-Axis Writes Only:**
Even when restricted purely to readout-axis writes `x ↦ x + α • e`, `FutureEquivalent x y` is NOT
linear projection `⟪e, x⟫ = ⟪e, y⟫` — it is exact equality of the nonlinear hyperboloid offset
`critThreshold ‖x_⊥‖ - ⟪e, x⟫`. -/
theorem axisOnly_futureEquivalent_iff {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (axisOnlySystem D eps A b c e) () x y ↔
      hyperboloidOffset D eps A b c e x = hyperboloidOffset D eps A b c e y := by
  constructor
  · intro hfe
    by_contra hne
    let α := (hyperboloidOffset D eps A b c e x + hyperboloidOffset D eps A b c e y) / 2
    have h1 := (hfe 1).2 ⟨α, trivial⟩
    cases h1 with
    | live _ _ hrel =>
      have hobs := hrel ()
      have hiff : (c < NormalizedReadBall.read D eps A b e (x + α • e)) ↔
          (c < NormalizedReadBall.read D eps A b e (y + α • e)) := by
        simpa [axisOnlySystem] using congrArg (· = true) hobs
      rw [read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact,
        read_gt_iff_critThreshold D eps A b c e _ hD heps hA he hgap hact] at hiff
      have hdot_x : inner ℝ e (x + α • e) = inner ℝ e x + α := by
        rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
      have hperp_x : (x + α • e) - (inner ℝ e (x + α • e)) • e = x - (inner ℝ e x) • e := by
        rw [hdot_x, add_smul]; abel
      have hdot_y : inner ℝ e (y + α • e) = inner ℝ e y + α := by
        rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
      have hperp_y : (y + α • e) - (inner ℝ e (y + α • e)) • e = y - (inner ℝ e y) • e := by
        rw [hdot_y, add_smul]; abel
      rw [hperp_x, hdot_x, hperp_y, hdot_y] at hiff
      unfold hyperboloidOffset at hne
      rcases lt_or_gt_of_ne hne with hlt | hgt
      · have hx : critThreshold D eps A b c ‖x - (inner ℝ e x) • e‖ < inner ℝ e x + α := by
          dsimp [α, hyperboloidOffset]; linarith
        have hy : ¬ (critThreshold D eps A b c ‖y - (inner ℝ e y) • e‖ < inner ℝ e y + α) := by
          dsimp [α, hyperboloidOffset]; linarith
        exact hy (hiff.mp hx)
      · have hx : ¬ (critThreshold D eps A b c ‖x - (inner ℝ e x) • e‖ < inner ℝ e x + α) := by
          dsimp [α, hyperboloidOffset]; linarith
        have hy : critThreshold D eps A b c ‖y - (inner ℝ e y) • e‖ < inner ℝ e y + α := by
          dsimp [α, hyperboloidOffset]; linarith
        exact hx (hiff.mpr hy)
  · intro heq
    exact soundCongruence_le_futureEquivalent
      (homKernel_sound (hyperboloidOffsetProjection D eps A b c e hD heps hA he hgap hact)) () x y heq

/-- **1-D Linear Sufficiency Fails Even Under Readout-Axis Writes Alone:**
Same linear readout `⟪e, x⟫ = ⟪e, y⟫` with distinct squared norms `‖x‖² ≠ ‖y‖²` forces
`¬ FutureEquivalent x y` even when ONLY readout-axis writes `α • e` are allowed. -/
theorem axisOnly_1D_sufficiency_failure {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D)
    (hlin : inner ℝ e x = inner ℝ e y) (hnorm : ‖x‖ ^ 2 ≠ ‖y‖ ^ 2) :
    ¬ FutureEquivalent (axisOnlySystem D eps A b c e) () x y := by
  intro hfe
  have hoff := (axisOnly_futureEquivalent_iff D eps A b c e x y hD heps hA he hgap hact).mp hfe
  unfold hyperboloidOffset at hoff
  rw [hlin] at hoff
  have hct : critThreshold D eps A b c ‖x - (inner ℝ e y) • e‖ =
      critThreshold D eps A b c ‖y - (inner ℝ e y) • e‖ := by linarith
  have hperp : ‖x - (inner ℝ e x) • e‖ = ‖y - (inner ℝ e y) • e‖ := by
    rw [hlin]
    exact critThreshold_inj_nonneg D eps A b c _ _ hD heps hgap hact
      (norm_nonneg _) (norm_nonneg _) hct
  exact hnorm ((dot_perpNorm_eq_iff_dot_normSq_eq e x y he).mp ⟨hlin, hperp⟩).2

private theorem hyperboloidOffset_lift {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E) (he : ‖e‖ = 1) (θ : ℝ) :
    hyperboloidOffset D eps A b c e ((critThreshold D eps A b c 0 - θ) • e) = θ := by
  unfold hyperboloidOffset
  have hdot : inner ℝ e ((critThreshold D eps A b c 0 - θ) • e) = critThreshold D eps A b c 0 - θ := by
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring
  rw [hdot, sub_self, norm_zero]; ring

/-- Realized 1-D nonlinear quotient for readout-axis-only writes. -/
def axisOnlyRealizedQuotient {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    DeterministicRealizedQuotient (axisOnlySystem D eps A b c e) where
  target := hyperboloidOffsetSystem
  projection := hyperboloidOffsetProjection D eps A b c e hD heps hA he hgap hact
  effective := {
    surjective := fun _ (θ : ℝ) =>
      ⟨(critThreshold D eps A b c 0 - θ) • e, hyperboloidOffset_lift D eps A b c e he θ⟩
    descend := fun _ f _ k (θ : ℝ) => f k ((critThreshold D eps A b c 0 - θ) • e)
    descend_comp := fun _ _ h k (x : E) =>
      h k ((critThreshold D eps A b c 0 - hyperboloidOffset D eps A b c e x) • e) x
        (hyperboloidOffset_lift D eps A b c e he (hyperboloidOffset D eps A b c e x))
  }

/-- Instantiation of `crystal_terminal_effective_quotient` on the nonlinear 1-D hyperboloid quotient. -/
theorem axisOnly_crystal_terminal {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    ∃ h : Hom hyperboloidOffsetSystem (crystalSystem (axisOnlySystem D eps A b c e)),
      Hom.comp h (hyperboloidOffsetProjection D eps A b c e hD heps hA he hgap hact) =
        crystalProjection (axisOnlySystem D eps A b c e) ∧
      ∀ h' : Hom hyperboloidOffsetSystem (crystalSystem (axisOnlySystem D eps A b c e)),
        Hom.comp h' (hyperboloidOffsetProjection D eps A b c e hD heps hA he hgap hact) =
          crystalProjection (axisOnlySystem D eps A b c e) →
          h' = h :=
  crystal_terminal_effective_quotient (axisOnlyRealizedQuotient D eps A b c e hD heps hA he hgap hact)

/-- **Exact Nonlinear 1-D Crystal Equivalence (`CrystalState ≃ ℝ`)** for readout-axis-only writes. -/
def axisOnly_crystal_equiv_real {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (D eps A b c : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    CrystalState (axisOnlySystem D eps A b c e) () ≃ ℝ where
  toFun := Quotient.lift (fun (x : E) => hyperboloidOffset D eps A b c e x) (fun x y hfe =>
    (axisOnly_futureEquivalent_iff D eps A b c e x y hD heps hA he hgap hact).mp hfe)
  invFun := fun θ => crystalQuotient (axisOnlySystem D eps A b c e) ()
    ((critThreshold D eps A b c 0 - θ) • e)
  left_inv := fun q => Quotient.inductionOn q fun (x : E) =>
    (crystalQuotient_eq_iff (axisOnlySystem D eps A b c e) ()
      ((critThreshold D eps A b c 0 - hyperboloidOffset D eps A b c e x) • e) x).mpr
      ((axisOnly_futureEquivalent_iff D eps A b c e _ x hD heps hA he hgap hact).mpr
        (hyperboloidOffset_lift D eps A b c e he (hyperboloidOffset D eps A b c e x)))
  right_inv := fun θ => hyperboloidOffset_lift D eps A b c e he θ

end AxisOnlySystem

end

end AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
