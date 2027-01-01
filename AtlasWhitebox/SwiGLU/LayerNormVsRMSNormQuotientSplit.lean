import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import VerificationKernel.Kernel.Decisions.NormalizedRead
import AtlasWhitebox.Descent.MechanicsInhabitant
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
import AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-!
# LayerNorm vs. RMSNorm Dynamical Quotient Split & Geometry-vs-Dynamics Phase Diagram

Cross-pillar fusion uniting:
- `AtlasWhitebox.Descent.NormalizedMechanicsInhabitant` (4-tier crystallization phase diagram),
- `AtlasWhitebox.DecisionContracts.ReadoutConvexity` (`prenorm_strict_region_convex_iff`, `T10` geometry), and
- `VerificationKernel.Kernel.Decisions.NormalizedRead` (`NormalizedProjectionObservation.centering_defect`,
  `idempotent_factor`, `zero_consumer_defect`, `contractive_input_bound`, `NormalizedReadBall.read`).

## Main Theorems (`0 sorry`, pure `NO DATA` general-law extent, 3 standard axioms)

1. **Mean-Centering Operator & `NormalizedProjectionObservation` Bridge:**
   For any unit mean direction `h : E` (`‖h‖ = 1`, e.g., `unitOnes d = (√d)⁻¹ • 1` in
   `EuclideanSpace ℝ (Fin d)`), `centerProj h x = x - ⟪h, x⟫ • h` is idempotent, contractive,
   self-adjoint, annihilates `span{h}`, and instantiates `NormalizedProjectionObservation`'s
   `idempotent_factor`, `centering_defect`, `zero_consumer_defect`, and `contractive_input_bound`.
2. **Dynamical Kernel Separation — LayerNorm vs. RMSNorm (Gupta `2409.12951` exact formalization):**
   - `layerNorm_shift_futureEquivalent`: Under unrestricted additive writes `δ : E`, every constant
     shift `x ↦ x + α • h` lies inside LayerNorm's `FutureEquivalent` kernel across ALL parameter
     regimes (`layerNorm_not_futureSeparated`).
   - `layerNorm_crystal_terminal` & `layerNorm_active_futureEquivalent_iff` &
     `layerNorm_active_crystal_equiv_orth`: In the active biased regime `0 < |c - b| < A * √D`
     with centered unit readout `e ⊥ h`, LayerNorm's exact future-equivalence is
     `FutureEquivalent x y ↔ centerProj h x = centerProj h y ↔ ∃ α, y = x + α • h`, instantiating
     `crystal_terminal_effective_quotient` onto `CenteredSubspace h = (span{h})ᗮ` and yielding
     `CrystalState (layerNormSystem ...) () ≃ CenteredSubspace h`.
   - `layerNorm_vs_rmsNorm_shift_split` & `layerNorm_vs_rmsNorm_futureSeparated_dichotomy`:
     In the active regime, every nonzero `α • h` shift is `FutureEquivalent` under LayerNorm yet
     separated in 1 step under RMSNorm (`FutureSeparated`), even when `e ⊥ h` gives identical
     linear readout `⟪e, x⟫ = ⟪e, x + α • h⟫`.
   - `euclidean_layerNorm_vs_rmsNorm_dimension_split`: On `EuclideanSpace ℝ (Fin d)` (`d ≥ 2`,
     `h = unitOnes d`), LayerNorm crystallizes to exact dimension `d - 1` while RMSNorm is
     full `d`-D rigid (`finrank (CenteredSubspace h) = d - 1 < d = finrank E`).
3. **Geometry-vs-Dynamics 5-Zone Phase Diagram (`#193 × #194` Fusion):**
   For the zero-threshold strict winner region `Ω(b) = {x : E | 0 < read D eps A b e x}` and
   full-write RMSNorm system `normalizedReadSystem D eps A b 0 e`:
   - **Zone 1 (`b ≤ -A√D`):** `Ω(b) = ∅`, **convex** + **0-D** (`CrystalState ≃ Unit`).
   - **Zone 2 (`-A√D < b < 0`) — `zone2_convex_yet_full_space_rigid` (Convexity Does NOT Imply
     Crystallizability!):** `Ω(b)` is **convex**, YET the system is **full `E` (`d`-D) rigid**
     (`FutureSeparated`, `CrystalState ≃ E`, failing both 1-D linear and 2-D slice sufficiency!).
   - **Zone 3 (`b = 0`):** `Ω(0)` is **convex** + **1-D linear crystallizable** (`CrystalState ≃ ℝ`).
   - **Zone 4 (`0 < b < A√D`):** `Ω(b)` is **non-convex** + **full `E` (`d`-D) rigid**.
   - **Zone 5 (`A√D ≤ b`):** `Ω(b) = Set.univ`, **convex** + **0-D** (`CrystalState ≃ Unit`).
   - **`geometry_vs_dynamics_nonsaturated_trichotomy`:** Inside the non-saturated band
     `|b| < A√D` (`dim E ≥ 2`), `Convex ℝ Ω(b) ↔ b ≤ 0`, `FutureSeparated ↔ b ≠ 0`, and
     `(Convex ℝ Ω(b) ∧ FutureSeparated) ↔ b < 0`.
   - **`layerNorm_strict_region_convex_iff` & `layerNorm_convex_yet_codim1_rigid`:** The exact
     analogous convexity-vs-codim-1-rigidity dichotomy for LayerNorm in `dim E ≥ 3`.
-/

namespace AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Descent.MechanicsInhabitant
open AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

noncomputable section

/-! ## Section 1: Mean-Centering Projection & `NormalizedProjectionObservation` Bridge -/

section CenteringAlgebra

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Linear mean functional `m(v) = ⟪h, v⟫` along a unit mean direction `h`. -/
def meanLinear (h : E) : E →ₗ[ℝ] ℝ where
  toFun v := inner ℝ h v
  map_add' x y := inner_add_right h x y
  map_smul' r x := by simp [real_inner_smul_right]

/-- Orthogonal centering projection `C_h(v) = v - ⟪h, v⟫ • h` off the mean direction `h`. -/
def centerProj (h : E) : E →ₗ[ℝ] E where
  toFun v := v - (inner ℝ h v) • h
  map_add' x y := by
    rw [inner_add_right, add_smul]
    abel
  map_smul' r x := by
    simp only [RingHom.id_apply, real_inner_smul_right, smul_sub, mul_smul]

@[simp] theorem centerProj_apply (h v : E) :
    centerProj h v = v - (inner ℝ h v) • h := rfl

theorem centerProj_inner_self_zero (h v : E) (hh : ‖h‖ = 1) :
    inner ℝ h (centerProj h v) = 0 :=
  (NormalizedReadBall.chart h v hh).1

theorem centerProj_add_mean_eq (h v : E) :
    (inner ℝ h v) • h + centerProj h v = v := by
  simp only [centerProj_apply]
  abel

theorem centerProj_self (h : E) (hh : ‖h‖ = 1) :
    centerProj h h = 0 := by
  simp only [centerProj_apply, real_inner_self_eq_norm_sq, hh, one_pow, one_smul, sub_self]

theorem centerProj_smul_self (h : E) (hh : ‖h‖ = 1) (α : ℝ) :
    centerProj h (α • h) = 0 := by
  rw [map_smul, centerProj_self h hh, smul_zero]

theorem centerProj_add_smul_self (h x : E) (hh : ‖h‖ = 1) (α : ℝ) :
    centerProj h (x + α • h) = centerProj h x := by
  rw [map_add, centerProj_smul_self h hh α, add_zero]

theorem centerProj_eq_self_of_inner_zero (h v : E) (hv : inner ℝ h v = 0) :
    centerProj h v = v := by
  simp [centerProj_apply, hv]

/-- `centerProj h` is idempotent (`C_h ∘ C_h = C_h`) whenever `‖h‖ = 1`. -/
theorem centerProj_idempotent (h : E) (hh : ‖h‖ = 1) :
    (centerProj h).comp (centerProj h) = centerProj h := by
  ext v
  simp only [LinearMap.comp_apply]
  exact centerProj_eq_self_of_inner_zero h (centerProj h v) (centerProj_inner_self_zero h v hh)

/-- Kernel characterization: `centerProj h v = 0 ↔ ∃ α, v = α • h`. -/
theorem centerProj_eq_zero_iff (h v : E) (hh : ‖h‖ = 1) :
    centerProj h v = 0 ↔ ∃ α : ℝ, v = α • h := by
  constructor
  · intro hv
    refine ⟨inner ℝ h v, ?_⟩
    exact (sub_eq_zero.mp hv)
  · rintro ⟨α, rfl⟩
    exact centerProj_smul_self h hh α

/-- Equality of centered projections characterizes shifts along `span{h}`. -/
theorem centerProj_eq_iff_exists_shift (h x y : E) (hh : ‖h‖ = 1) :
    centerProj h x = centerProj h y ↔ ∃ α : ℝ, y = x + α • h := by
  constructor
  · intro hxy
    have hsub : centerProj h (y - x) = 0 := by
      rw [map_sub, hxy, sub_self]
    rcases (centerProj_eq_zero_iff h (y - x) hh).mp hsub with ⟨α, hα⟩
    exact ⟨α, eq_add_of_sub_eq' hα⟩
  · rintro ⟨α, rfl⟩
    exact (centerProj_add_smul_self h x hh α).symm

/-- Pythagorean decomposition `‖v‖² = ⟪h, v⟫² + ‖centerProj h v‖²`. -/
theorem norm_sq_eq_mean_sq_add_centerProj_sq (h v : E) (hh : ‖h‖ = 1) :
    ‖v‖ ^ 2 = (inner ℝ h v) ^ 2 + ‖centerProj h v‖ ^ 2 := by
  conv_lhs => rw [← centerProj_add_mean_eq h v]
  exact NormalizedReadSlice.orthogonal_sq h (centerProj h v) (inner ℝ h v) hh
    (centerProj_inner_self_zero h v hh)

/-- `centerProj h` is contractive: `‖centerProj h v‖ ≤ ‖v‖`. -/
theorem centerProj_norm_le (h v : E) (hh : ‖h‖ = 1) :
    ‖centerProj h v‖ ≤ ‖v‖ := by
  have hsq := norm_sq_eq_mean_sq_add_centerProj_sq h v hh
  have hle : ‖centerProj h v‖ ^ 2 ≤ ‖v‖ ^ 2 := by nlinarith [sq_nonneg (inner ℝ h v)]
  nlinarith [norm_nonneg v, norm_nonneg (centerProj h v), sq_nonneg (‖v‖ - ‖centerProj h v‖)]

/-- Direct bridge to `NormalizedProjectionObservation.idempotent_factor`. -/
theorem layerNorm_idempotent_factor {F : Type*} [AddCommGroup F] [Module ℝ F]
    (h : E) (hh : ‖h‖ = 1) (Z : E →ₗ[ℝ] E) (A : E →ₗ[ℝ] F) :
    (A.comp (LinearMap.id - Z)).comp (centerProj h) =
      (A.comp (centerProj h - Z)).comp (centerProj h) :=
  NormalizedProjectionObservation.idempotent_factor (centerProj h) Z A
    (centerProj_idempotent h hh)

/-- Direct bridge to `NormalizedProjectionObservation.centering_defect`. -/
theorem layerNorm_centering_defect {F : Type*} [AddCommGroup F] [Module ℝ F]
    (A : E →ₗ[ℝ] F) (r : E →ₗ[ℝ] ℝ) (h z v : E) :
    A (centerProj h v - r (centerProj h v) • z) - A (centerProj h v - r v • z) =
      (inner ℝ h v * r h) • A z :=
  NormalizedProjectionObservation.centering_defect A (meanLinear h) r h z v

/-- Direct bridge to `NormalizedProjectionObservation.zero_consumer_defect`. -/
theorem layerNorm_zero_consumer_defect {F : Type*} [AddCommGroup F] [Module ℝ F]
    (A : E →ₗ[ℝ] F) (r : E →ₗ[ℝ] ℝ) (h z v : E) (g : F →ₗ[ℝ] ℝ) (hg : g (A z) = 0) :
    g (A (centerProj h v - r (centerProj h v) • z)) =
      g (A (centerProj h v - r v • z)) :=
  NormalizedProjectionObservation.zero_consumer_defect A (meanLinear h) r h z v g hg

/-- Direct bridge to `NormalizedProjectionObservation.contractive_input_bound`. -/
theorem layerNorm_contractive_input_bound {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (h : E) (hh : ‖h‖ = 1) (K : E →ₗ[ℝ] F) (bound : ℝ) (hb : 0 ≤ bound)
    (hk : ∀ v, ‖K v‖ ≤ bound * ‖v‖) :
    ∀ v, ‖K (centerProj h v)‖ ≤ bound * ‖v‖ :=
  NormalizedProjectionObservation.contractive_input_bound (centerProj h) K bound hb
    (fun v => centerProj_norm_le h v hh) hk

/-- The centered hyperplane `h⊥ = (span{h})ᗮ` inside `E`. -/
abbrev CenteredSubspace (h : E) : Submodule ℝ E :=
  (Submodule.span ℝ ({h} : Set E))ᗮ

theorem mem_centeredSubspace_iff (h v : E) :
    v ∈ CenteredSubspace h ↔ inner ℝ h v = 0 := by
  rw [Submodule.mem_orthogonal]
  constructor
  · intro hv
    exact hv h (Submodule.subset_span (Set.mem_singleton h))
  · intro hv u hu
    rcases Submodule.mem_span_singleton.mp hu with ⟨r, rfl⟩
    rw [real_inner_smul_left, hv, mul_zero]

theorem centerProj_mem_centeredSubspace (h v : E) (hh : ‖h‖ = 1) :
    centerProj h v ∈ CenteredSubspace h :=
  (mem_centeredSubspace_iff h (centerProj h v)).mpr (centerProj_inner_self_zero h v hh)

/-- Orthogonal projection `E →ₗ[ℝ] CenteredSubspace h`. -/
def centerProjToSubspace (h : E) (hh : ‖h‖ = 1) : E →ₗ[ℝ] CenteredSubspace h where
  toFun v := ⟨centerProj h v, centerProj_mem_centeredSubspace h v hh⟩
  map_add' x y := Subtype.ext (map_add (centerProj h) x y)
  map_smul' r x := Subtype.ext (map_smul (centerProj h) r x)

end CenteringAlgebra

/-! ## Section 2: LayerNorm vs. RMSNorm Dynamical Kernel Separation -/

section LayerNormVsRMSNorm

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exact mean-centered LayerNorm normalized read:
`b + A * ⟪e, centerProj h x⟫ / √(eps + ‖centerProj h x‖² / D)`. -/
def layerNormRead (D eps A b : ℝ) (h e x : E) : ℝ :=
  NormalizedReadBall.read D eps A b e (centerProj h x)

open Classical in
/-- Mean-centered LayerNorm residual-stream deterministic system under unrestricted additive
writes `x ↦ x + δ` (`δ : E`). -/
def layerNormSystem (D eps A b c : ℝ) (h e : E) :
    DeterministicSystem (residualDoctrine E) (allWritesRoster E) (signObservation E) where
  State := fun _ => E
  observe := fun _ x => decide (c < layerNormRead D eps A b h e x)
  evaluate := fun {_} a x =>
    let δ : E := a.1
    OutcomeDoctrine.Outcome.live () () (x + δ)

open Classical in
/-- The realized `(d - 1)`-D quotient system carried by `CenteredSubspace h = (span{h})ᗮ`. -/
def centeredTargetSystem (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    DeterministicSystem (residualDoctrine E) (allWritesRoster E) (signObservation E) where
  State := fun _ => CenteredSubspace h
  observe := fun _ y => decide (c < NormalizedReadBall.read D eps A b e (y : E))
  evaluate := fun {_} a y =>
    let δ : E := a.1
    OutcomeDoctrine.Outcome.live () () (y + centerProjToSubspace h hh δ)

/-- System morphism projecting `layerNormSystem` onto `centeredTargetSystem` via `centerProj`. -/
def layerNormCenterProjection (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    Hom (layerNormSystem D eps A b c h e) (centeredTargetSystem D eps A b c h e hh) where
  toState := fun _ x => centerProjToSubspace h hh x
  observe_naturality := fun _ _ => rfl
  evaluate_naturality := by
    intro k a x
    let x' : E := x
    let δ : E := a.1
    change OutcomeDoctrine.Outcome.live (D := residualDoctrine E)
        (X := (centeredTargetSystem D eps A b c h e hh).State) (a := a.1) () ()
        (centerProjToSubspace h hh (x' + δ)) =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine E)
        (X := (centeredTargetSystem D eps A b c h e hh).State) (a := a.1) () ()
        (centerProjToSubspace h hh x' + centerProjToSubspace h hh δ)
    rw [map_add]

/-- The centering projection onto `CenteredSubspace h` is an `EffectiveQuotientMap`. -/
def layerNormEffectiveQuotient (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    EffectiveQuotientMap (layerNormSystem D eps A b c h e).State
      (centeredTargetSystem D eps A b c h e hh).State
      (layerNormCenterProjection D eps A b c h e hh).toState where
  surjective := fun _ (y : CenteredSubspace h) =>
    ⟨(y : E), Subtype.ext (centerProj_eq_self_of_inner_zero h (y : E)
      ((mem_centeredSubspace_iff h (y : E)).mp y.2))⟩
  descend := fun _ f _ k (y : CenteredSubspace h) => f k (y : E)
  descend_comp := fun _ _ hrel k (x : E) =>
    hrel k (centerProj h x) x (Subtype.ext (by
      change centerProj h (centerProj h x) = centerProj h x
      exact centerProj_eq_self_of_inner_zero h (centerProj h x)
        (centerProj_inner_self_zero h x hh)))

/-- `CenteredSubspace h` as a `DeterministicRealizedQuotient` of `layerNormSystem`. -/
def layerNormRealizedQuotient (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    DeterministicRealizedQuotient (layerNormSystem D eps A b c h e) where
  target := centeredTargetSystem D eps A b c h e hh
  projection := layerNormCenterProjection D eps A b c h e hh
  effective := layerNormEffectiveQuotient D eps A b c h e hh

/-- **Instantiation of `crystal_terminal_effective_quotient` on the centered LayerNorm quotient.** -/
theorem layerNorm_crystal_terminal (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    ∃ f : Hom (centeredTargetSystem D eps A b c h e hh)
        (crystalSystem (layerNormSystem D eps A b c h e)),
      Hom.comp f (layerNormCenterProjection D eps A b c h e hh) =
        crystalProjection (layerNormSystem D eps A b c h e) ∧
      ∀ f' : Hom (centeredTargetSystem D eps A b c h e hh)
          (crystalSystem (layerNormSystem D eps A b c h e)),
        Hom.comp f' (layerNormCenterProjection D eps A b c h e hh) =
          crystalProjection (layerNormSystem D eps A b c h e) →
          f' = f :=
  crystal_terminal_effective_quotient (layerNormRealizedQuotient D eps A b c h e hh)

/-- **Universal LayerNorm Kernel Inclusion (all parameter regimes):**
Any two states with identical centered projection are `FutureEquivalent` under LayerNorm. -/
theorem layerNorm_futureEquivalent_of_centerProj_eq (D eps A b c : ℝ) (h e x y : E)
    (hh : ‖h‖ = 1) (hxy : centerProj h x = centerProj h y) :
    FutureEquivalent (layerNormSystem D eps A b c h e) () x y :=
  realizedQuotient_kernel_le_future (layerNormRealizedQuotient D eps A b c h e hh) () x y
    (Subtype.ext hxy)

/-- **LayerNorm `span{h}` Kernel Survival (all parameter regimes):**
Under unrestricted additive writes `δ : E`, shifting any residual state `x` by any multiple
`α • h` of the mean direction preserves complete future equivalence under LayerNorm. -/
theorem layerNorm_shift_futureEquivalent (D eps A b c α : ℝ) (h e x : E) (hh : ‖h‖ = 1) :
    FutureEquivalent (layerNormSystem D eps A b c h e) () x (x + α • h) :=
  layerNorm_futureEquivalent_of_centerProj_eq D eps A b c h e x (x + α • h) hh
    (centerProj_add_smul_self h x hh α).symm

/-- LayerNorm is NEVER `FutureSeparated` on any space with a unit mean direction `h`. -/
theorem layerNorm_not_futureSeparated (D eps A b c : ℝ) (h e : E) (hh : ‖h‖ = 1) :
    ¬ FutureSeparated (layerNormSystem D eps A b c h e) := by
  intro hsep
  have hfe : FutureEquivalent (layerNormSystem D eps A b c h e) () (0 : E) ((0 : E) + (1 : ℝ) • h) :=
    layerNorm_shift_futureEquivalent D eps A b c 1 h e 0 hh
  have heq : (0 : E) = (0 : E) + (1 : ℝ) • h := hsep () (0 : E) ((0 : E) + (1 : ℝ) • h) hfe
  have hh0 : h = 0 := by simpa using heq.symm
  rw [hh0, norm_zero] at hh
  norm_num at hh

/-- **Exact Active LayerNorm Crystallization Theorem (`↔`):**
In the active biased regime `0 < |c - b| < A * √D` with a centered unit readout (`‖h‖ = 1`,
`‖e‖ = 1`, `⟪h, e⟫ = 0`), two states are `FutureEquivalent` under unrestricted additive writes
in `layerNormSystem` **if and only if** `centerProj h x = centerProj h y`. -/
theorem layerNorm_active_futureEquivalent_iff (D eps A b c : ℝ) (h e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (layerNormSystem D eps A b c h e) () x y ↔
      centerProj h x = centerProj h y := by
  constructor
  · intro hfe
    by_contra hne
    let eH : CenteredSubspace h := ⟨e, (mem_centeredSubspace_iff h e).mpr hhe⟩
    let xH : CenteredSubspace h := centerProjToSubspace h hh x
    let yH : CenteredSubspace h := centerProjToSubspace h hh y
    have heH : ‖eH‖ = 1 := by simpa [eH] using he
    have hxy_ne : xH ≠ yH := fun heq => hne (congrArg Subtype.val heq)
    rcases active_fullWrite_exists_separating_write D eps A b c eH xH yH
        hD heps hA heH hgap hact hxy_ne with ⟨δH, hδH⟩
    have h1 := (hfe 1).2 ⟨(δH : E), trivial⟩
    cases h1 with
    | live _ _ hrel =>
      have hobs := hrel ()
      have hcenter_x : centerProj h (x + (δH : E)) = ((xH + δH : CenteredSubspace h) : E) := by
        rw [map_add, centerProj_eq_self_of_inner_zero h (δH : E)
          ((mem_centeredSubspace_iff h (δH : E)).mp δH.2)]
        rfl
      have hcenter_y : centerProj h (y + (δH : E)) = ((yH + δH : CenteredSubspace h) : E) := by
        rw [map_add, centerProj_eq_self_of_inner_zero h (δH : E)
          ((mem_centeredSubspace_iff h (δH : E)).mp δH.2)]
        rfl
      have hread_eq : ∀ z : CenteredSubspace h,
          NormalizedReadBall.read D eps A b e (z : E) =
            NormalizedReadBall.read D eps A b eH z := fun _ => rfl
      apply hδH
      simpa only [layerNormSystem, layerNormRead, normalizedReadSystem, signObservation,
        hcenter_x, hcenter_y, hread_eq] using hobs
  · exact layerNorm_futureEquivalent_of_centerProj_eq D eps A b c h e x y hh

/-- Equivalent span-shift characterization of active LayerNorm `FutureEquivalent`. -/
theorem layerNorm_active_futureEquivalent_iff_span_shift (D eps A b c : ℝ) (h e x y : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    FutureEquivalent (layerNormSystem D eps A b c h e) () x y ↔
      ∃ α : ℝ, y = x + α • h :=
  (layerNorm_active_futureEquivalent_iff D eps A b c h e x y hD heps hA hh he hhe hgap hact).trans
    (centerProj_eq_iff_exists_shift h x y hh)

/-- **Exact Active LayerNorm Crystal Equivalence (`CrystalState ≃ (span{h})ᗮ`):**
In the active biased regime, LayerNorm's crystallized state space is canonically bijective to
the codimension-1 centered hyperplane `CenteredSubspace h`. -/
def layerNorm_active_crystal_equiv_orth (D eps A b c : ℝ) (h e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    CrystalState (layerNormSystem D eps A b c h e) () ≃ CenteredSubspace h where
  toFun := Quotient.lift (fun (x : E) => centerProjToSubspace h hh x) (fun x y hfe =>
    Subtype.ext ((layerNorm_active_futureEquivalent_iff D eps A b c h e x y
      hD heps hA hh he hhe hgap hact).mp hfe))
  invFun := fun y => crystalQuotient (layerNormSystem D eps A b c h e) () (y : E)
  left_inv := fun q => Quotient.inductionOn q fun (x : E) =>
    (crystalQuotient_eq_iff (layerNormSystem D eps A b c h e) () (centerProj h x) x).mpr
      ((layerNorm_active_futureEquivalent_iff D eps A b c h e (centerProj h x) x
        hD heps hA hh he hhe hgap hact).mpr
        (centerProj_eq_self_of_inner_zero h (centerProj h x)
          (centerProj_inner_self_zero h x hh)))
  right_inv := fun y => Subtype.ext (by
    change centerProj h (y : E) = (y : E)
    exact centerProj_eq_self_of_inner_zero h (y : E) ((mem_centeredSubspace_iff h (y : E)).mp y.2))

/-- **Dynamical Kernel Separation — LayerNorm vs. RMSNorm (Gupta `2409.12951` exact form):**
In the active biased regime `0 < |c - b| < A * √D`, EVERY nonzero mean shift `α • h` (`α ≠ 0`)
is invisible to LayerNorm's complete future (`FutureEquivalent`) yet separated in 1 step by
RMSNorm (`¬ FutureEquivalent`). -/
theorem layerNorm_vs_rmsNorm_shift_split (D eps A b c α : ℝ) (h e x : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) (hα : α ≠ 0) :
    FutureEquivalent (layerNormSystem D eps A b c h e) () x (x + α • h) ∧
      ¬ FutureEquivalent (normalizedReadSystem D eps A b c e) () x (x + α • h) := by
  refine ⟨layerNorm_shift_futureEquivalent D eps A b c α h e x hh, ?_⟩
  intro hfe
  have heq := (active_fullWrite_futureEquivalent_iff D eps A b c e x (x + α • h)
    hD heps hA he hgap hact).mp hfe
  have hzero : α • h = 0 := by
    have := congrArg (fun z => z - x) heq
    simpa using this.symm
  rcases smul_eq_zero.mp hzero with hα0 | hh0
  · exact hα hα0
  · rw [hh0, norm_zero] at hh
    norm_num at hh

/-- When `e ⊥ h`, the shift `x ↦ x + α • h` preserves linear readout `⟪e, ·⟫`, preserves
LayerNorm future equivalence, AND breaks RMSNorm future equivalence in 1 step. -/
theorem layerNorm_vs_rmsNorm_shift_split_same_linear (D eps A b c α : ℝ) (h e x : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) (hα : α ≠ 0) :
    inner ℝ e x = inner ℝ e (x + α • h) ∧
      FutureEquivalent (layerNormSystem D eps A b c h e) () x (x + α • h) ∧
      ¬ FutureEquivalent (normalizedReadSystem D eps A b c e) () x (x + α • h) := by
  have hlin : inner ℝ e x = inner ℝ e (x + α • h) := by
    rw [inner_add_right, real_inner_smul_right, real_inner_comm h e, hhe, mul_zero, add_zero]
  exact ⟨hlin, layerNorm_vs_rmsNorm_shift_split D eps A b c α h e x hD heps hA hh he hgap hact hα⟩

/-- **Future-Separation Dichotomy:** In the active biased regime, LayerNorm is NEVER
`FutureSeparated` while RMSNorm is ALWAYS `FutureSeparated`. -/
theorem layerNorm_vs_rmsNorm_futureSeparated_dichotomy (D eps A b c : ℝ) (h e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    ¬ FutureSeparated (layerNormSystem D eps A b c h e) ∧
      FutureSeparated (normalizedReadSystem D eps A b c e) :=
  ⟨layerNorm_not_futureSeparated D eps A b c h e hh,
    active_fullWrite_futureSeparated D eps A b c e hD heps hA he hgap hact⟩

end LayerNormVsRMSNorm

/-! ## Section 3: Concrete `EuclideanSpace ℝ (Fin d)` Dimension Separation (`d - 1` vs `d`) -/

section EuclideanDimensionSplit

open scoped BigOperators

/-- Unit uniform vector `1 / √d` in `EuclideanSpace ℝ (Fin d)` (the literal LayerNorm mean axis). -/
def unitOnes (d : ℕ) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun _ : Fin d => (Real.sqrt (d : ℝ))⁻¹)

theorem unitOnes_norm {d : ℕ} (hd : 1 ≤ d) : ‖unitOnes d‖ = 1 := by
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hsq : ‖unitOnes d‖ ^ 2 = 1 := by
    rw [EuclideanSpace.norm_sq_eq]
    simp only [unitOnes, Real.norm_eq_abs, sq_abs, inv_pow, Real.sq_sqrt (le_of_lt hd_pos),
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ (ne_of_gt hd_pos)
  nlinarith [norm_nonneg (unitOnes d), sq_nonneg (‖unitOnes d‖ - 1)]

/-- `centerProj (unitOnes d) x` subtracts the exact arithmetic coordinate mean `(∑ i, x i) / d`. -/
theorem centerProj_unitOnes_apply {d : ℕ} (hd : 1 ≤ d) (x : EuclideanSpace ℝ (Fin d)) (i : Fin d) :
    (centerProj (unitOnes d) x) i = x i - (∑ j : Fin d, x j) / (d : ℝ) := by
  have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hinner : inner ℝ (unitOnes d) x = (∑ j : Fin d, x j) * (Real.sqrt (d : ℝ))⁻¹ := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial, dotProduct, unitOnes, Finset.sum_mul]
  change x i - inner ℝ (unitOnes d) x * (Real.sqrt (d : ℝ))⁻¹ = _
  rw [hinner, mul_assoc, ← mul_inv, Real.mul_self_sqrt (le_of_lt hd_pos), div_eq_mul_inv]

/-- Exact codimension-1 rank identity: for any unit vector `h` in `EuclideanSpace ℝ (Fin d)`,
`finrank (CenteredSubspace h) = d - 1` while `finrank (EuclideanSpace ℝ (Fin d)) = d`. -/
theorem finrank_centeredSubspace {d : ℕ} (h : EuclideanSpace ℝ (Fin d)) (hh : ‖h‖ = 1) :
    Module.finrank ℝ (CenteredSubspace h) = d - 1 ∧
      Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := by
  have hdimE : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := by
    simp [finrank_euclideanSpace]
  have hh_ne : h ≠ 0 := by
    intro h0; rw [h0, norm_zero] at hh; norm_num at hh
  have hspan : Module.finrank ℝ (Submodule.span ℝ ({h} : Set (EuclideanSpace ℝ (Fin d)))) = 1 :=
    finrank_span_singleton hh_ne
  have hsum := Submodule.finrank_add_finrank_orthogonal
    (Submodule.span ℝ ({h} : Set (EuclideanSpace ℝ (Fin d))))
  rw [hspan, hdimE] at hsum
  change 1 + Module.finrank ℝ (CenteredSubspace h) = d at hsum
  exact ⟨by omega, hdimE⟩

/-- **Strict Dimension Separation Theorem (`d - 1` vs `d` on `EuclideanSpace ℝ (Fin d)`):**
For any `d ≥ 2` and any centered unit readout `e ⊥ unitOnes d` in the active biased regime,
LayerNorm crystallizes to the `(d - 1)`-dimensional hyperplane `(span{1})ᗮ` while RMSNorm
crystallizes to the full `d`-dimensional residual space `EuclideanSpace ℝ (Fin d)`. -/
theorem euclidean_layerNorm_vs_rmsNorm_dimension_split {d : ℕ} (hd : 2 ≤ d)
    (D eps A b c : ℝ) (e : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hhe : inner ℝ (unitOnes d) e = 0)
    (hgap : 0 < |c - b|) (hact : |c - b| < A * Real.sqrt D) :
    Nonempty (CrystalState (layerNormSystem D eps A b c (unitOnes d) e) () ≃
        CenteredSubspace (unitOnes d)) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A b c e) () ≃
        EuclideanSpace ℝ (Fin d)) ∧
      Module.finrank ℝ (CenteredSubspace (unitOnes d)) = d - 1 ∧
      Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d ∧
      Module.finrank ℝ (CenteredSubspace (unitOnes d)) <
        Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) := by
  have hh : ‖unitOnes d‖ = 1 := unitOnes_norm (by omega)
  obtain ⟨hdimLN, hdimRMS⟩ := finrank_centeredSubspace (unitOnes d) hh
  refine ⟨⟨layerNorm_active_crystal_equiv_orth D eps A b c (unitOnes d) e
      hD heps hA hh he hhe hgap hact⟩,
    ⟨active_fullWrite_crystal_equiv_state D eps A b c e hD heps hA he hgap hact⟩,
    hdimLN, hdimRMS, by omega⟩

end EuclideanDimensionSplit

/-! ## Section 4: Geometry-vs-Dynamics 5-Zone Phase Diagram (`#193 × #194` Fusion) -/

section GeometryVsDynamics

variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Pre-norm strict winner decision set `{x : E | 0 < read D eps A b e x}` (`c = 0`). -/
def strictWinnerRegion (D eps A b : ℝ) (e : E) : Set E :=
  {x : E | 0 < NormalizedReadBall.read D eps A b e x}

/-- **Zone 1 (`b ≤ -A * √D`):** Empty winner region (convex) + 0-D saturated crystal (`≃ Unit`). -/
theorem zone1_saturated_low (D eps A b : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb : b ≤ -(A * Real.sqrt D)) :
    strictWinnerRegion D eps A b e = ∅ ∧
      Convex ℝ (strictWinnerRegion D eps A b e) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A b 0 e) () ≃ Unit) := by
  have hempty : strictWinnerRegion D eps A b e = ∅ := by
    ext x
    simp only [strictWinnerRegion, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_lt]
    have hbd := (abs_lt.mp (abs_read_sub_bias_lt D eps A b e x hD heps hA he)).2
    linarith
  have hsat : A * Real.sqrt D ≤ |(0 : ℝ) - b| := by
    rw [zero_sub, abs_neg, abs_of_neg (by
      have : 0 < A * Real.sqrt D := mul_pos hA (Real.sqrt_pos.mpr hD)
      linarith)]
    linarith
  exact ⟨hempty, by rw [hempty]; exact convex_empty,
    ⟨saturated_crystal_equiv_unit D eps A b 0 e hD heps hA he hsat⟩⟩

/-- **Zone 2 (`-A * √D < b < 0`) — The Convexity-Does-Not-Imply-Crystallizability Theorem:**
For EVERY negative active bias `-A * √D < b < 0`, the strict winner set `{x | 0 < read x}` is
**convex** (`ReadoutConvexity.prenorm_strict_region_convex_of_nonpos_bias`), YET under full
additive writes the RMSNorm system is **completely `FutureSeparated`** with full-space crystal
`CrystalState ≃ E` (no 1-D or 2-D compression survives!). -/
theorem zone2_convex_yet_full_space_rigid (D eps A b : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    Convex ℝ (strictWinnerRegion D eps A b e) ∧
      FutureSeparated (normalizedReadSystem D eps A b 0 e) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A b 0 e) () ≃ E) := by
  have hgap : 0 < |(0 : ℝ) - b| := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]
    linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]
    linarith
  exact ⟨prenorm_strict_region_convex_of_nonpos_bias hD heps (le_of_lt hb_hi),
    active_fullWrite_futureSeparated D eps A b 0 e hD heps hA he hgap hact,
    ⟨active_fullWrite_crystal_equiv_state D eps A b 0 e hD heps hA he hgap hact⟩⟩

/-- Concrete 1-D & 2-D failure witnesses inside the convex Zone 2 (`-A * √D < b < 0`, `e ⊥ u`). -/
theorem zone2_convex_yet_1D_and_2D_fail (D eps A b : ℝ) (e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    Convex ℝ (strictWinnerRegion D eps A b e) ∧
      (inner ℝ e (0 : E) = inner ℝ e u ∧
        ¬ FutureEquivalent (normalizedReadSystem D eps A b 0 e) () (0 : E) u) ∧
      (inner ℝ e u = inner ℝ e (-u) ∧ ‖u‖ ^ 2 = ‖-u‖ ^ 2 ∧
        ¬ FutureEquivalent (normalizedReadSystem D eps A b 0 e) () u (-u)) := by
  have hgap : 0 < |(0 : ℝ) - b| := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hu_ne : u ≠ 0 := by intro h0; rw [h0, norm_zero] at hu; norm_num at hu
  refine ⟨prenorm_strict_region_convex_of_nonpos_bias hD heps (le_of_lt hb_hi),
    ⟨by rw [inner_zero_right, heu],
      active_fullWrite_1D_sufficiency_failure D eps A b 0 e 0 u hD heps hA he hgap hact
        (by rw [norm_zero, hu]; norm_num)⟩,
    active_fullWrite_2D_antipodal_break D eps A b 0 e u hD heps hA he hgap hact heu hu_ne⟩

/-- **Zone 3 (`b = 0`):** Open half-space (convex) + exact 1-D linear crystal (`CrystalState ≃ ℝ`). -/
theorem zone3_unbiased_convex_and_1D (D eps A : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    Convex ℝ (strictWinnerRegion D eps A 0 e) ∧
      (∀ x y : E, FutureEquivalent (normalizedReadSystem D eps A 0 0 e) () x y ↔
        inner ℝ e x = inner ℝ e y) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A 0 0 e) () ≃ ℝ) :=
  ⟨prenorm_strict_region_convex_of_nonpos_bias hD heps le_rfl,
    fun x y => unbiased_futureEquivalent_iff D eps A 0 e x y hD heps hA,
    ⟨unbiased_crystal_equiv_real D eps A 0 e hD heps hA he⟩⟩

/-- **Zone 4 (`0 < b < A * √D`):** Non-convex winner set + full-space `d`-D dynamical rigidity. -/
theorem zone4_nonconvex_and_full_space_rigid (D eps A b : ℝ) (e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hb_lo : 0 < b) (hb_hi : b < A * Real.sqrt D) :
    ¬ Convex ℝ (strictWinnerRegion D eps A b e) ∧
      FutureSeparated (normalizedReadSystem D eps A b 0 e) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A b 0 e) () ≃ E) := by
  have hnonconv : ¬ Convex ℝ (strictWinnerRegion D eps A b e) := by
    intro hconv
    have hiff := (prenorm_strict_region_convex_iff hD heps hA he hu heu).mp hconv
    rcases hiff with hle | hge <;> linarith
  have hgap : 0 < |(0 : ℝ) - b| := by
    rw [zero_sub, abs_neg, abs_of_pos hb_lo]; exact hb_lo
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by
    rw [zero_sub, abs_neg, abs_of_pos hb_lo]; exact hb_hi
  exact ⟨hnonconv,
    active_fullWrite_futureSeparated D eps A b 0 e hD heps hA he hgap hact,
    ⟨active_fullWrite_crystal_equiv_state D eps A b 0 e hD heps hA he hgap hact⟩⟩

/-- **Zone 5 (`A * √D ≤ b`):** Universal winner region (convex) + 0-D saturated crystal (`≃ Unit`). -/
theorem zone5_saturated_high (D eps A b : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb : A * Real.sqrt D ≤ b) :
    strictWinnerRegion D eps A b e = Set.univ ∧
      Convex ℝ (strictWinnerRegion D eps A b e) ∧
      Nonempty (CrystalState (normalizedReadSystem D eps A b 0 e) () ≃ Unit) := by
  have huniv : strictWinnerRegion D eps A b e = Set.univ := by
    ext x
    simp only [strictWinnerRegion, Set.mem_setOf_eq, Set.mem_univ, iff_true]
    exact prenorm_strict_region_univ_of_large_bias hD heps hA he hb x
  have hsat : A * Real.sqrt D ≤ |(0 : ℝ) - b| := by
    have hb_pos : 0 < b := lt_of_lt_of_le (mul_pos hA (Real.sqrt_pos.mpr hD)) hb
    rw [zero_sub, abs_neg, abs_of_pos hb_pos]
    exact hb
  exact ⟨huniv, by rw [huniv]; exact convex_univ,
    ⟨saturated_crystal_equiv_unit D eps A b 0 e hD heps hA he hsat⟩⟩

/-- **Master Non-Saturated Geometry-vs-Dynamics Trichotomy (`|b| < A * √D`, `dim E ≥ 2`):**
Inside the entire non-saturated bias band `|b| < A * √D`:
1. Geometric convexity holds `↔ b ≤ 0`.
2. Full-space dynamical rigidity (`FutureSeparated`) holds `↔ b ≠ 0`.
3. Non-rigid (1-D linear) crystallization holds `↔ b = 0`.
4. Simultaneous convexity AND full-space rigidity holds `↔ b < 0`. -/
theorem geometry_vs_dynamics_nonsaturated_trichotomy (D eps A b : ℝ) (e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0)
    (hband : |b| < A * Real.sqrt D) :
    (Convex ℝ (strictWinnerRegion D eps A b e) ↔ b ≤ 0) ∧
      (FutureSeparated (normalizedReadSystem D eps A b 0 e) ↔ b ≠ 0) ∧
      (¬ FutureSeparated (normalizedReadSystem D eps A b 0 e) ↔ b = 0) ∧
      ((Convex ℝ (strictWinnerRegion D eps A b e) ∧
        FutureSeparated (normalizedReadSystem D eps A b 0 e)) ↔ b < 0) := by
  have hb_lt : b < A * Real.sqrt D := (abs_lt.mp hband).2
  have hconv_iff : Convex ℝ (strictWinnerRegion D eps A b e) ↔ b ≤ 0 := by
    rw [strictWinnerRegion, prenorm_strict_region_convex_iff hD heps hA he hu heu]
    constructor
    · rintro (hle | hge)
      · exact hle
      · linarith
    · exact Or.inl
  have hsep_iff : FutureSeparated (normalizedReadSystem D eps A b 0 e) ↔ b ≠ 0 := by
    constructor
    · intro hsep hb0
      subst hb0
      have hfe : FutureEquivalent (normalizedReadSystem D eps A 0 0 e) () (0 : E) u :=
        (unbiased_futureEquivalent_iff D eps A 0 e 0 u hD heps hA).mpr
          (by rw [inner_zero_right, heu])
      have h0u : (0 : E) = u := hsep () (0 : E) u hfe
      rw [← h0u, norm_zero] at hu
      norm_num at hu
    · intro hne
      have hgap : 0 < |(0 : ℝ) - b| := by
        rw [zero_sub, abs_neg]
        exact abs_pos.mpr hne
      have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by
        rw [zero_sub, abs_neg]
        exact hband
      exact active_fullWrite_futureSeparated D eps A b 0 e hD heps hA he hgap hact
  refine ⟨hconv_iff, hsep_iff, ?_, ?_⟩
  · rw [hsep_iff, not_not]
  · rw [hconv_iff, hsep_iff]
    constructor
    · rintro ⟨hle, hne⟩; exact lt_of_le_of_ne hle hne
    · intro hlt; exact ⟨le_of_lt hlt, ne_of_lt hlt⟩

/-- **LayerNorm Strict Winner Convexity Dichotomy (`dim E ≥ 3`, orthonormal triple `h, e, u`):**
Mean-centering preserves the exact convexity boundary `b ≤ 0 ∨ A * √D ≤ b`. -/
theorem layerNorm_strict_region_convex_iff (D eps A b : ℝ) (h e u : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1)
    (hhe : inner ℝ h e = 0) (hhu : inner ℝ h u = 0) (heu : inner ℝ e u = 0) :
    Convex ℝ {x : E | 0 < layerNormRead D eps A b h e x} ↔
      (b ≤ 0 ∨ A * Real.sqrt D ≤ b) := by
  have hpre : {x : E | 0 < layerNormRead D eps A b h e x} =
      (centerProj h) ⁻¹' {y : E | 0 < NormalizedReadBall.read D eps A b e y} := rfl
  rw [hpre]
  constructor
  · intro hconv
    by_contra hnot
    push Not at hnot
    rcases hnot with ⟨hb0, hb_hi⟩
    obtain ⟨x₁, x₂, hx₁, hx₂, hmid⟩ := prenorm_midpoint_flips_of_pos_bias
      (E := CenteredSubspace h) hD heps hA hb0 hb_hi
      (e := ⟨e, (mem_centeredSubspace_iff h e).mpr hhe⟩)
      (u := ⟨u, (mem_centeredSubspace_iff h u).mpr hhu⟩)
      (by simpa using he) (by simpa using hu) (by simpa using heu)
    have hmem₁ : (x₁ : E) ∈ (centerProj h) ⁻¹' {y : E | 0 < NormalizedReadBall.read D eps A b e y} := by
      change 0 < NormalizedReadBall.read D eps A b e (centerProj h (x₁ : E))
      rw [centerProj_eq_self_of_inner_zero h (x₁ : E) ((mem_centeredSubspace_iff h (x₁ : E)).mp x₁.2)]
      exact hx₁
    have hmem₂ : (x₂ : E) ∈ (centerProj h) ⁻¹' {y : E | 0 < NormalizedReadBall.read D eps A b e y} := by
      change 0 < NormalizedReadBall.read D eps A b e (centerProj h (x₂ : E))
      rw [centerProj_eq_self_of_inner_zero h (x₂ : E) ((mem_centeredSubspace_iff h (x₂ : E)).mp x₂.2)]
      exact hx₂
    have hmem_mid := hconv hmem₁ hmem₂ (by norm_num : (0 : ℝ) ≤ 1 / 2)
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
    change 0 < NormalizedReadBall.read D eps A b e
        (centerProj h ((1 / 2 : ℝ) • (x₁ : E) + (1 / 2 : ℝ) • (x₂ : E))) at hmem_mid
    have hmid_orth : inner ℝ h ((1 / 2 : ℝ) • (x₁ : E) + (1 / 2 : ℝ) • (x₂ : E)) = 0 := by
      rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
        (mem_centeredSubspace_iff h (x₁ : E)).mp x₁.2,
        (mem_centeredSubspace_iff h (x₂ : E)).mp x₂.2]
      ring
    rw [centerProj_eq_self_of_inner_zero h _ hmid_orth] at hmem_mid
    have hmid_val : NormalizedReadBall.read D eps A b e ((1 / 2 : ℝ) • (x₁ : E) + (1 / 2 : ℝ) • (x₂ : E)) < 0 :=
      hmid
    linarith
  · intro hcond
    have hconv_base : Convex ℝ {y : E | 0 < NormalizedReadBall.read D eps A b e y} :=
      (prenorm_strict_region_convex_iff hD heps hA he hu heu).mpr hcond
    exact hconv_base.linear_preimage (centerProj h)

/-- **LayerNorm Convex-Yet-Codim-1-Rigid Theorem (`-A * √D < b < 0`):**
In Zone 2, LayerNorm's winner region is convex, YET its full-write crystal is the entire
`(d - 1)`-dimensional centered hyperplane `CenteredSubspace h` (strictly smaller than RMSNorm's
full `d`-D crystal `E`, yet still resisting 1-D or 2-D collapse when `d ≥ 3`). -/
theorem layerNorm_convex_yet_codim1_rigid (D eps A b : ℝ) (h e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    Convex ℝ {x : E | 0 < layerNormRead D eps A b h e x} ∧
      Nonempty (CrystalState (layerNormSystem D eps A b 0 h e) () ≃ CenteredSubspace h) := by
  have hgap : 0 < |(0 : ℝ) - b| := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by
    rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hconv : Convex ℝ {x : E | 0 < layerNormRead D eps A b h e x} :=
    (prenorm_strict_region_convex_of_nonpos_bias hD heps (le_of_lt hb_hi)).linear_preimage
      (centerProj h)
  exact ⟨hconv,
    ⟨layerNorm_active_crystal_equiv_orth D eps A b 0 h e hD heps hA hh he hhe hgap hact⟩⟩

end GeometryVsDynamics

end

end AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
