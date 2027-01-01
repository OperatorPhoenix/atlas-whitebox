import Mathlib
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
import AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence.DynamicalRDTEquivalence

/-!
# Static-vs-Dynamic Necessity Theorem & Write-Class Dimension Jump

Proves `static_topology_insufficient_without_write_class` (unbiased vs. Zone-2 negatively biased
Pre-RMSNorm have identically nonempty, convex, path-connected static decision regions yet admit
zero morphisms between their Dynamical RDT crystals under unrestricted additive writes) and
`write_class_hierarchy_dimension_jump` (the 4-tier `1 → 2 → d - 1 → d` dimension jump on a single
fixed Zone-2 architecture as only the declared write class `𝒢` varies).
-/

namespace AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence

set_option autoImplicit false

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open AtlasWhitebox.Descent.MechanicsInhabitant
open AtlasWhitebox.Descent.NormalizedMechanicsInhabitant
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit

section StaticVsDynamicNecessity

/-- Helper: Zone-2 negatively biased Pre-RMSNorm (`-A√D < b < 0`) has a nonempty strict winner
region `{x | 0 < read D eps A b e x}`. -/
theorem zone2_strictWinnerRegion_nonempty {E : Type} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (D eps A b : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    (strictWinnerRegion D eps A b e).Nonempty := by
  have hgap : 0 < |(0 : ℝ) - b| := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  let t : ℝ := critRadius D eps A b 0 0 + 1
  refine ⟨t • e, ?_⟩
  change 0 < NormalizedReadBall.read D eps A b e (t • e)
  rw [read_gt_iff_critThreshold D eps A b 0 e (t • e) hD heps hA he hgap hact,
    show inner ℝ e (t • e) = t by rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he]; ring,
    sub_self, norm_zero, critThreshold, if_pos hb_hi]
  dsimp only [t]; linarith

/-- Helper: Unbiased Pre-RMSNorm (`b = 0`) has a nonempty strict winner region (`e ∈ Ω(0)`). -/
theorem zone3_strictWinnerRegion_nonempty {E : Type} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (D eps A : ℝ) (e : E)
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) :
    (strictWinnerRegion D eps A 0 e).Nonempty := by
  refine ⟨e, ?_⟩
  change 0 < NormalizedReadBall.read D eps A 0 e e
  unfold NormalizedReadBall.read
  rw [real_inner_self_eq_norm_sq, he, one_pow, mul_one, zero_add]
  exact div_pos hA (Real.sqrt_pos.mpr (by positivity))

/-- **No System Morphism Exists From Unbiased 1-D Crystal Into Zone-2 Full-Space Rigid Crystal:**
For ANY `d ≥ 2`, ANY orthogonal unit vector annihilates transitions in `crystalSystem X_lin` yet
acts without fixed points on `crystalSystem X_bias`, ruling out EVERY morphism
`Hom (crystalSystem X_lin) (crystalSystem X_bias)` (hence every `HomIso`, `CausalAbstractionIso`,
and `SameDynamicRDT`)! -/
theorem no_hom_unbiased_to_zone2_crystal {d : ℕ} (hd : 2 ≤ d)
    (D eps A b : ℝ) (e : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    ¬ Nonempty (Hom (crystalSystem (normalizedReadSystem D eps A 0 0 e))
      (crystalSystem (normalizedReadSystem D eps A b 0 e))) := by
  rintro ⟨f⟩
  obtain ⟨u, hu_norm, hu_orth⟩ := exists_unit_orthogonal hd e
  have hu_ne : u ≠ 0 := fun h0 => by rw [h0, norm_zero] at hu_norm; norm_num at hu_norm
  have hgap : 0 < |(0 : ℝ) - b| := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hsep : FutureSeparated (normalizedReadSystem D eps A b 0 e) :=
    active_fullWrite_futureSeparated D eps A b 0 e hD heps hA he hgap hact
  let z0 : EuclideanSpace ℝ (Fin d) := 0
  have hfix_lin : crystalQuotient (normalizedReadSystem D eps A 0 0 e) () (z0 + u) =
      crystalQuotient (normalizedReadSystem D eps A 0 0 e) () z0 :=
    Quotient.sound ((unbiased_futureEquivalent_iff D eps A 0 e (z0 + u) z0 hD heps hA).mpr
      (by simp only [z0, zero_add, inner_zero_right, hu_orth]))
  obtain ⟨y0, hy⟩ := crystalQuotient_surjective (normalizedReadSystem D eps A b 0 e) ()
    (f.toState () (crystalQuotient (normalizedReadSystem D eps A 0 0 e) () z0))
  let y : EuclideanSpace ℝ (Fin d) := y0
  have h1m : OutcomeDoctrine.Outcome.map f.toState
      ((crystalSystem (normalizedReadSystem D eps A 0 0 e)).evaluate ⟨u, trivial⟩
        (crystalQuotient (normalizedReadSystem D eps A 0 0 e) () z0)) =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine (EuclideanSpace ℝ (Fin d)))
        (a := u) () () (f.toState ()
          (crystalQuotient (normalizedReadSystem D eps A 0 0 e) () (z0 + u))) := rfl
  have h2 : (crystalSystem (normalizedReadSystem D eps A b 0 e)).evaluate ⟨u, trivial⟩
      (crystalQuotient (normalizedReadSystem D eps A b 0 e) () y) =
      OutcomeDoctrine.Outcome.live (D := residualDoctrine (EuclideanSpace ℝ (Fin d)))
        (a := u) () () (crystalQuotient (normalizedReadSystem D eps A b 0 e) () (y + u)) := rfl
  have hnat := f.evaluate_naturality (a := ⟨u, trivial⟩)
    (crystalQuotient (normalizedReadSystem D eps A 0 0 e) () z0)
  have hcomb :=
    ((congrArg (OutcomeDoctrine.Outcome.live
        (D := residualDoctrine (EuclideanSpace ℝ (Fin d))) (c := ()) (a := u) () ()) hy).trans
      ((congrArg (fun q => OutcomeDoctrine.Outcome.live
          (D := residualDoctrine (EuclideanSpace ℝ (Fin d))) (c := ()) (a := u) () ()
          (f.toState () q)) hfix_lin.symm).trans
        (h1m.symm.trans (hnat.trans
          ((congrArg ((crystalSystem (normalizedReadSystem D eps A b 0 e)).evaluate ⟨u, trivial⟩)
            hy.symm).trans h2)))))
  injection hcomb with _ _ hq_eq
  have hy_eq : y = y + u := hsep () y (y + u) (Quotient.exact hq_eq)
  exact hu_ne (by simpa [add_sub_cancel_left] using sub_eq_zero.mpr hy_eq.symm)

/-- **Static-vs-Dynamic Necessity Theorem (`GENUINELY_NOVEL`):**
On `EuclideanSpace ℝ (Fin d)` for EVERY `d ≥ 2`, unbiased linear/Pre-RMSNorm (`b = 0`) and Zone-2
negatively biased Pre-RMSNorm (`-A√D < b < 0`) have **identically convex, nonempty, path-connected
static decision regions**, YET under unrestricted additive writes `𝒢 = E`:
1. `CrystalState X_lin () ≃ ℝ` (effective dimension `1`) vs. `CrystalState X_bias () ≃ E`
   (effective dimension `d`, `1 < d`, `FutureSeparated`);
2. NO `HomIso` (and NO `CausalAbstractionIso`) exists between their Dynamical RDTs;
3. their black-box `𝒢`-intervention signature ranges are strictly unequal!

Hence static decision-region topology alone CANNOT determine Dynamical RDT equivalence without
declaring the intervention/write class `𝒢`! -/
theorem static_topology_insufficient_without_write_class {d : ℕ} (hd : 2 ≤ d)
    (D eps A b : ℝ) (e : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    let Xlin := normalizedReadSystem D eps A 0 0 e
    let Xbias := normalizedReadSystem D eps A b 0 e
    ((strictWinnerRegion D eps A 0 e).Nonempty ∧
      Convex ℝ (strictWinnerRegion D eps A 0 e) ∧
      IsPathConnected (strictWinnerRegion D eps A 0 e)) ∧
    ((strictWinnerRegion D eps A b e).Nonempty ∧
      Convex ℝ (strictWinnerRegion D eps A b e) ∧
      IsPathConnected (strictWinnerRegion D eps A b e)) ∧
    Nonempty (CrystalState Xlin () ≃ ℝ) ∧
    Nonempty (CrystalState Xbias () ≃ EuclideanSpace ℝ (Fin d)) ∧
    Module.finrank ℝ ℝ < Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) ∧
    ¬ SameDynamicRDT Xlin Xbias ∧
    ¬ Nonempty (CausalAbstractionIso (crystalSystem Xlin) (crystalSystem Xbias)) ∧
    Set.range (completeSignature Xlin ()) ≠ Set.range (completeSignature Xbias ()) := by
  intro Xlin Xbias
  have hgap : 0 < |(0 : ℝ) - b| := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hlin_ne := zone3_strictWinnerRegion_nonempty D eps A e hD heps hA he
  have hlin_conv := prenorm_strict_region_convex_of_nonpos_bias (E := EuclideanSpace ℝ (Fin d))
    (A := A) (e := e) hD heps le_rfl
  have hbias_ne := zone2_strictWinnerRegion_nonempty D eps A b e hD heps hA he hb_lo hb_hi
  have hbias_conv := prenorm_strict_region_convex_of_nonpos_bias (E := EuclideanSpace ℝ (Fin d))
    (A := A) (e := e) hD heps hb_hi.le
  have hno_rdt : ¬ SameDynamicRDT Xlin Xbias := fun ⟨iso⟩ =>
    no_hom_unbiased_to_zone2_crystal hd D eps A b e hD heps hA he hb_lo hb_hi ⟨iso.toHom⟩
  refine ⟨⟨hlin_ne, hlin_conv, hlin_conv.isPathConnected hlin_ne⟩,
    ⟨hbias_ne, hbias_conv, hbias_conv.isPathConnected hbias_ne⟩,
    ⟨unbiased_crystal_equiv_real D eps A 0 e hD heps hA he⟩,
    ⟨active_fullWrite_crystal_equiv_state D eps A b 0 e hD heps hA he hgap hact⟩,
    by rw [Module.finrank_self, finrank_euclideanSpace_fin]; omega,
    hno_rdt,
    fun h => hno_rdt ((homIso_iff_causalAbstractionIso _ _).mpr h),
    fun heq => hno_rdt ((signature_range_iff_crystal_iso Xlin Xbias).mpr fun c => by cases c; exact heq)⟩

/-- **4-Tier Write-Class Dimension Jump (`1 → 2 → d - 1 → d`) on a Single Fixed Zone-2 Architecture:**
On `EuclideanSpace ℝ (Fin d)` (`d ≥ 3`), holding the exact same Zone-2 negatively biased readout
parameters `(D, eps, A, b, e)` fixed and varying ONLY the declared intervention/write class `𝒢`
produces four distinct Dynamical RDT quotients of dimensions `1`, `2`, `d - 1`, and `d`! -/
theorem write_class_hierarchy_dimension_jump {d : ℕ} (hd : 3 ≤ d)
    (D eps A b : ℝ) (h e : EuclideanSpace ℝ (Fin d))
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0)
    (hb_lo : -(A * Real.sqrt D) < b) (hb_hi : b < 0) :
    Nonempty (CrystalState (axisOnlySystem D eps A b 0 e) () ≃ ℝ) ∧
    Nonempty (CrystalState (sliceNormalizedSystem D eps A b 0 e) () ≃ SliceCoord) ∧
    Nonempty (CrystalState (layerNormSystem D eps A b 0 h e) () ≃ CenteredSubspace h) ∧
    Nonempty (CrystalState (normalizedReadSystem D eps A b 0 e) () ≃ EuclideanSpace ℝ (Fin d)) ∧
    Module.finrank ℝ (CenteredSubspace h) = d - 1 ∧
    Module.finrank ℝ (CenteredSubspace h) < Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) := by
  have hgap : 0 < |(0 : ℝ) - b| := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hact : |(0 : ℝ) - b| < A * Real.sqrt D := by rw [zero_sub, abs_neg, abs_of_neg hb_hi]; linarith
  have hne_h : h ≠ 0 := fun h0 => by rw [h0, norm_zero] at hh; norm_num at hh
  have hdim_ln : Module.finrank ℝ (CenteredSubspace h) = d - 1 := by
    have hadd := Submodule.finrank_add_finrank_orthogonal (Submodule.span ℝ ({h} : Set _))
    have hspan1 : Module.finrank ℝ (Submodule.span ℝ ({h} : Set (EuclideanSpace ℝ (Fin d)))) = 1 :=
      finrank_span_singleton hne_h
    have htot : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := finrank_euclideanSpace_fin
    change Module.finrank ℝ (Submodule.span ℝ ({h} : Set (EuclideanSpace ℝ (Fin d))))ᗮ = d - 1
    omega
  exact ⟨⟨axisOnly_crystal_equiv_real D eps A b 0 e hD heps hA he hgap hact⟩,
    ⟨slice_crystal_equiv_2d D eps A b 0 e h hD heps hA he hh (by rw [real_inner_comm]; exact hhe)
      hgap hact⟩,
    ⟨layerNorm_active_crystal_equiv_orth D eps A b 0 h e hD heps hA hh he hhe hgap hact⟩,
    ⟨active_fullWrite_crystal_equiv_state D eps A b 0 e hD heps hA he hgap hact⟩,
    hdim_ln,
    by rw [hdim_ln, finrank_euclideanSpace_fin]; omega⟩

end StaticVsDynamicNecessity

end AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
