import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import VerificationKernel.Kernel.Decisions.NormalizedFlipRadius

/-! # When the normalized readout has the projected flip radius

For a positive starting margin and a nonzero direction perpendicular to the readout,
the projected-write budget is sharp at every radius exactly when the two readout
biases agree. The two strict bias signs have different failure witnesses. -/

set_option autoImplicit false

namespace AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open VerificationKernel.Foundations.DecisionContracts.NormalizedReadoutFlipRadius

open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw AtlasWhitebox.DecisionContracts.ReadoutConvexity

section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {K ι : Type*}

/-- The stated law needs no sign hypothesis on the radius: below zero no perturbation is admissible. -/
theorem equal_bias_normalized_readout_sharp_flip_iff_any_radius {D eps : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (a : K → E) (c : K → ℝ) (t j : K) (hc : c t = c j)
    (S : Finset ι) (w : ι → E)
    (hM : 0 < fanMargin S (fun i => inner ℝ (a t - a j) (w i))) (ε : ℝ) :
    (∀ δ : ι → E, (∀ i ∈ S, |inner ℝ (a t - a j) (δ i)| ≤ ε * |inner ℝ (a t - a j) (w i)|) →
        0 < margin a c t j (normVec D eps (∑ i ∈ S, (w i + δ i)))) ↔
      ε < flipRadius S (fun i => inner ℝ (a t - a j) (w i)) := by
  by_cases hε : 0 ≤ ε
  · exact stated_equal_bias_sharp_flip_iff hD heps a c t j hc S w hM hε
  · have hneg : ε < 0 := not_le.mp hε
    constructor
    · intro _
      exact lt_trans hneg (flipRadius_pos hM)
    · intro _ δ hδ
      exfalso
      have hex : ∃ i ∈ S, inner ℝ (a t - a j) (w i) ≠ 0 := by
        by_contra hcon
        push Not at hcon
        have h0 : fanMargin S (fun i => inner ℝ (a t - a j) (w i)) = 0 := by
          unfold fanMargin
          exact Finset.sum_eq_zero hcon
        rw [h0] at hM
        exact lt_irrefl _ hM
      obtain ⟨i, hi, hfi⟩ := hex
      have h1 := hδ i hi
      have h2 : ε * |inner ℝ (a t - a j) (w i)| < 0 :=
        mul_neg_of_neg_of_pos hneg (abs_pos.mpr hfi)
      linarith [abs_nonneg (inner ℝ (a t - a j) (δ i))]

end

/-- The hypotheses of the equal-bias characterization are inhabited: in the plane, the readout direction along the first
axis, one write along it, and the second axis as the orthogonal direction. -/
example : ∃ (a : Bool → EuclideanSpace ℝ (Fin 2)) (w : Unit → EuclideanSpace ℝ (Fin 2))
    (u : EuclideanSpace ℝ (Fin 2)),
    0 < fanMargin ({()} : Finset Unit) (fun i => inner ℝ (a true - a false) (w i)) ∧
      u ≠ 0 ∧ inner ℝ (a true - a false) u = 0 := by
  refine ⟨fun b => if b then EuclideanSpace.single 0 1 else 0, fun _ => EuclideanSpace.single 0 1,
    EuclideanSpace.single 1 1, ?_, ?_, ?_⟩
  · simp [fanMargin]
  · intro h
    have h1 := congrArg (fun f : EuclideanSpace ℝ (Fin 2) => f 1) h
    simp at h1
  · simp [EuclideanSpace.inner_single_left]

end AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius

#print axioms VerificationKernel.Foundations.DecisionContracts.NormalizedReadoutFlipRadius.normalized_sharp_flip_law_iff_equal_bias
#print axioms VerificationKernel.Foundations.DecisionContracts.NormalizedReadoutFlipRadius.surplus_bias_no_flip_at_radius
#print axioms VerificationKernel.Foundations.DecisionContracts.NormalizedReadoutFlipRadius.deficit_bias_flips_at_zero_radius
#print axioms AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius
