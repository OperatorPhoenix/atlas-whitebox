import AtlasWhitebox.DecisionContracts.VocabularyOddsObservability
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Identifying all final-layer gains or all gate signs on a finite token roster

Terminal vocabulary contrasts recover the residual at each token. Independent stacked
columns then identify the entire coefficient vector. Gain edits use the native SiLU
activities; sign flips with fixed gains use the quadratic gate-times-up products. The
two matrices and their rank certificates are distinct.
-/

namespace AtlasWhitebox.SwiGLU.FinalLayerGainIdentification

open AtlasWhitebox.DecisionContracts.VocabularyOddsObservability VerificationKernel.Mechanics.Recovered.EditGauge
open scoped BigOperators Matrix

/-- A certified contraction of the residual of a proposed left inverse proves injectivity. -/
theorem checked_approximate_left_inverse {E F : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F]
    [NormedSpace ℝ E] [NormedSpace ℝ F] (A : E →ₗ[ℝ] F) (B : F →ₗ[ℝ] E) {q : ℝ} (hq : q < 1)
    (h : ∀ x, ‖x - B (A x)‖ ≤ q * ‖x‖) : Function.Injective A := by
  rw [injective_iff_map_eq_zero]
  intro x hx
  by_contra hn
  have hb := h x
  rw [hx, map_zero, sub_zero] at hb
  nlinarith [norm_pos_iff.mpr hn]

/-- The checker may bound the absolute row sums of I−BA in the coordinate sup norm. -/
theorem checked_row_sums {I : Type*} [Fintype I] [DecidableEq I] (A B : Matrix I I ℝ)
    {q : ℝ} (hq0 : 0 ≤ q) (hq : q < 1) (hr : ∀ r, ∑ j, |(1 - B*A) r j| ≤ q) :
    Function.Injective A.mulVec := by
  apply checked_approximate_left_inverse A.mulVecLin B.mulVecLin hq
  intro x
  change ‖x - B *ᵥ (A *ᵥ x)‖ ≤ _
  have residual : x - B *ᵥ (A *ᵥ x) = (1 - B*A) *ᵥ x := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_mulVec]
  rw [residual]
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg hq0 (norm_nonneg x))).mpr
  intro r
  change ‖∑ j, (1 - B*A) r j * x j‖ ≤ _
  calc
    _ ≤ ∑ j, ‖(1 - B*A) r j * x j‖ := norm_sum_le _ _
    _ ≤ ∑ j, |(1 - B*A) r j| * ‖x‖ := by
      apply Finset.sum_le_sum
      intro j _
      rw [norm_mul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm x j) (abs_nonneg _)
    _ = (∑ j, |(1 - B*A) r j|) * ‖x‖ := (Finset.sum_mul ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_right (hr r) (norm_nonneg x)

/-- A midpoint and an entrywise absolute radius suffice to bound the true inverse
residual. The proposed left multiplier is treated as an exact matrix. -/
theorem checked_enclosed_minor {I : Type*} [Fintype I] [DecidableEq I]
    (A C R B : Matrix I I ℝ) (hA : ∀ i j, |C i j - A i j| ≤ R i j)
    {q : ℝ} (hq0 : 0 ≤ q) (hq : q < 1)
    (hc : ∀ i, (∑ j, (|(1 - B*C) i j| + ∑ k, |B i k| * R k j)) ≤ q) :
    Function.Injective A.mulVec := by
  apply checked_row_sums A B hq0 hq
  intro i
  refine (Finset.sum_le_sum (fun j _ => ?_)).trans (hc i)
  have diff : (1-B*A) i j = (1-B*C) i j + ∑ k, B i k * (C k j - A k j) := by
    simp only [Matrix.sub_apply, Matrix.mul_apply, mul_sub, Finset.sum_sub_distrib]
    ring
  rw [diff]
  refine (abs_add_le ..).trans (add_le_add le_rfl ?_)
  refine (Finset.abs_sum_le_sum_abs ..).trans (Finset.sum_le_sum (fun k _ => ?_))
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hA k j) (abs_nonneg _)

/-- Sample any square collection of token/coordinate rows of an E-valued design. -/
noncomputable def selectedMinor {I T E : Type*} [AddCommGroup E] [Module ℝ E]
    (v : I → T → E) (token : I → T) (coordinate : I → E →ₗ[ℝ] ℝ) : Matrix I I ℝ :=
  fun r i => coordinate r (v i (token r))

theorem independent_of_selected_minor {I T E : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (v : I → T → E) (token : I → T) (coordinate : I → E →ₗ[ℝ] ℝ)
    (h : Function.Injective (selectedMinor v token coordinate).mulVec) : LinearIndependent ℝ v := by
  apply Fintype.linearIndependent_iffₛ.mpr
  intro a c he i
  apply congrFun (h _) i
  ext r
  have hz := congrArg (fun z : T → E => coordinate r (z (token r))) he
  simpa [Matrix.mulVec, dotProduct, selectedMinor, Finset.sum_apply, mul_comm] using hz

theorem stacked_reads_recover_gains {I T E : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (v : I → T → E) (h : LinearIndependent ℝ v) (b : T → E) (a c : I → ℝ)
    (he : ∀ t, b t + ∑ i, a i • v i t = b t + ∑ i, c i • v i t) : a = c := by
  apply funext
  apply Fintype.linearIndependent_iffₛ.mp h
  ext t
  simpa [Finset.sum_apply] using add_left_cancel (he t)

section Decoder

variable {I T E V : Type*} [Fintype I] [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [Fintype V] [Nonempty V]

/-- Column i of the gain design on the token roster. -/
noncomputable def gainColumn (g u : I → T → ℝ) (d : I → E) (i : I) (t : T) : E :=
  (u i t * silu (g i t)) • d i

/-- Column i of the sign-flip design. The fixed original gain is included in d. -/
noncomputable def flipColumn (g u : I → T → ℝ) (d : I → E) (i : I) (t : T) : E :=
  (u i t * g i t) • d i

noncomputable def gainResidual (g u : I → T → ℝ) (d : I → E) (skip : T → E)
    (a : I → ℝ) (t : T) : E := skip t + ∑ i, a i • gainColumn g u d i t

noncomputable def flipResidual (g u : I → T → ℝ) (d : I → E) (skip : T → E)
    (b : I → Bool) (t : T) : E :=
  skip t + ∑ i, (u i t * silu (if b i then -(g i t) else g i t)) • d i

/-- Equality of the selected terminal token-to-reference odds for each input. -/
def SameOdds (U : V → E →ₗ[ℝ] ℝ) (G : E ≃ₗ[ℝ] E) (ref : V) (roster : Finset V)
    (D eps : ℝ) (x y : T → E) : Prop :=
  ∀ t k, k ∈ roster →
    terminalProb U G D eps (x t) k / terminalProb U G D eps (x t) ref =
    terminalProb U G D eps (y t) k / terminalProb U G D eps (y t) ref

private theorem sameOdds_iff (U : V → E →ₗ[ℝ] ℝ) (G : E ≃ₗ[ℝ] E) (ref : V) (roster : Finset V)
    (hU : ∀ a b : E, (∀ k ∈ roster, U k a - U ref a = U k b - U ref b) → a = b)
    {D eps : ℝ} (hD : 0 < D) (he : 0 < eps) (x y : T → E) :
    SameOdds U G ref roster D eps x y ↔ x = y := by
  constructor
  · intro h
    exact funext fun t => (odds_roster_eq_iff U ref roster hU G D eps hD he (x t) (y t)).mp (h t)
  · rintro rfl t k _
    rfl

/-- With the gate orientations fixed, the genuine terminal odds identify every real
gain simultaneously, including zero and negative gains. -/
theorem terminal_odds_iff_gains (U : V → E →ₗ[ℝ] ℝ) (G : E ≃ₗ[ℝ] E) (ref : V) (roster : Finset V)
    (hU : ∀ a b : E, (∀ k ∈ roster, U k a - U ref a = U k b - U ref b) → a = b)
    {D eps : ℝ} (hD : 0 < D) (he : 0 < eps) (g u : I → T → ℝ) (d : I → E) (skip : T → E)
    (token : I → T) (coordinate : I → E →ₗ[ℝ] ℝ)
    (hM : Function.Injective (selectedMinor (gainColumn g u d) token coordinate).mulVec)
    (a c : I → ℝ) :
    SameOdds U G ref roster D eps (gainResidual g u d skip a) (gainResidual g u d skip c) ↔ a = c := by
  rw [sameOdds_iff U G ref roster hU hD he]
  constructor
  · intro h
    exact stacked_reads_recover_gains _ (independent_of_selected_minor _ token coordinate hM)
      skip a c (congrFun h)
  · rintro rfl
    rfl

private theorem signed_flip_residual (g u : I → T → ℝ) (d : I → E) (skip : T → E)
    (b : I → Bool) (t : T) : flipResidual g u d skip b t =
    gainResidual g u d skip (fun _ => 1) t -
      ∑ i, (if b i then (1 : ℝ) else 0) • flipColumn g u d i t := by
  unfold flipResidual gainResidual
  rw [add_sub_assoc, ← Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  by_cases hb : b i
  · simp only [hb, if_true, gainColumn, flipColumn, one_smul, ← sub_smul]
    congr 1
    have hid : silu (g i t) - silu (-(g i t)) = g i t := by
      simp only [silu, neg_neg, Real.exp_neg]
      have hpos := Real.exp_pos (g i t)
      field_simp
      ring
    linear_combination -(u i t) * hid
  · simp [hb, gainColumn, flipColumn]

/-- With the down and up weights fixed, the genuine terminal odds identify all
independent binary gate orientation choices. -/
theorem terminal_odds_iff_gate_signs (U : V → E →ₗ[ℝ] ℝ) (G : E ≃ₗ[ℝ] E) (ref : V)
    (roster : Finset V)
    (hU : ∀ a b : E, (∀ k ∈ roster, U k a - U ref a = U k b - U ref b) → a = b)
    {D eps : ℝ} (hD : 0 < D) (he : 0 < eps) (g u : I → T → ℝ) (d : I → E) (skip : T → E)
    (token : I → T) (coordinate : I → E →ₗ[ℝ] ℝ)
    (hM : Function.Injective (selectedMinor (flipColumn g u d) token coordinate).mulVec)
    (a c : I → Bool) :
    SameOdds U G ref roster D eps (flipResidual g u d skip a) (flipResidual g u d skip c) ↔ a = c := by
  rw [sameOdds_iff U G ref roster hU hD he]
  constructor
  · intro h
    let coeff (b : I → Bool) (i : I) : ℝ := if b i then 1 else 0
    have hc : coeff a = coeff c := by
      apply stacked_reads_recover_gains _ (independent_of_selected_minor _ token coordinate hM)
        (fun _ => 0)
      intro t
      have ht := congrFun h t
      rw [signed_flip_residual, signed_flip_residual] at ht
      simpa [coeff] using sub_right_inj.mp ht
    funext i
    have hi := congrFun hc i
    cases ha : a i <;> cases hb : c i <;> simp_all [coeff]
  · rintro rfl
    rfl

end Decoder

/-- Two 576-dimensional residuals cannot identify 1,536 unrestricted real gains. -/
theorem two_tokens_gain_obstruction {t : ℕ} (ht : t ≤ 2)
    (A : (Fin 1536 → ℝ) →ₗ[ℝ] (Fin (576*t) → ℝ)) : ¬Function.Injective A := by
  intro h
  have hd := LinearMap.finrank_le_finrank_of_injective h
  simp at hd
  omega

/-- Distinct orientation branches cannot both identify unrestricted gains jointly below
twice the hidden width, even if each branch alone is injective. Both colliding gains
produce a nonzero common stacked write. -/
theorem nonzero_two_branch_collision {n m : ℕ}
    (A B : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (ha : Function.Injective A)
    (hb : Function.Injective B) (hd : m < 2*n) :
    ∃ x y, x ≠ 0 ∧ y ≠ 0 ∧ A x ≠ 0 ∧ A x = B y := by
  let L : ((Fin n → ℝ) × (Fin n → ℝ)) →ₗ[ℝ] (Fin m → ℝ) :=
    A.comp (LinearMap.fst ℝ _ _) - B.comp (LinearMap.snd ℝ _ _)
  have hnot : ¬ Function.Injective L := by
    intro hi
    have hdim := LinearMap.finrank_le_finrank_of_injective hi
    simp at hdim
    omega
  rw [injective_iff_map_eq_zero] at hnot
  push Not at hnot
  obtain ⟨⟨x,y⟩, hxy, hn⟩ := hnot
  have hEq : A x = B y := sub_eq_zero.mp hxy
  have hx : x ≠ 0 := by
    rintro rfl
    have hy : y = 0 := hb (by simpa using hEq.symm)
    exact hn (by simp [hy])
  have hax : A x ≠ 0 := fun eq => hx (ha (by simpa using eq))
  exact ⟨x, y, hx, fun hy => hax (by simp [hEq, hy]), hax, hEq⟩

/-- For 1,536 neurons and 576 residual coordinates, even five literal inputs leave
a branch ambiguity (or a gain collision on an individual branch). -/
theorem five_tokens_joint_obstruction {t : ℕ} (ht : t ≤ 5)
    (A B : (Fin 1536 → ℝ) →ₗ[ℝ] (Fin (576*t) → ℝ)) :
    ¬Function.Injective A ∨ ¬Function.Injective B ∨
    ∃ x y, x ≠ 0 ∧ y ≠ 0 ∧ A x ≠ 0 ∧ A x = B y := by
  by_cases ha : Function.Injective A
  · by_cases hb : Function.Injective B
    · exact Or.inr (Or.inr (nonzero_two_branch_collision A B ha hb (by omega)))
    · exact Or.inr (Or.inl hb)
  · exact Or.inl ha

end AtlasWhitebox.SwiGLU.FinalLayerGainIdentification
