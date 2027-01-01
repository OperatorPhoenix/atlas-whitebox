import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-! # Intrinsic work of a compatible address correction

Given actual addresses and fixed target responses, use the least squared
physical correction realizing the remaining errors. No independence, matrix
inverse or choices on an invisible orthogonal complement are required.
-/

namespace AtlasWhitebox.RDT.FeedbackCorrectionEnergy

open scoped BigOperators

variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype I]

noncomputable def synth (a : I → E) (c : I → ℝ) : E := ∑ i, c i • a i

/-- Computing the Gram action requires only pairwise address overlaps. -/
theorem gram_action (a : I → E) (c : I → ℝ) (i : I) :
    inner ℝ (a i) (synth a c) = ∑ j, c j * inner ℝ (a i) (a j) := by
  simp [synth, inner_sum, real_inner_smul_right]

theorem norm_of_gram_solution (a : I → E) (c e : I → ℝ)
    (h : ∀ i, inner ℝ (a i) (synth a c) = e i) :
    ‖synth a c‖^2 = ∑ i, c i * e i := by
  rw [← real_inner_self_eq_norm_sq]
  change inner ℝ (∑ i, c i • a i) (synth a c) = _
  simp [sum_inner, real_inner_smul_left, h]

/-- Pythagoras distinguishes the unique visible correction from every
invisible component of another physical solution. -/
theorem correction_pythagoras (a : I → E) (c : I → ℝ) (w : E)
    (h : ∀ i, inner ℝ (a i) w = inner ℝ (a i) (synth a c)) :
    ‖w‖^2 = ‖synth a c‖^2 + ‖w - synth a c‖^2 := by
  have orth : inner ℝ (synth a c) (w - synth a c) = 0 := by
    change inner ℝ (∑ i, c i • a i) (w - synth a c) = 0
    simp [sum_inner, real_inner_smul_left, inner_sub_right, h]
  have split := norm_add_sq_real (synth a c) (w - synth a c)
  have restore : synth a c + (w - synth a c) = w := by abel
  rw [orth, restore] at split
  linarith

/-- Any solution of the possibly singular Gram equations prices the same
least squared correction among all physical states with the requested reads. -/
theorem minimum_energy (a : I → E) (c e : I → ℝ)
    (h : ∀ i, inner ℝ (a i) (synth a c) = e i) :
    IsLeast {s : ℝ | ∃ w : E, (∀ i, inner ℝ (a i) w = e i) ∧ ‖w‖^2 = s}
      (∑ i, c i * e i) := by
  refine ⟨⟨synth a c, h, norm_of_gram_solution a c e h⟩, ?_⟩
  rintro s ⟨w, hw, rfl⟩
  have hp := correction_pythagoras a c w (fun i => (hw i).trans (h i).symm)
  rw [norm_of_gram_solution a c e h] at hp
  linarith [sq_nonneg ‖w - synth a c‖]

noncomputable def remainder (z a : E) : E :=
  z - (inner ℝ a z / inner ℝ a a) • a

noncomputable def debit (z a : E) : ℝ := (inner ℝ a z)^2 / inner ℝ a a

/-- The exact loss of correction energy equals the squared size of the
normalized physical write on this output row. -/
theorem paid_debit (z a : E) : ‖remainder z a‖^2 + debit z a = ‖z‖^2 := by
  by_cases ha : a = 0
  · simp [ha, remainder, debit]
  have hn := (real_inner_self_pos.mpr ha).ne'
  rw [remainder, debit, norm_sub_sq_real, real_inner_smul_right, real_inner_comm z a,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, ← real_inner_self_eq_norm_sq a]
  field_simp [hn]
  ring

theorem write_norm_is_debit (z a : E) :
    ‖(inner ℝ a z / inner ℝ a a) • a‖^2 = debit z a := by
  by_cases ha : a = 0
  · simp [ha, debit]
  have hn := (real_inner_self_pos.mpr ha).ne'
  rw [debit, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, ← real_inner_self_eq_norm_sq a]
  field_simp [hn]

/-- Frobenius energy of a shared-address update, summed over all output rows. -/
theorem output_rows_account (z : I → E) (a : E) :
    (∑ i, ‖remainder (z i) a‖^2) + (∑ i, ‖(inner ℝ a (z i) / inner ℝ a a) • a‖^2) =
      ∑ i, ‖z i‖^2 := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [write_norm_is_debit]
  exact paid_debit (z i) a

noncomputable def settle (z : E) : List E → E × ℝ
  | [] => (z, 0)
  | a :: as =>
    let tail := settle (remainder z a) as
    (tail.1, debit z a + tail.2)

/-- The entire field's row-wise energy account telescopes on any realized
sequence, including endogenous choices and repeated addresses. -/
theorem paid_history (z : E) (as : List E) :
    ‖(settle z as).1‖^2 + (settle z as).2 = ‖z‖^2 := by
  induction as generalizing z with
  | nil => simp [settle]
  | cons a as ih =>
    simp only [settle]
    linarith [ih (remainder z a), paid_debit z a]

/-- An incompatible linear combination of requested errors is conserved by
every possible state, regardless of which paid address is chosen next. -/
theorem dependency_conservation (a : I → E) (c y : I → ℝ) (v : E) (hc : synth a c = 0) :
    ∑ i, c i * (y i - inner ℝ (a i) v) = ∑ i, c i * y i := by
  have he : ∑ i, c i * inner ℝ (a i) v = 0 := by
    simpa [synth, sum_inner, real_inner_smul_left] using congrArg (fun w => inner ℝ w v) hc
  simp [mul_sub, Finset.sum_sub_distrib, he]

/-- Observed b3 residual of the recorded Wave 38 model event 15→16,
in source output-coordinate order. -/
def wave38Error : Fin 4 → ℚ :=
  ![-48949/629856, 0, -48949/314928, -48949/629856]

/-- Point calibration. The original targets here are the recorded b3 M16
response and b2 M15 response. Their Gram matrix has diagonal 6, off-diagonal 3. -/
theorem wave38_retained_budget :
    let s := ∑ i : Fin 4, (wave38Error i)^2
    (2/9 : ℚ)*s = 2396004601/297538935552 ∧
    (1/6 : ℚ)*s = 2396004601/396718580736 ∧
    (1/18 : ℚ)*s = 2396004601/1190155742208 := by
  norm_num [wave38Error, Fin.sum_univ_succ]

end AtlasWhitebox.RDT.FeedbackCorrectionEnergy
