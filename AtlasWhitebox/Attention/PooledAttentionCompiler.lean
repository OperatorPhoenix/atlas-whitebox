import AtlasWhitebox.Attention.ReversibleAddressPooling

/-! # Compile a reversible address grouping into a smaller attention head

A representative logit and a fixed scalar bias per group reproduce the group masses.
A query-independent convex combination of that group's values reproduces the output
for every intervention on the individual values.
-/

namespace AtlasWhitebox.Attention.ReversibleAddressPooling

open scoped BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore

variable {Q K Z : Type*} [Nonempty Q] [Fintype K] [Nonempty K]
  [Fintype Z] [Nonempty Z] [DecidableEq Z]

/-- Relative weight of an original key to its group's representative at a reference query. -/
noncomputable def relativeKeyWeight (L : Q → K → ℝ) (π : K → Z) (r : Z → K) (i₀ : Q)
    (j : K) : ℝ := Real.exp (L i₀ j - L i₀ (r (π j)))

private def fiberSum (π : K → Z) (w : K → ℝ) (z : Z) : ℝ :=
  ∑ j, if π j = z then w j else 0

omit [Nonempty K] [Nonempty Z] in
private theorem sum_fibers (π : K → Z) (w : K → ℝ) : ∑ z, fiberSum π w z = ∑ j, w j := by
  unfold fiberSum
  rw [Finset.sum_comm]
  simp

omit [Nonempty K] [Nonempty Z] [Fintype Z] in
private theorem fiberSum_pos (π : K → Z) (w : K → ℝ) (hw : ∀ j, 0 < w j)
    (r : Z → K) (hr : ∀ z, π (r z) = z) (z : Z) : 0 < fiberSum π w z := by
  apply lt_of_lt_of_le (hw (r z))
  have h := Finset.single_le_sum (s := Finset.univ)
    (f := fun j => if π j = z then w j else 0)
    (fun j _ => by split <;> first | exact (hw j).le | exact le_rfl) (Finset.mem_univ (r z))
  simpa only [hr, if_true, fiberSum] using h

private theorem cancel_group_weight (a t s d : ℝ) (ht : t ≠ 0) :
    a * t / d * (s / t) = a * s / d := by
  calc _ = (a * s / d) * (t * t⁻¹) := by ring
       _ = _ := by rw [mul_inv_cancel₀ ht, mul_one]

noncomputable def representativeBias (L : Q → K → ℝ) (π : K → Z) (r : Z → K) (i₀ : Q)
    (z : Z) : ℝ := Real.log (fiberSum π (relativeKeyWeight L π r i₀) z)

noncomputable def valueMix (L : Q → K → ℝ) (π : K → Z) (r : Z → K) (i₀ : Q)
    (z : Z) (j : K) : ℝ :=
  (if π j = z then relativeKeyWeight L π r i₀ j else 0) / fiberSum π (relativeKeyWeight L π r i₀) z

omit [Nonempty Q] [Nonempty K] [Fintype Z] [Nonempty Z] in
/-- The explicit compiled mixing kernel is row-stochastic, including singleton groups. -/
theorem valueMix_stochastic (L : Q → K → ℝ) (π : K → Z) (r : Z → K)
    (hr : ∀ z, π (r z) = z) (i₀ : Q) : IsStochasticChannel (valueMix L π r i₀) := by
  let w := relativeKeyWeight L π r i₀
  have hw (j : K) : 0 < w j := Real.exp_pos _
  intro z
  have hT := fiberSum_pos π w hw r hr z
  refine ⟨fun j => div_nonneg ?_ hT.le, ?_⟩
  · split <;> first | exact (hw j).le | exact le_rfl
  · change (∑ j, (if π j = z then w j else 0) / fiberSum π w z) = 1
    rw [← Finset.sum_div]
    exact div_self hT.ne'

omit [Nonempty Q] [Nonempty K] [Nonempty Z] in
/-- A head compiled from the reference logits reproduces each value intervention. -/
theorem representative_head_value_exact (L : Q → K → ℝ) (π : K → Z) (r : Z → K)
    (hr : ∀ z, π (r z) = z) (i₀ : Q) (hc : ∀ i i' j j', π j = π j' → fourCorner L i i' j j' = 0)
    (v : K → ℝ) (i : Q) :
    (∑ j, rowSoftmax L i j * v j) =
      ∑ z, rowSoftmax (fun u z => L u (r z) + representativeBias L π r i₀ z) i z *
        (∑ j, valueMix L π r i₀ z j * v j) := by
  let w := relativeKeyWeight L π r i₀
  let T := fiberSum π w
  let B := representativeBias L π r i₀
  let N := rowSoftmax (fun u z => L u (r z) + B z)
  have hw (j : K) : 0 < w j := Real.exp_pos _
  have hT (z : Z) : 0 < T z := fiberSum_pos π w hw r hr z
  have hfactor (j : K) : Real.exp (L i j) = Real.exp (L i (r (π j))) * w j := by
    have h := hc i i₀ j (r (π j)) (hr _).symm
    unfold fourCorner at h
    change _ = Real.exp _ * Real.exp _
    rw [← Real.exp_add]
    congr 1
    linarith
  have hgroup (z : Z) : Real.exp (L i (r z) + B z) = Real.exp (L i (r z)) * T z := by
    rw [Real.exp_add, show B z = Real.log (T z) from rfl, Real.exp_log (hT z)]
  have hden : (∑ z, Real.exp (L i (r z) + B z)) = ∑ j, Real.exp (L i j) := by
    rw [← sum_fibers π (fun j => Real.exp (L i j))]
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [hgroup]
    change Real.exp (L i (r z)) * (∑ j, if π j = z then w j else 0) =
      ∑ j, if π j = z then Real.exp (L i j) else 0
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs with hj
    · simpa [hj] using (hfactor j).symm
    · exact mul_zero _
  have hedge (z : Z) (j : K) : N i z * valueMix L π r i₀ z j =
      if π j = z then rowSoftmax L i j else 0 := by
    by_cases hj : π j = z
    · change (Real.exp (L i (r z) + B z) / (∑ z, Real.exp (L i (r z) + B z))) *
          ((if π j = z then w j else 0)/T z) = _
      rw [if_pos hj, if_pos hj, hden, hgroup, rowSoftmax, hfactor j]
      rw [hj]
      exact cancel_group_weight _ _ _ _ (hT z).ne'
    · simp [valueMix, hj]
  change _ = ∑ z, N i z * (∑ j, valueMix L π r i₀ z j * v j)
  rw [← sum_fibers π (fun j => rowSoftmax L i j * v j)]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [Finset.mul_sum, fiberSum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← mul_assoc, hedge]
  split_ifs <;> simp

/-- Any proposed convex, fiber-supported value mixer that works under every independent
value intervention must preserve the original within-group odds. -/
theorem exists_compiled_head_iff_fourCorner (L : Q → K → ℝ) (π : K → Z) (r : Z → K)
    (hr : ∀ z, π (r z) = z) :
    (∀ i i' j j', π j = π j' → fourCorner L i i' j j' = 0) ↔
      ∃ (b : Z → ℝ) (R : Z → K → ℝ), IsStochasticChannel R ∧
        (∀ z j, π j ≠ z → R z j = 0) ∧ ∀ (v : K → ℝ) (i : Q),
        (∑ j, rowSoftmax L i j * v j) =
          ∑ z, rowSoftmax (fun u a => L u (r a) + b a) i z * (∑ j, R z j * v j) := by
  classical
  constructor
  · intro h
    let i₀ : Q := Classical.choice ‹Nonempty Q›
    refine ⟨_, _, valueMix_stochastic L π r hr i₀, ?_, representative_head_value_exact L π r hr i₀ h⟩
    intro z j hj
    simp [valueMix, hj]
  · rintro ⟨b, R, hR, hsupp, hall⟩
    let N := rowSoftmax (fun u z => L u (r z) + b z)
    have h (i : Q) (j : K) : rowSoftmax L i j = N i (π j) * R (π j) j := by
      have h₁ := hall (fun k => if k = j then (1 : ℝ) else 0) i
      have h₂ : rowSoftmax L i j = ∑ z, N i z * R z j := by simpa [mul_ite, N] using h₁
      rw [h₂]
      apply Finset.sum_eq_single (π j)
      · intro z _ hz
        rw [hsupp z j (Ne.symm hz), mul_zero]
      · intro hn
        exact (hn (Finset.mem_univ _)).elim
    have hp (j : K) : 0 < R (π j) j := by
      have hpos := rowSoftmax_pos L (Classical.choice ‹Nonempty Q›) j
      rw [h] at hpos
      exact pos_of_mul_pos_right hpos (rowSoftmax_pos _ _ _).le
    have hlog (i : Q) (j : K) : Real.log (rowSoftmax L i j) =
        Real.log (N i (π j)) + Real.log (R (π j) j) := by
      rw [h, Real.log_mul (rowSoftmax_pos _ _ _).ne' (hp j).ne']
    intro i i' j k he
    rw [← log_rowSoftmax_fourCorner_eq]
    unfold fourCorner
    simp only [hlog, he]
    ring

end AtlasWhitebox.Attention.ReversibleAddressPooling
