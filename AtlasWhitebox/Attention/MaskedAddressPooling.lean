import EconomicNetworks.Emergence.SeparatingScoreRecovery
import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-! # Exact address pooling under query-dependent attention masks

Two used addresses may be pooled exactly when they have identical visibility supports
and constant odds throughout the common support. Distinct positions of a full causal
triangular table have different supports, even when all its finite logits are identical.
-/

namespace AtlasWhitebox.Attention.MaskedAddressPooling

open scoped BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open EconomicNetworks.Emergence.BinaryGarblingRecovery
open EconomicNetworks.Emergence.SeparatingScoreRecovery

variable {Q K Z : Type*} [Fintype Q] [Fintype K] [Nonempty K] [Fintype Z] [DecidableEq Z]

/-- Uniform-prior sufficiency for a used finite channel becomes proportionality of the
likelihood columns. Entries within those columns may vanish. -/
theorem deterministic_reverse_iff_proportional (A : Q → K → ℝ) (hA : IsStochasticChannel A)
    (used : ∀ j, ∃ i, 0 < A i j) (π : K → Z) :
    (∃ R : Z → K → ℝ, IsStochasticChannel R ∧ channelComp (channelComp A (detGarbling π)) R = A) ↔
      ∀ j k, π j = π k → ∃ t : ℝ, 0 < t ∧ ∀ i, A i j = t * A i k := by
  classical
  let μ := fun _ : Q => (1 : ℝ)
  let M := outputMass μ A
  have hm (j : K) : 0 < M j := by
    obtain ⟨i, hi⟩ := used j
    exact lt_of_lt_of_le (mul_pos zero_lt_one hi)
      (Finset.single_le_sum (s := Finset.univ) (f := fun a => μ a * A a j)
        (fun a _ => mul_nonneg zero_le_one ((hA a).1 j)) (Finset.mem_univ i))
  have hc := reverse_iff_common_posteriors μ (fun _ => zero_lt_one) hA (detGarbling_isStochasticChannel π)
  constructor
  · intro hr j k hπ
    have hj : 0 < detGarbling π j (π j) := by simp [detGarbling]
    have hk : 0 < detGarbling π k (π j) := by simp [detGarbling, hπ]
    refine ⟨M j / M k, div_pos (hm j) (hm k), fun i => ?_⟩
    have hi : A i j / M j = A i k / M k := by
      simpa [μ, M] using hc.mp hr (π j) j k hj hk (hm j) (hm k) i
    have h := (div_eq_div_iff (hm j).ne' (hm k).ne').mp hi
    field_simp [(hm k).ne']
    linarith
  · intro h
    apply hc.mpr
    intro z j k hj hk _ _ i
    have hπ (a : K) (ha : 0 < detGarbling π a z) : π a = z := by
      by_contra hn
      simp [detGarbling, hn] at ha
    obtain ⟨t, _, ht⟩ := h j k ((hπ j hj).trans (hπ k hk).symm)
    have hsum : M j = t * M k := by
      dsimp only [M, outputMass, μ]
      simp_rw [one_mul]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun u _ => ht u
    change 1 * A i j / M j = 1 * A i k / M k
    simp only [one_mul]
    apply (div_eq_div_iff (hm j).ne' (hm k).ne').mpr
    rw [ht i, hsum]
    ring

private noncomputable def entry (L : Q → K → ℝ) (v : Q → K → Bool) (i : Q) (j : K) : ℝ :=
  if v i j then Real.exp (L i j) else 0

/-- Normalized finite logits on the visible keys and exact zeros on the others. -/
noncomputable def maskedSoftmax (L : Q → K → ℝ) (v : Q → K → Bool) (i : Q) (j : K) : ℝ :=
  entry L v i j / ∑ k, entry L v i k

theorem masked_reverse_iff_support_and_fourCorner (L : Q → K → ℝ) (v : Q → K → Bool)
    (rows : ∀ i, ∃ j, v i j = true) (cols : ∀ j, ∃ i, v i j = true) (π : K → Z) :
    (∃ R : Z → K → ℝ, IsStochasticChannel R ∧
      channelComp (channelComp (maskedSoftmax L v) (detGarbling π)) R = maskedSoftmax L v) ↔
      ∀ j k, π j = π k → (∀ i, v i j = v i k) ∧
        ∀ i i', v i j = true → v i' j = true → fourCorner L i i' j k = 0 := by
  let A := maskedSoftmax L v
  have hn (i : Q) (j : K) : 0 ≤ entry L v i j := by
    unfold entry
    split <;> positivity
  have hd (i : Q) : 0 < ∑ k, entry L v i k := by
    obtain ⟨j, hj⟩ := rows i
    have he : 0 < entry L v i j := by simp [entry, hj, Real.exp_pos]
    exact he.trans_le (Finset.single_le_sum (fun j _ => hn i j) (Finset.mem_univ j))
  have hA : IsStochasticChannel A := fun i =>
    ⟨fun j => div_nonneg (hn i j) (hd i).le, by
      change (∑ j, entry L v i j / ∑ k, entry L v i k) = 1
      rw [← Finset.sum_div, div_self (hd i).ne']⟩
  have hpos (i : Q) (j : K) : 0 < A i j ↔ v i j = true := by
    change 0 < entry L v i j / _ ↔ _
    rw [div_pos_iff_of_pos_right (hd i)]
    cases hv : v i j <;> simp [entry, hv, Real.exp_pos]
  have hused (j : K) : ∃ i, 0 < A i j := by
    obtain ⟨i, hi⟩ := cols j
    exact ⟨i, (hpos i j).mpr hi⟩
  have hr (i : Q) (j k : K) (hj : v i j = true) (hk : v i k = true) :
      A i j / A i k = Real.exp (L i j - L i k) := by
    simp only [A, maskedSoftmax, entry, hj, hk, if_true, Real.exp_sub]
    exact div_div_div_cancel_right₀ (by simpa [entry] using (hd i).ne') _ _
  rw [deterministic_reverse_iff_proportional A hA hused π]
  constructor
  · intro h j k hπ
    obtain ⟨t, ht, hprop⟩ := h j k hπ
    have hs (i : Q) : v i j = v i k := by
      apply Bool.eq_iff_iff.mpr
      rw [← hpos, ← hpos, hprop i, mul_pos_iff_of_pos_left ht]
    refine ⟨hs, fun i i' hi hi' => ?_⟩
    have hrat (u : Q) (hu : v u j = true) : Real.exp (L u j - L u k) = t := by
      have hk : v u k = true := (hs u).symm.trans hu
      rw [← hr u j k hu hk, hprop u, mul_div_cancel_right₀ _ ((hpos u k).mpr hk).ne']
    have he := Real.exp_injective ((hrat i hi).trans (hrat i' hi').symm)
    unfold fourCorner
    linarith
  · intro h j k hπ
    obtain ⟨hs, hc⟩ := h j k hπ
    obtain ⟨u, hu⟩ := cols j
    refine ⟨Real.exp (L u j - L u k), Real.exp_pos _, fun i => ?_⟩
    cases hi : v i j with
    | false =>
      have hk := (hs i).symm.trans hi
      simp [A, maskedSoftmax, entry, hi, hk]
    | true =>
      have hk := (hs i).symm.trans hi
      have hfour := hc i u hi hu
      unfold fourCorner at hfour
      apply (div_eq_iff ((hpos i k).mpr hk).ne').mp
      rw [hr i j k hi hk]
      congr 1
      linarith

/-- The full causal triangle forbids every noninjective address pooling. The obstruction
is a counterexample at an earlier query where its own key is positive and a later key is zero. -/
theorem full_causal_reverse_iff_injective (n : ℕ) [NeZero n] (A : Fin n → Fin n → ℝ)
    (hA : IsStochasticChannel A) (mask : ∀ i j, 0 < A i j ↔ j ≤ i) (π : Fin n → Z) :
    (∃ R : Z → Fin n → ℝ, IsStochasticChannel R ∧
      channelComp (channelComp A (detGarbling π)) R = A) ↔ Function.Injective π := by
  rw [deterministic_reverse_iff_proportional A hA (fun j => ⟨j, (mask j j).mpr le_rfl⟩) π]
  constructor
  · intro h j k hjk
    obtain ⟨t, ht, hp⟩ := h j k hjk
    have he (i : Fin n) : j ≤ i ↔ k ≤ i := by
      rw [← mask, ← mask, hp, mul_pos_iff_of_pos_left ht]
    exact le_antisymm ((he k).mpr le_rfl) ((he j).mp le_rfl)
  · intro h j k hjk
    have : j = k := h hjk
    subst k
    exact ⟨1, zero_lt_one, by simp⟩

end AtlasWhitebox.Attention.MaskedAddressPooling
