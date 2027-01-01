import EconomicNetworks.Emergence.SeparatingScoreRecovery
import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-! # Which key addresses can be pooled without losing the attention table?

For a finite, unmasked softmax table, the exact classes are equal reference-centered logit
columns. A nonzero four-corner identifies two queries whose odds of selecting two proposed
pooled keys disagree, regardless of the scores at other addresses.
-/

namespace AtlasWhitebox.Attention.ReversibleAddressPooling

open scoped BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open EconomicNetworks.Emergence.BinaryGarblingRecovery
open EconomicNetworks.Emergence.SeparatingScoreRecovery

variable {Q K Z : Type*} [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    [Fintype Z] [DecidableEq Z]

/-- The observed key group must be sufficient to reproduce the full query-to-address table
using a single stochastic row for each group. -/
def ReversiblePool (L : Q → K → ℝ) (π : K → Z) : Prop :=
  ∃ R : Z → K → ℝ, IsStochasticChannel R ∧
    channelComp (channelComp (rowSoftmax L) (detGarbling π)) R = rowSoftmax L

/-- Reference-centered column for one key address, directly in stored logit units. -/
def keySignature (L : Q → K → ℝ) (i₀ : Q) (j : K) (i : Q) : ℝ := L i j - L i₀ j

theorem reversiblePool_iff_fourCorner (L : Q → K → ℝ) (π : K → Z) :
    ReversiblePool L π ↔ ∀ i i' j j', π j = π j' → fourCorner L i i' j j' = 0 := by
  classical
  let A := rowSoftmax L
  let μ := fun _ : Q => (1 : ℝ)
  let M := outputMass μ A
  have ha (i : Q) (j : K) : 0 < A i j := rowSoftmax_pos L i j
  have hm (j : K) : 0 < M j := Finset.sum_pos (fun i _ => mul_pos zero_lt_one (ha i j)) Finset.univ_nonempty
  have hK : IsStochasticChannel A := fun i => ⟨fun j => (ha i j).le, rowSoftmax_sum_one L i⟩
  have hc := reverse_iff_common_posteriors μ (fun _ => zero_lt_one) hK (detGarbling_isStochasticChannel π)
  constructor
  · intro hr i i' j k hpool
    have hj : 0 < detGarbling π j (π j) := by simp [detGarbling]
    have hk : 0 < detGarbling π k (π j) := by simp [detGarbling, hpool]
    have h (u : Q) : A u j / M j = A u k / M k := by
      simpa [μ, M] using hc.mp hr (π j) j k hj hk (hm j) (hm k) u
    have hl (u : Q) :
        Real.log (A u j) - Real.log (M j) = Real.log (A u k) - Real.log (M k) := by
      simpa only [Real.log_div (ha u j).ne' (hm j).ne',
        Real.log_div (ha u k).ne' (hm k).ne'] using congrArg Real.log (h u)
    rw [← log_rowSoftmax_fourCorner_eq]
    change Real.log (A i j) - Real.log (A i k) - Real.log (A i' j) + Real.log (A i' k) = 0
    linarith [hl i, hl i']
  · intro hf
    apply hc.mpr
    intro z j k hj hk _ _ i
    have hπ (u : K) (h : 0 < detGarbling π u z) : π u = z := by
      by_contra hn
      simp [detGarbling, hn] at h
    have he := (hπ j hj).trans (hπ k hk).symm
    let i₀ : Q := Classical.choice ‹Nonempty Q›
    let t := A i₀ j / A i₀ k
    have hprop (u : Q) : A u j = t * A u k := by
      have h := hf u i₀ j k he
      rw [← log_rowSoftmax_fourCorner_eq] at h
      change Real.log (A u j) - Real.log (A u k) - Real.log (A i₀ j) + Real.log (A i₀ k) = 0 at h
      apply (div_eq_iff (ha u k).ne').mp
      apply Real.log_injOn_pos (div_pos (ha u j) (ha u k)) (div_pos (ha i₀ j) (ha i₀ k))
      rw [Real.log_div (ha u j).ne' (ha u k).ne', Real.log_div (ha i₀ j).ne' (ha i₀ k).ne']
      linarith
    have hmass : M j = t * M k := by
      dsimp only [M, outputMass, μ]
      simp_rw [one_mul]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun u _ => hprop u
    change 1 * A i j / M j = 1 * A i k / M k
    simp only [one_mul]
    apply (div_eq_div_iff (hm j).ne' (hm k).ne').mpr
    rw [hprop i, hmass]
    ring

/-- Every reversible grouping refines the partition by equal signatures; the converse says
every refinement, including that partition itself, is reversible. -/
theorem reversiblePool_iff_refines_signature (L : Q → K → ℝ) (π : K → Z) (i₀ : Q) :
    ReversiblePool L π ↔ ∀ j k, π j = π k → keySignature L i₀ j = keySignature L i₀ k := by
  rw [reversiblePool_iff_fourCorner]
  constructor
  · intro h j k hjk
    funext i
    have hc := h i i₀ j k hjk
    unfold keySignature fourCorner at *
    linarith
  · intro h i i' j k hjk
    have hi := congrFun (h j k hjk) i
    have hi' := congrFun (h j k hjk) i'
    unfold keySignature fourCorner at *
    linarith

/-- For a dot-product head the entire decision reduces to raw query and key differences. -/
theorem native_qk_pool_iff {D : Type*} [Fintype D] (q : Q → D → ℝ) (k : K → D → ℝ)
    (π : K → Z) :
    ReversiblePool (fun i j => ∑ d, q i d * k j d) π ↔
      ∀ i i' j j', π j = π j' → ∑ d, (q i d - q i' d) * (k j d - k j' d) = 0 := by
  rw [reversiblePool_iff_fourCorner]
  have h (i i' : Q) (j j' : K) :
      fourCorner (fun u v => ∑ d, q u d * k v d) i i' j j' =
      ∑ d, (q i d - q i' d) * (k j d - k j' d) := by
    unfold fourCorner
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun d _ => by ring
  simp_rw [h]

end AtlasWhitebox.Attention.ReversibleAddressPooling
