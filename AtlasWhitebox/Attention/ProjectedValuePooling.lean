import AtlasWhitebox.Attention.PooledAttentionCompiler

/-! # Exact pooling when the head's actual projected values identify its address probabilities

The coarse head can choose its attention distribution separately for every query.
The within-group mixture of value vectors is fixed. The values themselves may vary
between queries. Affine independence makes the original attention row identifiable.
-/

namespace AtlasWhitebox.Attention.ProjectedValuePooling

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open AtlasWhitebox.Attention.AttentionIntrinsicGauge
open AtlasWhitebox.Attention.ReversibleAddressPooling

variable {Q K Z E : Type*} [Nonempty Q] [Fintype K] [Nonempty K] [Fintype Z] [Nonempty Z]
  [DecidableEq Z] [AddCommGroup E] [Module ℝ E]

omit [Nonempty Q] [Nonempty K] [Nonempty Z] [DecidableEq Z] in
private theorem mix_values (P : Q → Z → ℝ) (R : Z → K → ℝ) (v : K → E) (i : Q) :
    (∑ z, P i z • (∑ j, R z j • v j)) = ∑ j, (channelComp P R i j) • v j := by
  simp only [Finset.smul_sum, smul_smul, channelComp, Finset.sum_smul]
  rw [Finset.sum_comm]

/-- Matching a single affinely independent set of realized projected values forces the
fine address weights. Allowing any query-dependent coarse attention does not enlarge
the valid groupings. -/
theorem projected_value_pool_iff_fourCorner (L : Q → K → ℝ) (V : Q → K → E)
    (hV : ∀ i, AffineIndependent ℝ (V i)) (π : K → Z) (r : Z → K)
    (hr : ∀ z, π (r z) = z) :
    (∃ (P : Q → Z → ℝ) (R : Z → K → ℝ), IsStochasticChannel P ∧ IsStochasticChannel R ∧
      (∀ z j, π j ≠ z → R z j = 0) ∧ ∀ i, (∑ j, rowSoftmax L i j • V i j) =
        ∑ z, P i z • (∑ j, R z j • V i j)) ↔
      ∀ i i' j k, π j = π k → fourCorner L i i' j k = 0 := by
  classical
  constructor
  · rintro ⟨P, R, hP, hR, hs, hout⟩
    have heq (i : Q) (j : K) : rowSoftmax L i j = channelComp P R i j := by
      have hp := rowSoftmax_sum_one L i
      have ht := ((channelComp_isStochasticChannel hP hR) i).2
      have hu := (hV i).affineCombination_eq_iff_eq hp ht
      apply hu.mp _ j (Finset.mem_univ _)
      rw [Finset.affineCombination_eq_linear_combination _ _ _ hp,
        Finset.affineCombination_eq_linear_combination _ _ _ ht, ← mix_values]
      exact hout i
    have hfactor (i : Q) (j : K) : rowSoftmax L i j = P i (π j) * R (π j) j := by
      rw [heq, channelComp]
      apply Finset.sum_eq_single (π j)
      · intro z _ hz
        rw [hs z j (Ne.symm hz), mul_zero]
      · intro hn
        exact (hn (Finset.mem_univ _)).elim
    have hlog (i : Q) (j : K) : Real.log (rowSoftmax L i j) =
        Real.log (P i (π j)) + Real.log (R (π j) j) := by
      have h := rowSoftmax_pos L i j
      rw [hfactor] at h ⊢
      exact Real.log_mul (pos_of_mul_pos_left h ((hR _).1 _)).ne'
        (pos_of_mul_pos_right h ((hP _).1 _)).ne'
    intro i i' j k hjk
    rw [← log_rowSoftmax_fourCorner_eq]
    unfold fourCorner
    simp only [hlog, hjk]
    ring
  · intro hf
    obtain ⟨b, R, hR, hs, h⟩ := (exists_compiled_head_iff_fourCorner L π r hr).mp hf
    let N := fun u a => L u (r a) + b a
    refine ⟨rowSoftmax N, R, fun i => ⟨fun z => (rowSoftmax_pos N i z).le,
      rowSoftmax_sum_one N i⟩, hR, hs, fun i => ?_⟩
    rw [mix_values]
    refine Finset.sum_congr rfl fun j _ => ?_
    have he := h (fun a => if a = j then (1 : ℝ) else 0) i
    have hc : rowSoftmax L i j = channelComp (rowSoftmax N) R i j := by
      simpa [channelComp, N, mul_ite] using he
    rw [hc]

end AtlasWhitebox.Attention.ProjectedValuePooling
