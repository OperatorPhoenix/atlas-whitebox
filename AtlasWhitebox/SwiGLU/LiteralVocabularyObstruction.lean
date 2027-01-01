import AtlasWhitebox.SwiGLU.SingleMLPObservation
import AtlasWhitebox.SwiGLU.VocabularyMixtureIdentification

/-! # A finite hard-token vocabulary can hide an exact native MLP change

In d coordinates the quadratics with at least one of their factors among the
first k coordinates have dimension d+(d−1)+⋯+(d−k+1). A null polynomial of
the finite measurement map is realized by k antipodal pairs of SiLU neurons.
-/

namespace AtlasWhitebox.SwiGLU.LiteralVocabularyObstruction

open Matrix VerificationKernel.Mechanics.Recovered.EditGauge SingleMLPObservation
open scoped BigOperators
noncomputable section

variable {d k m : ℕ}
private abbrev Coeff (k d : ℕ) := (i : Fin k) × Fin (d - i.val)
private abbrev Vec (d : ℕ) := Fin d → ℝ

private def coefficient (i : Fin k) (j : Fin d) : (Coeff k d → ℝ) →ₗ[ℝ] ℝ :=
  if h : i.val ≤ j.val then LinearMap.proj (R := ℝ) (φ := fun _ => ℝ)
    ⟨i, ⟨j.val - i.val, by omega⟩⟩ else 0

private def row (c : Coeff k d → ℝ) (i : Fin k) (j : Fin d) := coefficient i j c

private def bilin (hkd : k ≤ d) (c : Coeff k d → ℝ) (x y : Vec d) :=
  ∑ i, x (Fin.castLE hkd i) * dotProduct (row c i) y

private def sampleMap (hkd : k ≤ d) (x : Fin m → Vec d) : (Coeff k d → ℝ) →ₗ[ℝ] (Fin m → ℝ) :=
  LinearMap.pi fun l => ∑ i : Fin k, ∑ j : Fin d,
    (x l (Fin.castLE hkd i) * x l j) • coefficient i j

private theorem sample_eq (hkd : k ≤ d) (x : Fin m → Vec d) (c : Coeff k d → ℝ) (l : Fin m) :
    sampleMap hkd x c l = bilin hkd c (x l) (x l) := by
  simp only [sampleMap, LinearMap.pi_apply, LinearMap.sum_apply, LinearMap.smul_apply,
    smul_eq_mul, bilin, dotProduct, row, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

private theorem coeff_zero_of_diagonal_zero (hkd : k ≤ d) (c : Coeff k d → ℝ)
    (hc : ∀ x, bilin hkd c x x = 0) : c = 0 := by
  classical
  have skew (x y : Vec d) : bilin hkd c x y + bilin hkd c y x = 0 := by
    have hadd : bilin hkd c (x+y) (x+y) =
        (bilin hkd c x x + bilin hkd c x y) + (bilin hkd c y x + bilin hkd c y y) := by
      simp only [bilin, Pi.add_apply, dotProduct_add, add_mul, mul_add, Finset.sum_add_distrib]
      abel
    rw [hc, hc, hc, zero_add, add_zero] at hadd
    exact hadd.symm
  have read (i : Fin k) (j : Fin d) :
      bilin hkd c (Pi.single (Fin.castLE hkd i) 1) (Pi.single j 1) = row c i j := by
    simp [bilin, Pi.single_apply, ite_mul]
  funext p
  obtain ⟨i, t⟩ := p
  change c ⟨i,t⟩ = 0
  let j : Fin d := ⟨i.val + t.val, by omega⟩
  have hval : row c i j = c ⟨i, t⟩ := by
    simp [row, coefficient, j, LinearMap.proj_apply]
  by_cases hzero : t.val = 0
  · have he : j = Fin.castLE hkd i := Fin.ext (by simp [j,hzero])
    have h := (read i j).symm.trans (by rw [he, hc])
    exact hval.symm.trans h
  · have ht : i.val < j.val := by dsimp [j]; omega
    have back : bilin hkd c (Pi.single j 1) (Pi.single (Fin.castLE hkd i) 1) = 0 := by
      apply Finset.sum_eq_zero
      intro l _
      rw [dotProduct_single_one]
      by_cases he : Fin.castLE hkd l = j
      · have hlt : ¬l.val ≤ (Fin.castLE hkd i).val := by
          have hle := congrArg Fin.val he
          change l.val = j.val at hle
          change ¬l.val ≤ i.val
          omega
        simp only [row, coefficient, dif_neg hlt, LinearMap.zero_apply, mul_zero]
      · simp [he]
    have h := skew (Pi.single (Fin.castLE hkd i) 1) (Pi.single j 1)
    simpa only [read, hval, back, add_zero] using h

/-- No finite hard-feature roster shorter than the triangular coefficient dimension
can detect all perturbations from k gate/up products. The witness is a genuinely
nonzero polynomial on the whole input space. -/
theorem exists_invisible_quadratic (hkd : k ≤ d) (hm : m < ∑ i : Fin k, (d-i.val))
    (x : Fin m → Vec d) : ∃ a : Fin k → Vec d,
      (∀ l, ∑ i : Fin k, x l (Fin.castLE hkd i) * dotProduct (a i) (x l) = 0) ∧
      ∃ y : Vec d, ∑ i : Fin k, y (Fin.castLE hkd i) * dotProduct (a i) y ≠ 0 := by
  classical
  have hnon : ¬Function.Injective (sampleMap hkd x) := by
    intro hi
    have hdim := LinearMap.finrank_le_finrank_of_injective hi
    simp only [Module.finrank_fintype_fun_eq_card, Fintype.card_fin, Coeff, Fintype.card_sigma] at hdim
    omega
  rw [Function.Injective] at hnon
  push Not at hnon
  obtain ⟨a, b, he, hne⟩ := hnon
  let c := a-b
  have hc : c ≠ 0 := sub_ne_zero.mpr hne
  have hz : sampleMap hkd x c = 0 := by simp [c, map_sub, he]
  refine ⟨row c, fun l => (sample_eq hkd x c l).symm.trans (congrFun hz l), ?_⟩
  by_contra! hall
  exact hc (coeff_zero_of_diagonal_zero hkd c hall)

/-- No fixed finite set of real inputs determines a scalar SwiGLU with unrestricted
width, even with every gate on one positive ray and every up row fixed. -/
theorem finite_scalar_probes_ambiguous (x : Fin m → ℝ) :
    ∃ c : Fin (m+1) → ℝ,
      (∀ l, ∑ i, c i * x l * silu (((i.val : ℝ)+1) * x l) = 0) ∧
      ∃ y : ℝ, ∑ i, c i * y * silu (((i.val : ℝ)+1)*y) ≠ 0 := by
  let P : (Fin (m+1) → ℝ) →ₗ[ℝ] (Fin m → ℝ) := LinearMap.pi fun l =>
    ∑ i : Fin (m+1), (x l * silu (((i.val : ℝ)+1) * x l)) • LinearMap.proj (R := ℝ) i
  have hnot : ¬Function.Injective P := by
    intro hi
    have hdim := LinearMap.finrank_le_finrank_of_injective hi
    simp at hdim
  rw [Function.Injective] at hnot
  push Not at hnot
  obtain ⟨v, w, he, hne⟩ := hnot
  let c := v-w
  have hc : c ≠ 0 := sub_ne_zero.mpr hne
  have hp : P c = 0 := by simp [c, map_sub, he]
  refine ⟨c, fun l => ?_, ?_⟩
  · have := congrFun hp l
    simpa [P, LinearMap.sum_apply, mul_comm, mul_assoc, mul_left_comm] using this
  · by_contra! hall
    let gate (i : Fin (m+1)) : Module.Dual ℝ ℝ := ((i.val : ℝ)+1) • LinearMap.id
    let atom (i : Fin (m+1)) : Module.Dual ℝ ℝ := c i • LinearMap.id
    have val (i : Fin (m+1)) : gate i 1 = (i.val:ℝ)+1 := by simp [gate]
    have hg (i : Fin (m+1)) : gate i ≠ 0 := by
      intro hz
      have h := val i
      rw [hz, LinearMap.zero_apply] at h
      have hpos : 0 < (i.val:ℝ)+1 := by positivity
      linarith
    have hd (i j : Fin (m+1)) (hij : i ≠ j) : gate i ≠ gate j ∧ gate i ≠ -gate j := by
      constructor
      · intro h
        have hh := LinearMap.congr_fun h 1
        rw [val, val] at hh
        exact hij (Fin.ext (by exact_mod_cast add_right_cancel hh))
      · intro h
        have hh := LinearMap.congr_fun h 1
        rw [val, LinearMap.neg_apply, val] at hh
        have hi : (0:ℝ) ≤ i.val := by positivity
        have hj : (0:ℝ) ≤ j.val := by positivity
        linarith
    have hzero (y : ℝ) : WeightEquivalence.signedWrite gate atom (fun _ => 0) y = 0 := by
      simpa [WeightEquivalence.signedWrite, gate, atom] using hall y
    have alleq := ((WeightEquivalence.signedWrite_eq_zero_iff gate atom (fun _ => 0) hg hd).mp hzero).1
    apply hc
    funext i
    simpa [atom] using LinearMap.congr_fun (alleq i) 1

section Realization
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem silu_odd_difference (z : ℝ) : silu z - silu (-z) = z := by
  simp only [silu, neg_neg, Real.exp_neg]
  have he := Real.exp_pos z
  field_simp
  ring

private theorem pair_write (g a : Fin k → E →L[ℝ] ℝ) (v : E) (x : E) :
    write (Sum.elim g (fun i => -g i)) (Sum.elim a a)
      (Sum.elim (fun _ : Fin k => v) (fun _ : Fin k => -v)) x =
      (∑ i, g i x * a i x) • v := by
  simp only [write, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
    smul_neg, ← Finset.sum_add_distrib, Finset.sum_smul, ← sub_eq_add_neg, ← sub_smul]
  apply Finset.sum_congr rfl
  intro i _
  change (a i x * silu (g i x) - a i x * silu (-(g i x))) • v = _
  rw [← mul_sub, silu_odd_difference, mul_comm]

/-- The null polynomial itself is an added native vector write with exactly 2k
available hidden rows. The fixed nonzero output direction is arbitrary. -/
theorem invisible_raw_pairs (hkd : k ≤ d) (hm : m < ∑ i : Fin k, (d-i.val))
    (coord : E ≃L[ℝ] Vec d) (v : E) (hv : v ≠ 0) (x : Fin m → E) :
    ∃ (g a : (Fin k ⊕ Fin k) → E →L[ℝ] ℝ) (down : (Fin k ⊕ Fin k) → E),
      (∀ l, write g a down (x l) = 0) ∧ ∃ y, write g a down y ≠ 0 := by
  obtain ⟨rows, hrows, y, hy⟩ := exists_invisible_quadratic hkd hm (fun l => coord (x l))
  let proj (j : Fin d) := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) j).comp
    coord.toContinuousLinearMap
  let g (i : Fin k) := proj (Fin.castLE hkd i)
  let a (i : Fin k) := ∑ j, rows i j • proj j
  have ha (i : Fin k) (z : E) : a i z = dotProduct (rows i) (coord z) := by
    simp [a, proj, dotProduct]
  refine ⟨Sum.elim g (fun i => -g i), Sum.elim a a,
    Sum.elim (fun _ : Fin k => v) (fun _ : Fin k => -v), fun l => ?_, coord.symm y, ?_⟩
  · rw [pair_write]
    simp only [ha, g, proj, ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply,
      ContinuousLinearEquiv.coe_coe, hrows, zero_smul]
  · rw [pair_write]
    simpa only [ha, g, proj, ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply,
      ContinuousLinearEquiv.coe_coe, ContinuousLinearEquiv.apply_symm_apply, smul_ne_zero_iff] using
      (show (∑ i : Fin k, y (Fin.castLE hkd i) * dotProduct (rows i) y) ≠ 0 ∧ v ≠ 0 from ⟨hy,hv⟩)

/-- Append the witness without changing any existing gate, up row, or down column. -/
theorem write_append {I T : Type*} [Fintype I] [Fintype T]
    (g a : I → E →L[ℝ] ℝ) (d₀ : I → E) (g' a' : T → E →L[ℝ] ℝ) (d' : T → E) (x : E) :
    write (Sum.elim g g') (Sum.elim a a') (Sum.elim d₀ d') x =
      write g a d₀ x + write g' a' d' x := by
  simp [write, Fintype.sum_sum_type]

end Realization

section NativeVocabulary
open VocabularyMixtureIdentification
open scoped Topology
variable {E L : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [CompleteSpace E]

/-- The exact triangular roster count used by the 576-dimensional, 49,152-token
case. All 93 signed gate pairs need at most 186 additional hidden neurons. -/
theorem native_roster_counts :
    (∑ i : Fin 93, (576-i.val)) = 49290 ∧ Fintype.card (Fin 93 ⊕ Fin 93) = 186 := by
  constructor
  · decide
  · simp

/-- For any reference MLP of the actual dimensional shape, some extension by 186
native neurons leaves every literal one-token output unchanged, yet differs on
a continuous mixture of the selected tied embeddings. The pre-existing neurons
are kept verbatim in the left summand. -/
theorem literal_49152_equal_mixture_different
    (coord : E ≃L[ℝ] Vec 576) (v : E) (hv : v ≠ 0)
    (n : L → ℕ) (A Γa Γm : L → E →L[ℝ] E)
    (g a : (l : L) → Fin (n l) → E →L[ℝ] ℝ) (d₀ : (l : L) → Fin (n l) → E)
    (D eps : ℝ) (hD : 0 < D) (he : 0 < eps)
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ E + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)))
    (pre post : List L) (l : L) (hsurj : Function.Surjective (Γm l))
    (w : Fin 49152 → E) (U : Fin 49152 → E →ₗ[ℝ] ℝ)
    (htie : ∀ i x, U i x = inner ℝ (w i) x) (ref : Fin 49152) (roster : Finset (Fin 49152))
    (hU : ∀ x y : E, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y)
    (G : E ≃ₗ[ℝ] E) (Df ef : ℝ) (hDf : 0 < Df) (hef : 0 < ef) :
    let P := beforeMLP n A Γa Γm g a d₀ D eps pre l
    let S := frozenSlice n A Γa Γm g a d₀ D eps post
    let R := terminalOdds U ref roster G Df ef
    ∃ (ge ae : (Fin 93 ⊕ Fin 93) → E →L[ℝ] ℝ) (de : (Fin 93 ⊕ Fin 93) → E),
      let gg := Sum.elim (g l) ge
      let aa := Sum.elim (a l) ae
      let dd := Sum.elim (d₀ l) de
      (∀ i, observation P S id (Γm l) D eps (g l) (a l) (d₀ l) (w i) =
        observation P S id (Γm l) D eps gg aa dd (w i)) ∧
      ∃ z ∈ convexHull ℝ (selectedEmbeddings w ref roster),
        observation P S R (Γm l) D eps (g l) (a l) (d₀ l) z ≠ observation P S R (Γm l) D eps gg aa dd z := by
  classical
  intro P S R
  let xs (i : Fin 49152) := Γm l (VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity.normVec D eps (P (w i)))
  obtain ⟨ge, ae, de, heq, y, hy⟩ := invisible_raw_pairs (k := 93) (by decide : 93 ≤ 576)
    (by rw [native_roster_counts.1]; decide : 49152 < ∑ i : Fin 93, (576-i.val)) coord v hv xs
  refine ⟨ge, ae, de, ?_⟩
  intro gg aa dd
  refine ⟨fun i => ?_, ?_⟩
  · have hx := heq i
    simp only [xs] at hx
    simp only [observation, gg, aa, dd, write_append, hx, add_zero]
  · by_contra! hall
    have hfun := (tied_mixture_odds_iff_native_write n A Γa Γm g a d₀ D eps hD he hJ pre post l
      gg aa dd w U htie ref roster hU G Df ef hDf hef).mp (fun x hx => hall x hx)
    obtain ⟨z, hz⟩ := hsurj y
    have h := hfun z
    rw [hz, show write gg aa dd y = write (g l) (a l) (d₀ l) y + write ge ae de y from write_append ..] at h
    exact hy (add_eq_left.mp h.symm)

end NativeVocabulary

end
end AtlasWhitebox.SwiGLU.LiteralVocabularyObstruction
