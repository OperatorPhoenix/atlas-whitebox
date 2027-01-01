import AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography

/-!
# Fixed antipodal measurements of a single tied GLU neuron

The scalar even read of a bias-free neuron with tied gate/up weights and output weight one
is the squared dot product. For real weights this is the classical phase retrieval problem
of Balan, Casazza and Edidin (2006). The complement property characterizes the fixed
families that recover the effective rank-at-most-one matrix, including the zero matrix.
-/

namespace AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval

open Matrix AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

noncomputable section

variable {n m : ℕ}

/-- A single tied GLU neuron, with a fixed scalar unit output weight, at both antipodes. -/
def tiedRead (ψ : ℝ → ℝ) (w x : Fin n → ℝ) : ℝ :=
  (gluMatrix ψ (fun _ : Fin 1 => w) (fun _ : Fin 1 => w) (fun _ _ : Fin 1 => 1) x +
    gluMatrix ψ (fun _ : Fin 1 => w) (fun _ : Fin 1 => w) (fun _ _ : Fin 1 => 1) (-x)) 0

theorem tied_read_eq_square {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w x : Fin n → ℝ) :
    tiedRead ψ w x = (dotProduct x w)^2 := by
  rw [tiedRead, gluMatrix_even_eq_bilinear hψ]
  change (∑ _ : Fin 1, 1 * (dotProduct w x * dotProduct w x)) = _
  simp [pow_two, dotProduct_comm]

/-- No distinction between sign ambiguity of a neuron and equality of its effective matrix. -/
theorem rank_one_eq_iff_sign (w v : Fin n → ℝ) :
    vecMulVec w w = vecMulVec v v ↔ w = v ∨ w = -v := by
  constructor
  · intro hh
    have h (i j : Fin n) : w i * w j = v i * v j := congrFun (congrFun hh i) j
    by_cases hzero : ∀ i, w i = 0
    · left
      funext j
      have hd := h j j
      rw [hzero j, zero_mul] at hd
      rw [hzero j]
      exact (mul_self_eq_zero.mp hd.symm).symm
    · push Not at hzero
      obtain ⟨i, hi⟩ := hzero
      have hsq : (w i)^2 = (v i)^2 := by simpa [pow_two] using h i i
      rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with heq | heq
      · left
        funext j
        exact mul_left_cancel₀ hi (by rw [h i j, heq])
      · right
        funext j
        apply mul_left_cancel₀ hi
        rw [Pi.neg_apply, h i j, heq, neg_mul_neg]
  · rintro (rfl | rfl)
    · rfl
    · ext i j
      simp [vecMulVec]

/-- The probes in a subset distinguish every vector from zero by ordinary signed readings. -/
def Separates (p : Fin m → Fin n → ℝ) (S : Finset (Fin m)) : Prop :=
  ∀ w : Fin n → ℝ, (∀ i ∈ S, dotProduct (p i) w = 0) → w = 0

theorem separates_iff_span (p : Fin m → Fin n → ℝ) (S : Finset (Fin m)) :
    Separates p S ↔ Submodule.span ℝ (Set.range fun i : S => p i.val) = ⊤ := by
  let P := Submodule.span ℝ (Set.range fun i : S => p i.val)
  let e := dotProductEquiv ℝ (Fin n)
  constructor
  · intro h
    by_contra hne
    obtain ⟨f, hf, hP⟩ := P.exists_le_ker_of_lt_top (lt_top_iff_ne_top.mpr hne)
    let w := e.symm f
    have he : e w = f := e.apply_symm_apply f
    have hw : w = 0 := h w fun i hi => by
      rw [dotProduct_comm]
      change (e w) (p i) = 0
      rw [he]
      exact hP (Submodule.subset_span ⟨⟨i, hi⟩, rfl⟩)
    exact hf (he.symm.trans (by simp [hw]))
  · intro h w hw
    have contain : P ≤ LinearMap.ker (e w) := Submodule.span_le.mpr <| by
      rintro _ ⟨⟨i, hi⟩, rfl⟩
      change dotProduct w (p i) = 0
      rw [dotProduct_comm]
      exact hw i hi
    have : w ∈ P := by change w ∈ Submodule.span ℝ _; rw [h]; trivial
    exact dotProduct_self_eq_zero.mp (contain this)

/-- The classical real complement property, in its signed measurement kernel formulation. -/
def ComplementProperty (p : Fin m → Fin n → ℝ) : Prop :=
  ∀ S : Finset (Fin m), Separates p S ∨ Separates p Sᶜ

/-- Fixed squared scalar readings recover the weight up to its single global sign. -/
def Recovers (p : Fin m → Fin n → ℝ) : Prop :=
  ∀ w v : Fin n → ℝ, (∀ i, (dotProduct (p i) w)^2 = (dotProduct (p i) v)^2) →
    w = v ∨ w = -v

theorem recovers_iff_complement (p : Fin m → Fin n → ℝ) :
    Recovers p ↔ ComplementProperty p := by
  classical
  constructor
  · intro rec S
    by_contra h
    simp only [not_or, Separates, not_forall] at h
    obtain ⟨⟨u, hu, hnu⟩, ⟨v, hv, hnv⟩⟩ := h
    have eqRead (i : Fin m) :
        (dotProduct (p i) (u + v))^2 = (dotProduct (p i) (u - v))^2 := by
      rw [dotProduct_add, dotProduct_sub]
      by_cases hi : i ∈ S
      · simp [hu i hi]
      · simp [hv i (Finset.mem_compl.mpr hi)]
    rcases rec (u + v) (u - v) eqRead with hsame | hneg
    · apply hnv
      funext j
      have hj := congrFun hsame j
      simp only [Pi.add_apply, Pi.sub_apply] at hj
      change v j = 0
      linarith
    · apply hnu
      funext j
      have hj := congrFun hneg j
      simp only [Pi.add_apply, Pi.neg_apply, Pi.sub_apply] at hj
      change u j = 0
      linarith
  · intro cp w v h
    let S := Finset.univ.filter fun i => dotProduct (p i) w = dotProduct (p i) v
    rcases cp S with pos | neg
    · left
      apply sub_eq_zero.mp
      exact pos (w-v) fun i hi => by
        rw [dotProduct_sub, (Finset.mem_filter.mp hi).2, sub_self]
    · right
      apply eq_neg_of_add_eq_zero_left
      apply neg (w+v)
      intro i hi
      have hn : dotProduct (p i) w ≠ dotProduct (p i) v := fun he =>
        (Finset.mem_compl.mp hi) (Finset.mem_filter.mpr ⟨Finset.mem_univ _, he⟩)
      rw [dotProduct_add, (sq_eq_sq_iff_eq_or_eq_neg.mp (h i)).resolve_left hn, neg_add_cancel]

private theorem card_ge_of_separates (p : Fin m → Fin n → ℝ) (S : Finset (Fin m))
    (hS : Separates p S) : n ≤ S.card := by
  let A := LinearMap.pi fun i : S => dotProductEquiv ℝ (Fin n) (p i.val)
  have hinj : Function.Injective A := by
    intro u v huv
    apply sub_eq_zero.mp
    apply hS
    intro i hi
    rw [dotProduct_sub]
    exact sub_eq_zero.mpr (congrFun huv ⟨i, hi⟩)
  simpa [Module.finrank_fintype_fun_eq_card] using LinearMap.finrank_le_finrank_of_injective hinj

/-- Below twice the real dimension minus one, every fixed roster confounds two distinct forms. -/
theorem short_fixed_family_fails (hn : 0 < n) (hm : m < 2*n-1) (p : Fin m → Fin n → ℝ) :
    ∃ w v : Fin n → ℝ, (∀ i, (dotProduct (p i) w)^2 = (dotProduct (p i) v)^2) ∧
      w ≠ v ∧ w ≠ -v := by
  classical
  have hno : ¬ Recovers p := by
    intro h
    obtain ⟨S, _, hs⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (Fin m)))
      (show min m (n-1) ≤ Finset.univ.card from by simp)
    rcases (recovers_iff_complement p).mp h S with left | right
    · have hsize := card_ge_of_separates p S left
      omega
    · have hsize := card_ge_of_separates p Sᶜ right
      rw [Finset.card_compl, Fintype.card_fin] at hsize
      omega
  simp only [Recovers, not_forall, not_or] at hno
  obtain ⟨w, v, heq, hne, hneg⟩ := hno
  exact ⟨w, v, heq, hne, hneg⟩

/-- Rows of an ordinary real Vandermonde matrix, permitting any number of nodes. -/
def powerProbe (t : Fin m → ℝ) (i : Fin m) (j : Fin n) : ℝ := t i ^ j.val

/-- Any n rows at distinct nodes determine all the signed coordinates. -/
theorem power_probes_full_spark (t : Fin m → ℝ) (ht : Function.Injective t)
    (S : Finset (Fin m)) (hS : n ≤ S.card) : Separates (powerProbe (n := n) t) S := by
  classical
  obtain ⟨e, he⟩ := Function.Embedding.exists_of_card_le_finset (α := Fin n)
    (show Fintype.card (Fin n) ≤ S.card by simpa using hS)
  intro w hw
  let nodes := fun j : Fin n => t (e j)
  have hdet := Matrix.det_vandermonde_ne_zero_iff.mpr (ht.comp e.injective)
  apply Matrix.eq_zero_of_mulVec_eq_zero (M := Matrix.vandermonde nodes) hdet
  funext j
  exact hw (e j) (he ⟨j, rfl⟩)

/-- An explicit optimal roster: 2n−1 different real nodes suffice for the moment-curve probes. -/
theorem power_probes_recover (hn : 0 < n) (hcount : 2*n-1 ≤ m)
    (t : Fin m → ℝ) (ht : Function.Injective t) : Recovers (powerProbe (n := n) t) := by
  apply (recovers_iff_complement _).mpr
  intro S
  by_cases h : n ≤ S.card
  · exact Or.inl (power_probes_full_spark t ht S h)
  · right
    apply power_probes_full_spark t ht
    rw [Finset.card_compl, Fintype.card_fin]
    omega

/-- Integer nodes 0,...,2n−2 give an explicit deterministic exact measurement family. -/
theorem integer_power_probes_recover (hn : 0 < n) :
    Recovers (powerProbe (n := n) (fun i : Fin (2*n-1) => (i.val : ℝ))) := by
  apply power_probes_recover hn le_rfl
  intro i j h
  exact Fin.ext (Nat.cast_injective h)

/-- The criterion identifies the effective tied GLU matrix, including the zero neuron. -/
theorem tied_glu_identifies_matrix_iff {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (p : Fin m → Fin n → ℝ) :
    (∀ w v : Fin n → ℝ, (∀ i, tiedRead ψ w (p i) = tiedRead ψ v (p i)) →
      vecMulVec w w = vecMulVec v v) ↔ ComplementProperty p := by
  simpa only [Recovers, tied_read_eq_square hψ, rank_one_eq_iff_sign] using recovers_iff_complement p

/-- Even if zero neurons are excluded, every short fixed family confounds two genuinely
nonzero tied neurons with different effective matrices. -/
theorem short_family_confounds_nonzero_neurons (hn : 0 < n) (hm : m < 2*n-1)
    {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (p : Fin m → Fin n → ℝ) :
    ∃ w v : Fin n → ℝ, w ≠ 0 ∧ v ≠ 0 ∧ (∀ i, tiedRead ψ w (p i) = tiedRead ψ v (p i)) ∧
      vecMulVec w w ≠ vecMulVec v v := by
  have blind (w : Fin n → ℝ) (hnz : w ≠ 0) (hz : ∀ i, dotProduct (p i) w = 0) :
      ∃ a b : Fin n → ℝ, a ≠ 0 ∧ b ≠ 0 ∧ (∀ i, tiedRead ψ a (p i) = tiedRead ψ b (p i)) ∧
        vecMulVec a a ≠ vecMulVec b b := by
    obtain ⟨j, hj⟩ : ∃ j, w j ≠ 0 := by
      by_contra! hall
      exact hnz (funext hall)
    refine ⟨w, (2 : ℝ) • w, hnz, smul_ne_zero (by norm_num) hnz, ?_, ?_⟩
    · intro i
      simp [tied_read_eq_square hψ, dotProduct_smul, hz]
    · intro h
      rcases (rank_one_eq_iff_sign _ _).mp h with h | h
      all_goals
        have hh := congrFun h j
        simp only [Pi.smul_apply, Pi.neg_apply, smul_eq_mul] at hh
        exact hj (by linarith)
  obtain ⟨w, v, hr, hne, hneg⟩ := short_fixed_family_fails hn hm p
  by_cases hw : w = 0
  · subst w
    refine blind v (Ne.symm hne) fun i => ?_
    have hr' := hr i
    simpa using hr'.symm
  by_cases hv : v = 0
  · subst v
    exact blind w hw fun i => by simpa using hr i
  refine ⟨w, v, hw, hv, fun i => by simpa only [tied_read_eq_square hψ] using hr i, ?_⟩
  exact fun h => ((rank_one_eq_iff_sign _ _).mp h).elim hne hneg

/-- Exact fixed measurement budget for recovering tied real GLU forms. -/
theorem fixed_tied_budget_iff (hn : 0 < n) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    (∃ p : Fin m → Fin n → ℝ, ∀ w v : Fin n → ℝ,
      (∀ i, tiedRead ψ w (p i) = tiedRead ψ v (p i)) → vecMulVec w w = vecMulVec v v) ↔
      2*n-1 ≤ m := by
  constructor
  · rintro ⟨p, h⟩
    by_contra! hm
    obtain ⟨w, v, _, _, hr, hne⟩ := short_family_confounds_nonzero_neurons hn hm hψ p
    exact hne (h w v hr)
  · intro hm
    let t := fun i : Fin m => (i.val : ℝ)
    have ht : Function.Injective t := fun i j h => Fin.ext (Nat.cast_injective h)
    exact ⟨powerProbe t, (tied_glu_identifies_matrix_iff hψ _).mpr
      ((recovers_iff_complement _).mp (power_probes_recover hn hm t ht))⟩

end

end AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval
