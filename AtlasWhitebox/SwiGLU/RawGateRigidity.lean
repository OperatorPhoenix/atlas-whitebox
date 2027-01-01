import AtlasWhitebox.SwiGLU.WeightEquivalence
import AtlasWhitebox.SwiGLU.NativeGateRigidity

/-!
# Raw neurons, occupied gate classes, and finite orientation certificates

A raw neuron contributes its output-times-up linear map times the SiLU of its
gate. A tag records exact equality to one of the two signed representatives of
a common class. The empty tag is the zero gate and still counts toward width.
Output coordinates are kept separately, so a neuron can be invisible in some reads.
-/

namespace AtlasWhitebox.SwiGLU.RawGateRigidity

open VerificationKernel.Mechanics.Recovered.EditGauge WeightEquivalence NativeGateRigidity
open scoped BigOperators
noncomputable section

variable {E C I J K : Type*} [AddCommGroup E] [Module ℝ E]
variable [Fintype C] [Fintype I] [Fintype J]

/-- A class is an exact gate row modulo sign. Positive rescalings retain their magnitude. -/
abbrev Tag (C : Type*) := Option (C × Bool)

def signedGate (g : C → Module.Dual ℝ E) : Tag C → Module.Dual ℝ E
  | none => 0
  | some (i, true) => g i
  | some (i, false) => -g i

/-- Coordinate observable of an ungrouped roster. For a native neuron the atom
is the output coefficient times the up-row linear form. -/
def rawWrite (gate : I → Module.Dual ℝ E) (atom : I → K → Module.Dual ℝ E)
    (x : E) (o : K) : ℝ := ∑ j, atom j o x * silu (gate j x)

def signedAtom (tag : I → Tag C) (atom : I → K → Module.Dual ℝ E)
    (c : C) (b : Bool) (o : K) : Module.Dual ℝ E := by
  classical
  exact ∑ j, if tag j = some (c, b) then atom j o else 0

def unsignedAtom (tag : I → Tag C) (atom : I → K → Module.Dual ℝ E)
    (c : C) (o : K) : Module.Dual ℝ E := by
  classical
  exact ∑ j, if (tag j).map Prod.fst = some c then atom j o else 0

omit [Fintype C] in
private theorem sum_signedAtom (tag : I → Tag C) (atom : I → K → Module.Dual ℝ E) (c : C) (o : K) :
    signedAtom tag atom c true o + signedAtom tag atom c false o = unsignedAtom tag atom c o := by
  classical
  rw [signedAtom, signedAtom, unsignedAtom, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  cases h : tag j with
  | none => simp
  | some p =>
    obtain ⟨a, b⟩ := p
    cases b <;> by_cases ha : a = c <;> simp [ha]

/-- Regroup the actual neuron sum. Arbitrary signed multiplicities are allowed. -/
theorem rawWrite_eq_signedWrite (g : C → Module.Dual ℝ E) (gate : I → Module.Dual ℝ E)
    (tag : I → Tag C) (hgate : ∀ j, gate j = signedGate g (tag j))
    (atom : I → K → Module.Dual ℝ E) (x : E) (o : K) :
    rawWrite gate atom x o = signedWrite g (fun c => signedAtom tag atom c true o)
      (fun c => signedAtom tag atom c false o) x := by
  classical
  simp only [rawWrite, signedWrite, signedAtom, LinearMap.sum_apply, Finset.sum_mul,
    ← Finset.sum_add_distrib]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [hgate]
  cases h : tag j with
  | none => simp [signedGate, silu]
  | some p =>
    obtain ⟨a, b⟩ := p
    cases b <;> simp [signedGate, apply_ite, ite_apply, ite_mul]

/-- Functional equality forces the same aggregate in every unsigned class and output. -/
theorem unsignedAtom_eq_of_rawWrite_eq
    (g : C → Module.Dual ℝ E) (hg : ∀ c, g c ≠ 0)
    (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (u : I → Module.Dual ℝ E) (v : J → Module.Dual ℝ E)
    (t : I → Tag C) (s : J → Tag C)
    (hu : ∀ i, u i = signedGate g (t i)) (hv : ∀ j, v j = signedGate g (s j))
    (A : I → K → Module.Dual ℝ E) (B : J → K → Module.Dual ℝ E)
    (he : ∀ x o, rawWrite u A x o = rawWrite v B x o) :
    ∀ c o, unsignedAtom t A c o = unsignedAtom s B c o := by
  intro c o
  have hobs (x : E) := (rawWrite_eq_signedWrite g u t hu A x o).symm.trans
    ((he x o).trans (rawWrite_eq_signedWrite g v s hv B x o))
  simpa only [sum_signedAtom] using ((signedWrite_eq_iff g _ _ _ _ hg hd).mp hobs).1 c

omit [Fintype C] in
private theorem exists_matching (s : J → Tag C) (B : J → K → Module.Dual ℝ E)
    {c : C} (hne : ∃ o, unsignedAtom s B c o ≠ 0) :
    ∃ j, (s j).map Prod.fst = some c := by
  classical
  by_contra! h
  obtain ⟨o, ho⟩ := hne
  exact ho (by simp [unsignedAtom, h])

/-- Any list of distinct occupied classes injects into the competing neurons.
Both raw representations may have repeated, canceled, zero, or extra classes. -/
theorem occupied_embedding_of_rawWrite_eq {L : Type*} [Fintype L]
    (g : C → Module.Dual ℝ E) (hg : ∀ c, g c ≠ 0)
    (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (u : I → Module.Dual ℝ E) (v : J → Module.Dual ℝ E)
    (t : I → Tag C) (s : J → Tag C)
    (hu : ∀ i, u i = signedGate g (t i)) (hv : ∀ j, v j = signedGate g (s j))
    (A : I → K → Module.Dual ℝ E) (B : J → K → Module.Dual ℝ E)
    (he : ∀ x o, rawWrite u A x o = rawWrite v B x o)
    (r : L ↪ C) (hn : ∀ i, ∃ o, unsignedAtom t A (r i) o ≠ 0) :
    (∃ p : L ↪ J, ∀ i, (s (p i)).map Prod.fst = some (r i)) ∧
      Fintype.card L ≤ Fintype.card J := by
  classical
  have hag := unsignedAtom_eq_of_rawWrite_eq g hg hd u v t s hu hv A B he
  have hmatch (i : L) : ∃ j, (s j).map Prod.fst = some (r i) := by
    apply exists_matching s B
    simpa only [← hag] using hn i
  choose p hp using hmatch
  have hi : Function.Injective p := by
    intro i j hj
    apply r.injective
    exact Option.some.inj ((hp i).symm.trans ((congrArg (fun z => (s z).map Prod.fst) hj).trans (hp j)))
  exact ⟨⟨⟨p, hi⟩, hp⟩, Fintype.card_le_of_injective p hi⟩

/-- The even part of a raw write is its full signed quadratic moment. -/
theorem rawWrite_add_neg (u : I → Module.Dual ℝ E) (A : I → K → Module.Dual ℝ E) (x : E) (o : K) :
    rawWrite u A x o + rawWrite u A (-x) o = ∑ i, A i o x * u i x := by
  simp only [rawWrite, map_neg, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hid (z : ℝ) : silu z - silu (-z) = z := by
    simp only [silu, neg_neg, Real.exp_neg]
    have he := Real.exp_pos z
    field_simp
    ring
  linear_combination (A i o x) * hid (u i x)

omit [Fintype C] in
private theorem unsigned_of_equiv (r : I ↪ C) (e : I ≃ J) (s : J → Tag C)
    (ht : ∀ i, (s (e i)).map Prod.fst = some (r i))
    (B : J → K → Module.Dual ℝ E) (i : I) (o : K) :
    unsignedAtom s B (r i) o = B (e i) o := by
  classical
  unfold unsignedAtom
  rw [← e.sum_comp]
  simp [ht, r.injective.eq_iff]

omit [Fintype C] in
private theorem signedGate_alternative (g : C → Module.Dual ℝ E) {a b : Tag C} {c : C}
    (ha : a.map Prod.fst = some c) (hb : b.map Prod.fst = some c) :
    signedGate g a = signedGate g b ∨ signedGate g a = -signedGate g b := by
  cases a with
  | none => simp at ha
  | some p =>
    obtain ⟨i, bi⟩ := p
    cases b with
    | none => simp at hb
    | some q =>
      obtain ⟨j, bj⟩ := q
      simp only [Option.map_some, Option.some.injEq] at ha hb
      subst i
      subst j
      cases bi <;> cases bj <;> simp [signedGate]

/-- A reference with distinct nonzero unsigned classes and one nonzero atom in
each class attains minimum width. At that width the unsigned class correspondence
is a permutation and identifies the complete atoms in every output coordinate. -/
theorem singleton_matching_of_rawWrite_eq
    (g : C → Module.Dual ℝ E) (hg : ∀ c, g c ≠ 0)
    (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (u : I → Module.Dual ℝ E) (v : J → Module.Dual ℝ E)
    (t : I → Tag C) (s : J → Tag C)
    (hu : ∀ i, u i = signedGate g (t i)) (hv : ∀ j, v j = signedGate g (s j))
    (A : I → K → Module.Dual ℝ E) (B : J → K → Module.Dual ℝ E)
    (he : ∀ x o, rawWrite u A x o = rawWrite v B x o)
    (r : I ↪ C) (ht : ∀ i, (t i).map Prod.fst = some (r i))
    (hn : ∀ i, ∃ o, A i o ≠ 0) :
    Fintype.card I ≤ Fintype.card J ∧ (Fintype.card I = Fintype.card J →
      ∃ e : I ≃ J, ∀ i, (s (e i)).map Prod.fst = some (r i) ∧
        (v (e i) = u i ∨ v (e i) = -u i) ∧ B (e i) = A i) := by
  classical
  have ref (i : I) (o : K) : unsignedAtom t A (r i) o = A i o :=
    unsigned_of_equiv r (Equiv.refl I) t ht A i o
  have hag := unsignedAtom_eq_of_rawWrite_eq g hg hd u v t s hu hv A B he
  obtain ⟨⟨p, hp⟩, hsize⟩ := occupied_embedding_of_rawWrite_eq g hg hd u v t s hu hv A B he r
    (fun i => by simpa only [ref] using hn i)
  refine ⟨hsize, fun hc => ?_⟩
  let e := Equiv.ofBijective p ((Fintype.bijective_iff_injective_and_card p).mpr ⟨p.injective, hc⟩)
  have hs (i : I) : (s (e i)).map Prod.fst = some (r i) := hp i
  refine ⟨e, fun i => ⟨hs i, ?_, funext fun o => ?_⟩⟩
  · rw [hu, hv]
    exact signedGate_alternative g (hs i) (ht i)
  · exact (unsigned_of_equiv r e s hs B i o).symm.trans ((hag (r i) o).symm.trans (ref i o))

/-- A nonsingular cleared minor of the physical quadratic evaluations fixes every
gate orientation in an equivalent minimum-width raw list, alongside every atom. -/
theorem raw_orientation_of_cleared_minor {n : ℕ}
    (g : C → Module.Dual ℝ E) (hg : ∀ c, g c ≠ 0)
    (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (u : Fin n → Module.Dual ℝ E) (v : J → Module.Dual ℝ E)
    (t : Fin n → Tag C) (s : J → Tag C)
    (hu : ∀ i, u i = signedGate g (t i)) (hv : ∀ j, v j = signedGate g (s j))
    (A : Fin n → K → Module.Dual ℝ E) (B : J → K → Module.Dual ℝ E)
    (he : ∀ x o, rawWrite u A x o = rawWrite v B x o)
    (r : Fin n ↪ C) (ht : ∀ i, (t i).map Prod.fst = some (r i)) (hn : ∀ i, ∃ o, A i o ≠ 0)
    (probe : Fin n → E × K) (M : Matrix (Fin n) (Fin n) ℤ) (den : ℝ)
    (hentry : ∀ l i, (M l i : ℝ) = den * (A i (probe l).2 (probe l).1 * u i (probe l).1))
    (p : ℕ) (hm : (M.det : ZMod p) ≠ 0) (hc : n = Fintype.card J) :
    ∃ e : Fin n ≃ J, ∀ i, v (e i) = u i ∧ B (e i) = A i := by
  classical
  obtain ⟨e, h⟩ := (singleton_matching_of_rawWrite_eq g hg hd u v t s hu hv A B he r ht hn).2
    (by simpa using hc)
  let sign (i : Fin n) : ℝ := if v (e i) = u i then 1 else -1
  have hsign (i : Fin n) (x : E) : v (e i) x = sign i * u i x := by
    by_cases hi : v (e i) = u i
    · simp [sign, hi]
    · have hneg := (h i).2.1.resolve_left hi
      simp only [sign, if_neg hi, hneg, LinearMap.neg_apply, neg_one_mul]
  let col (i : Fin n) (k : E × K) := A i k.2 k.1 * u i k.1
  have horient := orientations_of_cleared_minor col probe M den hentry p hm sign (fun k => by
    have mom : (∑ j, B j k.2 k.1 * v j k.1) = ∑ i, A i k.2 k.1 * u i k.1 := by
      simp only [← rawWrite_add_neg, he]
    rw [← e.sum_comp] at mom
    simpa only [col, (h _).2.2, hsign, mul_left_comm (sign _) _ _] using mom)
  refine ⟨e, fun i => ⟨?_, (h i).2.2⟩⟩
  ext x
  rw [hsign, horient, one_mul]

/-- Any two raw rosters admit a common signed labeling. The finite classes are the
actual unordered gate pairs, including both signs in each pair and omitting zero. -/
theorem exists_common_signed_roster (u : I → Module.Dual ℝ E) (v : J → Module.Dual ℝ E) :
    ∃ (classes : Finset (Finset (Module.Dual ℝ E))) (g : classes → Module.Dual ℝ E)
      (t : I → Tag classes) (s : J → Tag classes),
      (∀ c, g c ≠ 0) ∧ (∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j) ∧
      (∀ i, u i = signedGate g (t i)) ∧ (∀ j, v j = signedGate g (s j)) := by
  classical
  let rows := Finset.univ.image u ∪ Finset.univ.image v
  let pair (f : Module.Dual ℝ E) : Finset (Module.Dual ℝ E) := {f, -f}
  let classes := (rows.erase 0).image pair
  have witness (c : classes) : ∃ f ∈ rows.erase 0, pair f = c.val := Finset.mem_image.mp c.property
  choose g hmem hpair using witness
  have hneg (f : Module.Dual ℝ E) : pair (-f) = pair f := by simp [pair, Finset.pair_comm]
  have hd (i j : classes) (hij : i ≠ j) : g i ≠ g j ∧ g i ≠ -g j := by
    constructor
    · intro h
      exact hij (Subtype.ext ((hpair i).symm.trans ((congrArg pair h).trans (hpair j))))
    · intro h
      exact hij (Subtype.ext ((hpair i).symm.trans ((congrArg pair h).trans ((hneg _).trans (hpair j)))))
  have label (f : Module.Dual ℝ E) (hf : f ∈ rows) :
      ∃ a : Tag classes, f = signedGate g a := by
    by_cases h0 : f = 0
    · exact ⟨none, h0⟩
    · let c : classes := ⟨pair f, Finset.mem_image.mpr ⟨f, Finset.mem_erase.mpr ⟨h0,hf⟩, rfl⟩⟩
      have he : pair (g c) = pair f := hpair c
      have h : g c ∈ pair f := he ▸ (show g c ∈ pair (g c) by simp [pair])
      rcases Finset.mem_insert.mp h with hp | hn
      · exact ⟨some (c,true), hp.symm⟩
      · have hh : g c = -f := Finset.mem_singleton.mp hn
        exact ⟨some (c,false), by change f = -g c; rw [hh, neg_neg]⟩
  choose t ht using fun i => label (u i) (Finset.mem_union_left _ (Finset.mem_image_of_mem u (Finset.mem_univ i)))
  choose s hs using fun j => label (v j) (Finset.mem_union_right _ (Finset.mem_image_of_mem v (Finset.mem_univ j)))
  exact ⟨classes, g, t, s, fun c => (Finset.mem_erase.mp (hmem c)).1, hd, ht, hs⟩

omit [Fintype C] [Fintype I] in
private theorem reference_classes (g : C → Module.Dual ℝ E) (u : I → Module.Dual ℝ E)
    (t : I → Tag C) (hu : ∀ i, u i = signedGate g (t i)) (hn : ∀ i, u i ≠ 0)
    (hd : ∀ i j, i ≠ j → u i ≠ u j ∧ u i ≠ -u j) :
    ∃ r : I ↪ C, ∀ i, (t i).map Prod.fst = some (r i) := by
  classical
  have htag (i : I) : ∃ c, (t i).map Prod.fst = some c := by
    cases ht : t i with
    | none => exact False.elim (hn i ((hu i).trans (by rw [ht]; rfl)))
    | some p => exact ⟨p.1, rfl⟩
  choose r hr using htag
  refine ⟨⟨r, ?_⟩, hr⟩
  intro i j he
  by_contra hij
  have := signedGate_alternative g (hr i) ((hr j).trans (congrArg some he.symm))
  rw [← hu, ← hu] at this
  exact this.elim (hd i j hij).1 (hd i j hij).2

/-- Scalar factorizations of the same nonzero full output atom differ by a single
nonzero reciprocal scale. A coordinate at which the down vector vanishes is allowed. -/
theorem rank_one_factor_gauge (d d' : K → ℝ) (l l' : Module.Dual ℝ E)
    (hn : ∃ o, d o • l ≠ 0) (ha : ∀ o, d o • l = d' o • l') :
    ∃ c : ℝ, c ≠ 0 ∧ l' = c • l ∧ ∀ o, d' o = c⁻¹ * d o := by
  obtain ⟨k, hk⟩ := hn
  have hd : d k ≠ 0 := fun h => hk (by simp [h])
  have hd' : d' k ≠ 0 := fun h => hk ((ha k).trans (by simp [h]))
  have hl : l ≠ 0 := fun h => hk (by simp [h])
  have exists_x : ∃ x, l x ≠ 0 := by
    by_contra! h
    exact hl (LinearMap.ext h)
  obtain ⟨x, hx⟩ := exists_x
  let c := (d' k)⁻¹ * d k
  have hc : c ≠ 0 := mul_ne_zero (inv_ne_zero hd') hd
  have hrow : l' = c • l := by
    rw [show c = (d' k)⁻¹ * d k from rfl, ← smul_smul, ha k, inv_smul_smul₀ hd']
  refine ⟨c, hc, hrow, fun o => ?_⟩
  have h := LinearMap.congr_fun (ha o) x
  rw [hrow] at h
  simp only [LinearMap.smul_apply, smul_eq_mul] at h
  rw [← mul_assoc] at h
  have hdscale := mul_right_cancel₀ hx h
  rw [hdscale, mul_left_comm, inv_mul_cancel₀ hc, mul_one]

/-- A test on the raw gate, up and down arrays themselves. In every equivalent
roster the hidden width is at least n. At width n its gates are permuted copies
and its up/down factors are unique up to reciprocal per-neuron scaling. -/
theorem raw_parameters_of_cleared_minor {n : ℕ}
    (u : Fin n → Module.Dual ℝ E) (v : J → Module.Dual ℝ E)
    (a : Fin n → Module.Dual ℝ E) (b : J → Module.Dual ℝ E) (d : Fin n → K → ℝ) (f : J → K → ℝ)
    (hu : ∀ i, u i ≠ 0) (hd : ∀ i j, i ≠ j → u i ≠ u j ∧ u i ≠ -u j)
    (hn : ∀ i, ∃ o, d i o • a i ≠ 0)
    (he : ∀ x o, rawWrite u (fun i k => d i k • a i) x o = rawWrite v (fun j k => f j k • b j) x o)
    (probe : Fin n → E × K) (M : Matrix (Fin n) (Fin n) ℤ) (den : ℝ)
    (hentry : ∀ l i, (M l i : ℝ) = den * (d i (probe l).2 * a i (probe l).1 * u i (probe l).1))
    (p : ℕ) (hm : (M.det : ZMod p) ≠ 0) :
    n ≤ Fintype.card J ∧ (n = Fintype.card J → ∃ e : Fin n ≃ J, ∀ i,
      v (e i) = u i ∧ ∃ c : ℝ, c ≠ 0 ∧ b (e i) = c • a i ∧ ∀ o, f (e i) o = c⁻¹ * d i o) := by
  classical
  obtain ⟨classes, g, t, s, hg, hgd, hut, hvs⟩ := exists_common_signed_roster u v
  obtain ⟨r, hrt⟩ := reference_classes g u t hut hu hd
  let A (i : Fin n) (o : K) := d i o • a i
  let B (j : J) (o : K) := f j o • b j
  have hmatch := singleton_matching_of_rawWrite_eq g hg hgd u v t s hut hvs A B he r hrt hn
  refine ⟨by simpa using hmatch.1, fun hc => ?_⟩
  obtain ⟨e, hem⟩ := raw_orientation_of_cleared_minor g hg hgd u v t s hut hvs A B he r hrt hn
    probe M den hentry p hm hc
  refine ⟨e, fun i => ⟨(hem i).1, ?_⟩⟩
  exact rank_one_factor_gauge (d i) (f (e i)) (a i) (b (e i)) (hn i)
    (fun o => congrFun (hem i).2.symm o)

end
end AtlasWhitebox.SwiGLU.RawGateRigidity
