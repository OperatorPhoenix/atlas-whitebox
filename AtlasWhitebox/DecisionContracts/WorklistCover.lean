import Mathlib

set_option linter.all false

/-!
# Worklist Closure & Honest-Refusal Loop (promoted from `AtlasWhitebox/Opus/AUD6_LoopAdv.lean`)

One program, `lrun`, that composes the break lane's two repairs and closes the gaps it left open:

* regions are FINITE SETS of atoms (`Finset X`; an atom is a binary32 point for the READ, or a resolution cell
  for the PHYSICS), and the declared size is tied to the region from above (`hsize`), so the price is a price
  in region cardinalities (break B2 closed);
* `discharge` carries the claim on its region and a covering split child carries its claim back to the parent
  (break R1: B2 and B3 cannot be built with a false claim);
* refusals are of two kinds. A REFUTATION carries an original atom where the claim fails; it is ABSOLUTE and can
  never be overturned by learning (`refutation_stable`). A RELATIVE refusal carries a nonempty BLAME SET of
  causes (the seven types plus the region's own variation: a singleton is a decided type, a larger set is the
  roadmap's "undecided decomposition") and a witness relative to the current knowledge;
* every relative refusal is HONEST: its witness entails that the library holds no certificate for the obligation
  under that knowledge (`honest`); a refuse-everything loop therefore forces an empty library (break B1 closed);
* at every learned fact `f` the loop requeues exactly the pending refusals whose FOOTPRINT holds `f`; under the
  locality premise (an attempt's refusal is unchanged by a fact outside its footprint) every returned refusal is
  CURRENT and HONEST under the final knowledge (`lrun_closed`, `lrun_honest`; break R2 restricted to A(f));
* the loop counts its own attempts, and the count is bounded by the CLOSURE PRICE
  Φ = (L+2)·qw(queue) + (L+1)·qw(pending) + R·tri(L), L = |F| − |K| unlearned facts (`lrun_price`): closure costs a
  factor (L+2) on the queue and a term quadratic in L, against the derive lane's linear Ψ₀ without closure.

Planted both ways: the break lane's stale-refusal problem with the footprint holding the fact closes with no
refusal (`fp_closed`); with an empty footprint the locality premise fails (`fp_empty_not_local`) and the loop
returns a stale refusal (`fp_empty_stale`).
-/

universe u v w

namespace A13Opus.LoopFinal

inductive Ty
  | lostObserver | infeasibleLift | unsupportedAlgebra | weakSupport | normalizationSlack | nativeWidth
  | missingSuccessor
  deriving DecidableEq

/-- A cause a relative refusal may be blamed on: one of the seven proof types, or the region's own variation
(the source reserve), which is not a proof failure. -/
inductive Cause
  | ty (t : Ty)
  | variation
  deriving DecidableEq

section Loop
variable {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]

def qw (size : O → ℕ) (q : List O) : ℕ := (q.map fun o => 2 * size o + 1).sum

theorem qw_nil (size : O → ℕ) : qw size [] = 0 := by simp [qw]

theorem qw_cons (size : O → ℕ) (o : O) (q : List O) :
    qw size (o :: q) = 2 * size o + 1 + qw size q := by
  simp [qw]

theorem qw_append (size : O → ℕ) (p q : List O) : qw size (p ++ q) = qw size p + qw size q := by
  simp [qw, List.sum_append]

theorem sum_two_mul_add_one (size : O → ℕ) (cs : List O) :
    (cs.map fun c => 2 * size c + 1).sum = 2 * (cs.map size).sum + cs.length := by
  induction cs with
  | nil => simp
  | cons c cs ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; ring

theorem sum_add_one (size : O → ℕ) (cs : List O) :
    (cs.map fun c => size c + 1).sum = (cs.map size).sum + cs.length := by
  induction cs with
  | nil => simp
  | cons c cs ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; ring

theorem split_lowers (size : O → ℕ) (o : O) (cs : List O) (h2 : 2 ≤ cs.length)
    (hsz : (cs.map fun c => size c + 1).sum ≤ size o + 1) :
    qw size cs < 2 * size o + 1 := by
  unfold qw
  rw [sum_two_mul_add_one]
  rw [sum_add_one] at hsz
  omega

theorem qw_filter (size : O → ℕ) (p : O → Bool) (l : List O) :
    qw size (l.filter p) + qw size (l.filter (fun x => !p x)) = qw size l := by
  induction l with
  | nil => simp [qw]
  | cons a l ih =>
    cases h : p a <;> simp [List.filter_cons, h, qw_cons] <;> omega

/-- What an owner's attempt returns. -/
inductive LOutcome (region : O → Finset X) (size : O → ℕ) (R : ℕ) (Claim : O → X → Prop)
    (Fails : Finset Cause → O → Finset F → Prop) (K : Finset F) (o : O) : Type (max u v w)
  | discharge (law : ℕ) (hc : ∀ x ∈ region o, Claim o x)
  | refute (x : X) (hx : x ∈ region o) (hn : ¬ Claim o x)
  | refuse (cs : Finset Cause) (hne : cs.Nonempty) (w : Fails cs o K)
  | split (ch : List O) (h2 : 2 ≤ ch.length)
      (hsz : (ch.map fun c => size c + 1).sum ≤ size o + 1)
      (hcover : ∀ x ∈ region o, ∃ c ∈ ch, x ∈ region c ∧ (Claim c x → Claim o x))
  | learn (f : F) (hf : f ∉ K) (requeue : List O) (hmem : o ∈ requeue) (hR : qw size requeue ≤ R)
  /-- The owner's own resource bound saturated (an attempt that would not return in its budget). It carries
  nothing: it is never a refusal, a refutation or an impossibility. -/
  | exhaust

/-- A terminal status: a discharge with its claim, a refutation at an atom, or an owner's resource exit. -/
inductive LResult (region : O → Finset X) (Claim : O → X → Prop) (o : O) : Type w
  | discharged (law : ℕ) (hc : ∀ x ∈ region o, Claim o x)
  | refuted (x : X) (hx : x ∈ region o) (hn : ¬ Claim o x)
  | exhausted

/-- The declared problem. `cert K o` is "the library holds a certificate for `o` under knowledge `K`";
`honest` says a relative refusal's witness entails that no such certificate exists. -/
structure LProblem (O : Type u) (F : Type v) (X : Type w) [DecidableEq F] [Fintype F] where
  region : O → Finset X
  size : O → ℕ
  hsize : ∀ o, size o + 1 ≤ (region o).card
  Claim : O → X → Prop
  Fails : Finset Cause → O → Finset F → Prop
  cert : Finset F → O → Prop
  cert_sound : ∀ K o, cert K o → ∀ x ∈ region o, Claim o x
  honest : ∀ cs o K, Fails cs o K → ¬ cert K o
  fp : O → Finset F
  R : ℕ
  attempt : (K : Finset F) → (o : O) → LOutcome region size R Claim Fails K o

def IsRefuse {region : O → Finset X} {size : O → ℕ} {R : ℕ} {Claim : O → X → Prop}
    {Fails : Finset Cause → O → Finset F → Prop} {K : Finset F} {o : O} :
    LOutcome region size R Claim Fails K o → Prop
  | .refuse _ _ _ => True
  | _ => False

/-- A relative refusal's witness is recoverable from `IsRefuse`. -/
theorem isRefuse_witness {region : O → Finset X} {size : O → ℕ} {R : ℕ} {Claim : O → X → Prop}
    {Fails : Finset Cause → O → Finset F → Prop} {K : Finset F} {o : O}
    (a : LOutcome region size R Claim Fails K o) (h : IsRefuse a) :
    ∃ cs, cs.Nonempty ∧ Fails cs o K := by
  cases a with
  | refuse cs hne w => exact ⟨cs, hne, w⟩
  | discharge => exact absurd h (by simp [IsRefuse])
  | refute => exact absurd h (by simp [IsRefuse])
  | split => exact absurd h (by simp [IsRefuse])
  | learn => exact absurd h (by simp [IsRefuse])
  | exhaust => exact absurd h (by simp [IsRefuse])

/-- Is the obligation affected by the fact `f` (does its footprint hold `f`)? -/
def aff (P : LProblem O F X) (f : F) (o : O) : Bool := decide (f ∈ P.fp o)

/-- The pending refusals a learned fact requeues (its footprint holds the fact), and those it leaves pending. -/
def keepAff (P : LProblem O F X) (f : F) (l : List O) : List O := l.filter (aff P f)

def dropAff (P : LProblem O F X) (f : F) (l : List O) : List O := l.filter (fun o' => !aff P f o')

theorem qw_keep_drop (P : LProblem O F X) (f : F) (l : List O) :
    qw P.size (keepAff P f l) + qw P.size (dropAff P f l) = qw P.size l :=
  qw_filter P.size (aff P f) l

/-- LOCALITY: a fact outside an obligation's footprint does not change its refusal. -/
def Local (P : LProblem O F X) : Prop :=
  ∀ (K : Finset F) (o : O) (f : F), f ∉ P.fp o → IsRefuse (P.attempt K o) →
    IsRefuse (P.attempt (insert f K) o)

/-- THE CLOSED LOOP. State: knowledge, queue, pending relative refusals. Output: final knowledge, terminal
statuses (discharges and refutations), the pending refusals at the end, and the number of attempts made. -/
def lrun (P : LProblem O F X) : (K : Finset F) → (q : List O) → (pend : List O) →
    Finset F × List (Σ o : O, LResult P.region P.Claim o) × List O × ℕ
  | K, [], pend => (K, [], pend, 0)
  | K, o :: rest, pend =>
    match P.attempt K o with
    | .discharge l hc =>
        let r := lrun P K rest pend
        (r.1, ⟨o, .discharged l hc⟩ :: r.2.1, r.2.2.1, r.2.2.2 + 1)
    | .refute x hx hn =>
        let r := lrun P K rest pend
        (r.1, ⟨o, .refuted x hx hn⟩ :: r.2.1, r.2.2.1, r.2.2.2 + 1)
    | .refuse _ _ _ =>
        let r := lrun P K rest (o :: pend)
        (r.1, r.2.1, r.2.2.1, r.2.2.2 + 1)
    | .split ch h2 hsz _ =>
        let r := lrun P K (ch ++ rest) pend
        (r.1, r.2.1, r.2.2.1, r.2.2.2 + 1)
    | .learn f hf req _ _ =>
        let r := lrun P (insert f K) (req ++ keepAff P f pend ++ rest) (dropAff P f pend)
        (r.1, r.2.1, r.2.2.1, r.2.2.2 + 1)
    | .exhaust =>
        let r := lrun P K rest pend
        (r.1, ⟨o, .exhausted⟩ :: r.2.1, r.2.2.1, r.2.2.2 + 1)
termination_by K q pend => (Fintype.card F - K.card, qw P.size q)
decreasing_by
  all_goals first
    | exact Prod.Lex.right _ (by rw [qw_cons]; omega)
    | exact Prod.Lex.right _ (by
        rw [qw_cons, qw_append]
        have := split_lowers P.size o ch h2 hsz
        omega)
    | exact Prod.Lex.left _ _ (by
        have h1 := Finset.card_lt_univ_of_notMem hf
        rw [Finset.card_insert_of_notMem hf]
        omega)

/-- COVERAGE WITH CLAIM-BACK: every atom of every queued or pending obligation lies in a terminal status or in a
final pending refusal whose claim implies the original obligation's claim at that atom. -/
theorem lrun_covers (P : LProblem O F X) (K : Finset F) (q pend : List O) :
    ∀ o, (o ∈ q ∨ o ∈ pend) → ∀ x ∈ P.region o,
      (∃ e ∈ (lrun P K q pend).2.1, x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o x)) ∨
      (∃ o' ∈ (lrun P K q pend).2.2.1, x ∈ P.region o' ∧ (P.Claim o' x → P.Claim o x)) := by
  fun_induction lrun P K q pend with
  | case1 K pend =>
    intro o ho x hx
    rcases ho with h | h
    · simp at h
    · exact Or.inr ⟨o, h, hx, id⟩
  | case2 K o rest pend l hc hA r ih =>
    intro o' ho' x hx
    have lift : ∀ o₀, (o₀ ∈ rest ∨ o₀ ∈ pend) → x ∈ P.region o₀ →
        (∃ e ∈ (⟨o, .discharged l hc⟩ :: r.2.1 : List (Σ o : O, LResult P.region P.Claim o)),
          x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o₀ x)) ∨
        (∃ o'' ∈ r.2.2.1, x ∈ P.region o'' ∧ (P.Claim o'' x → P.Claim o₀ x)) := by
      intro o₀ h₀ hx₀
      rcases ih o₀ h₀ x hx₀ with ⟨e, he, h1, h2⟩ | ⟨o'', he, h1, h2⟩
      · exact Or.inl ⟨e, List.mem_cons_of_mem _ he, h1, h2⟩
      · exact Or.inr ⟨o'', he, h1, h2⟩
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        exact Or.inl ⟨⟨_, .discharged l hc⟩, List.mem_cons_self .., hx, id⟩
      · exact lift o' (Or.inl h) hx
    · exact lift o' (Or.inr h) hx
  | case3 K o rest pend y hy hn hA r ih =>
    intro o' ho' x hx
    have lift : ∀ o₀, (o₀ ∈ rest ∨ o₀ ∈ pend) → x ∈ P.region o₀ →
        (∃ e ∈ (⟨o, .refuted y hy hn⟩ :: r.2.1 : List (Σ o : O, LResult P.region P.Claim o)),
          x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o₀ x)) ∨
        (∃ o'' ∈ r.2.2.1, x ∈ P.region o'' ∧ (P.Claim o'' x → P.Claim o₀ x)) := by
      intro o₀ h₀ hx₀
      rcases ih o₀ h₀ x hx₀ with ⟨e, he, h1, h2⟩ | ⟨o'', he, h1, h2⟩
      · exact Or.inl ⟨e, List.mem_cons_of_mem _ he, h1, h2⟩
      · exact Or.inr ⟨o'', he, h1, h2⟩
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        exact Or.inl ⟨⟨_, .refuted y hy hn⟩, List.mem_cons_self .., hx, id⟩
      · exact lift o' (Or.inl h) hx
    · exact lift o' (Or.inr h) hx
  | case4 K o rest pend cs hne wf hA r ih =>
    intro o' ho' x hx
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        exact ih _ (Or.inr (List.mem_cons_self ..)) x hx
      · exact ih o' (Or.inl h) x hx
    · exact ih o' (Or.inr (List.mem_cons_of_mem _ h)) x hx
  | case5 K o rest pend ch h2 hsz hcover hA r ih =>
    intro o' ho' x hx
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        obtain ⟨c, hc, hxc, hcl⟩ := hcover x hx
        rcases ih c (Or.inl (List.mem_append_left _ hc)) x hxc with ⟨e, he, h1, h2⟩ | ⟨o'', he, h1, h2⟩
        · exact Or.inl ⟨e, he, h1, fun h => hcl (h2 h)⟩
        · exact Or.inr ⟨o'', he, h1, fun h => hcl (h2 h)⟩
      · exact ih o' (Or.inl (List.mem_append_right _ h)) x hx
    · exact ih o' (Or.inr h) x hx
  | case6 K o rest pend f hf req hmem hR hA r ih =>
    intro o' ho' x hx
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        exact ih _ (Or.inl (List.mem_append_left _ (List.mem_append_left _ hmem))) x hx
      · exact ih o' (Or.inl (List.mem_append_right _ h)) x hx
    · by_cases ha : aff P f o' = true
      · have hk : o' ∈ keepAff P f pend := List.mem_filter.mpr ⟨h, ha⟩
        exact ih o' (Or.inl (List.mem_append_left _ (List.mem_append_right _ hk))) x hx
      · have ha' : (!aff P f o') = true := by simpa using ha
        have hd : o' ∈ dropAff P f pend := List.mem_filter.mpr ⟨h, ha'⟩
        exact ih o' (Or.inr hd) x hx

  | case7 K o rest pend hA r ih =>
    intro o' ho' x hx
    have lift : ∀ o₀, (o₀ ∈ rest ∨ o₀ ∈ pend) → x ∈ P.region o₀ →
        (∃ e ∈ (⟨o, .exhausted⟩ :: r.2.1 : List (Σ o : O, LResult P.region P.Claim o)),
          x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o₀ x)) ∨
        (∃ o'' ∈ r.2.2.1, x ∈ P.region o'' ∧ (P.Claim o'' x → P.Claim o₀ x)) := by
      intro o₀ h₀ hx₀
      rcases ih o₀ h₀ x hx₀ with ⟨e, he, h1, h2⟩ | ⟨o'', he, h1, h2⟩
      · exact Or.inl ⟨e, List.mem_cons_of_mem _ he, h1, h2⟩
      · exact Or.inr ⟨o'', he, h1, h2⟩
    rcases ho' with h | h
    · rcases List.mem_cons.mp h with h | h
      · subst h
        exact Or.inl ⟨⟨_, .exhausted⟩, List.mem_cons_self .., hx, id⟩
      · exact lift o' (Or.inl h) hx
    · exact lift o' (Or.inr h) hx

/-- CLOSURE: under locality, every pending refusal the loop returns is CURRENT under the final knowledge. -/
theorem lrun_closed (P : LProblem O F X) (hloc : Local P) (K : Finset F) (q pend : List O)
    (hp : ∀ o ∈ pend, IsRefuse (P.attempt K o)) :
    ∀ o ∈ (lrun P K q pend).2.2.1, IsRefuse (P.attempt (lrun P K q pend).1 o) := by
  fun_induction lrun P K q pend with
  | case1 K pend => exact hp
  | case2 K o rest pend l hc hA r ih => exact ih hp
  | case3 K o rest pend y hy hn hA r ih => exact ih hp
  | case4 K o rest pend cs hne wf hA r ih =>
    apply ih
    intro o' ho'
    rcases List.mem_cons.mp ho' with h | h
    · subst h; rw [hA]; trivial
    · exact hp o' h
  | case5 K o rest pend ch h2 hsz hcover hA r ih => exact ih hp
  | case6 K o rest pend f hf req hmem hR hA r ih =>
    apply ih
    intro o' ho'
    have ho'' : o' ∈ pend.filter (fun o' => !aff P f o') := ho'
    obtain ⟨hin, hna⟩ := List.mem_filter.mp ho''
    have hnot : f ∉ P.fp o' := by simpa [aff] using hna
    exact hloc K o' f hnot (hp o' hin)
  | case7 K o rest pend hA r ih => exact ih hp

/-- THE REPAIRED THEOREM. From an empty pending list, every atom of every queued obligation is PROVED for that
obligation, or lies in a REFUTED obligation's region (an absolute status with its own failing atom), or lies in a
pending refusal that is CURRENT and HONEST under the final knowledge: its attempt refuses there, with a nonempty
blame set and a witness, and the library holds no certificate for it there. -/
theorem lrun_sound_closed (P : LProblem O F X) (hloc : Local P) (K : Finset F) (q : List O) :
    ∀ o ∈ q, ∀ x ∈ P.region o, P.Claim o x ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ e.2 = LResult.exhausted) ∨
      (∃ o' ∈ (lrun P K q []).2.2.1, x ∈ P.region o' ∧ IsRefuse (P.attempt (lrun P K q []).1 o') ∧
        (∃ cs, cs.Nonempty ∧ P.Fails cs o' (lrun P K q []).1) ∧ ¬ P.cert (lrun P K q []).1 o') := by
  intro o ho x hx
  rcases lrun_covers P K q [] o (Or.inl ho) x hx with ⟨⟨o₁, r⟩, he, hxe, hcl⟩ | ⟨o', hp, hxo, _⟩
  · cases r with
    | discharged l hc => exact Or.inl (hcl (hc x hxe))
    | refuted y hy hn => exact Or.inr (Or.inl ⟨⟨o₁, .refuted y hy hn⟩, he, hxe, y, hy, hn, rfl⟩)
    | exhausted => exact Or.inr (Or.inr (Or.inl ⟨⟨o₁, .exhausted⟩, he, hxe, rfl⟩))
  · have hcur := lrun_closed P hloc K q [] (by simp) o' hp
    obtain ⟨cs, hne, w⟩ := isRefuse_witness _ hcur
    exact Or.inr (Or.inr (Or.inr ⟨o', hp, hxo, hcur, ⟨cs, hne, w⟩, P.honest cs o' _ w⟩))

/-- A refutation is absolute: no knowledge ever discharges an obligation with a failing atom. -/
theorem refutation_stable (P : LProblem O F X) (o : O) (h : ∃ x ∈ P.region o, ¬ P.Claim o x) :
    ∀ (K : Finset F) (l : ℕ) (hc : ∀ x ∈ P.region o, P.Claim o x), False := by
  obtain ⟨x, hx, hn⟩ := h
  intro _ _ hc
  exact hn (hc x hx)

/-- A loop that refuses every obligation under every knowledge forces an empty library: its refusals are honest. -/
theorem refuseAll_empty_library (P : LProblem O F X) (h : ∀ K o, IsRefuse (P.attempt K o)) :
    ∀ K o, ¬ P.cert K o := by
  intro K o
  obtain ⟨cs, _, w⟩ := isRefuse_witness _ (h K o)
  exact P.honest cs o K w

def IsExhaust {region : O → Finset X} {size : O → ℕ} {R : ℕ} {Claim : O → X → Prop}
    {Fails : Finset Cause → O → Finset F → Prop} {K : Finset F} {o : O} :
    LOutcome region size R Claim Fails K o → Prop
  | .exhaust => True
  | _ => False

def IsExhausted {region : O → Finset X} {Claim : O → X → Prop} {o : O} : LResult region Claim o → Prop
  | .exhausted => True
  | _ => False

/-- TOTAL OWNERS EMIT NO RESOURCE EXIT: if no attempt ever saturates its own budget, no terminal is exhausted. -/
theorem lrun_no_exhaust (P : LProblem O F X) (htot : ∀ K o, ¬ IsExhaust (P.attempt K o))
    (K : Finset F) (q pend : List O) : ∀ e ∈ (lrun P K q pend).2.1, ¬ IsExhausted e.2 := by
  fun_induction lrun P K q pend with
  | case1 K pend => simp
  | case2 K o rest pend l hc hA r ih =>
    intro e he
    rcases List.mem_cons.mp he with h | h
    · subst h; simp [IsExhausted]
    · exact ih e h
  | case3 K o rest pend y hy hn hA r ih =>
    intro e he
    rcases List.mem_cons.mp he with h | h
    · subst h; simp [IsExhausted]
    · exact ih e h
  | case4 K o rest pend cs hne wf hA r ih => exact ih
  | case5 K o rest pend ch h2 hsz hcover hA r ih => exact ih
  | case6 K o rest pend f hf req hmem hR hA r ih => exact ih
  | case7 K o rest pend hA r ih =>
    exact absurd (by rw [hA]; trivial) (htot K o)

/-! ### The closure price -/

def tri : ℕ → ℕ
  | 0 => 0
  | n + 1 => tri n + (n + 2)

/-- The closure potential. -/
def Φ (P : LProblem O F X) (K : Finset F) (q pend : List O) : ℕ :=
  (Fintype.card F - K.card + 2) * qw P.size q + (Fintype.card F - K.card + 1) * qw P.size pend +
    P.R * tri (Fintype.card F - K.card)

theorem step_head (L w a p R t : ℕ) (hw : 1 ≤ w) :
    (L + 2) * a + (L + 1) * p + R * t + 1 ≤ (L + 2) * (w + a) + (L + 1) * p + R * t := by
  nlinarith

theorem step_refuse (L w a p R t : ℕ) (hw : 1 ≤ w) :
    (L + 2) * a + (L + 1) * (w + p) + R * t + 1 ≤ (L + 2) * (w + a) + (L + 1) * p + R * t := by
  nlinarith

theorem step_split (L w c a p R t : ℕ) (hc : c < w) :
    (L + 2) * (c + a) + (L + 1) * p + R * t + 1 ≤ (L + 2) * (w + a) + (L + 1) * p + R * t := by
  nlinarith

theorem step_learn (L w a pa pb qr R : ℕ) (hw : 1 ≤ w) (ha : a ≤ R) (t : ℕ) :
    (L + 2) * (a + pa + qr) + (L + 1) * pb + R * t + 1 ≤
      (L + 1 + 2) * (w + qr) + (L + 1 + 1) * (pa + pb) + R * (t + (L + 2)) := by
  have hmul : (L + 2) * a ≤ (L + 2) * R := Nat.mul_le_mul_left _ ha
  nlinarith

/-- THE CLOSURE PRICE: the loop's own attempt count is at most Φ of its start state. -/
theorem lrun_price (P : LProblem O F X) (K : Finset F) (q pend : List O) :
    (lrun P K q pend).2.2.2 ≤ Φ P K q pend := by
  fun_induction lrun P K q pend with
  | case1 K pend => simp
  | case2 K o rest pend l hc hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    unfold Φ
    rw [qw_cons]
    linarith [step_head (Fintype.card F - K.card) (2 * P.size o + 1) (qw P.size rest) (qw P.size pend) P.R
      (tri (Fintype.card F - K.card)) (by omega)]
  | case3 K o rest pend y hy hn hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    unfold Φ
    rw [qw_cons]
    linarith [step_head (Fintype.card F - K.card) (2 * P.size o + 1) (qw P.size rest) (qw P.size pend) P.R
      (tri (Fintype.card F - K.card)) (by omega)]
  | case4 K o rest pend cs hne wf hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    unfold Φ
    simp only [qw_cons]
    linarith [step_refuse (Fintype.card F - K.card) (2 * P.size o + 1) (qw P.size rest) (qw P.size pend) P.R
      (tri (Fintype.card F - K.card)) (by omega)]
  | case5 K o rest pend ch h2 hsz hcover hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    have hlow := split_lowers P.size o ch h2 hsz
    unfold Φ
    rw [qw_append, qw_cons]
    linarith [step_split (Fintype.card F - K.card) (2 * P.size o + 1) (qw P.size ch) (qw P.size rest)
      (qw P.size pend) P.R (tri (Fintype.card F - K.card)) hlow]
  | case6 K o rest pend f hf req hmem hR hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    have h1 := Finset.card_lt_univ_of_notMem hf
    have hc := Finset.card_insert_of_notMem hf
    obtain ⟨L, hL⟩ : ∃ L, Fintype.card F - K.card = L + 1 := ⟨Fintype.card F - K.card - 1, by omega⟩
    have hL' : Fintype.card F - (insert f K).card = L := by rw [hc]; omega
    have hsplit := qw_keep_drop P f pend
    have hstep := step_learn L (2 * P.size o + 1) (qw P.size req) (qw P.size (keepAff P f pend))
      (qw P.size (dropAff P f pend)) (qw P.size rest) P.R (by omega) hR (tri L)
    unfold Φ
    rw [hL', hL, qw_cons, qw_append, qw_append, ← hsplit]
    simp only [tri]
    linarith
  | case7 K o rest pend hA r ih =>
    refine le_trans (Nat.add_le_add_right ih 1) ?_
    unfold Φ
    rw [qw_cons]
    linarith [step_head (Fintype.card F - K.card) (2 * P.size o + 1) (qw P.size rest) (qw P.size pend) P.R
      (tri (Fintype.card F - K.card)) (by omega)]

/-- The price in region cardinalities: the queue weight is at most twice the regions' total size. -/
theorem qw_le_card (P : LProblem O F X) (q : List O) :
    qw P.size q + q.length ≤ 2 * (q.map fun o => (P.region o).card).sum := by
  induction q with
  | nil => simp [qw]
  | cons o q ih =>
    rw [qw_cons]
    have := P.hsize o
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    omega

end Loop

/-! ### Planted both ways: the footprint premise is load-bearing -/

inductive Ob | a | b
  deriving DecidableEq

def regionU : Ob → Finset ℕ := fun _ => {0}

def attemptFP (K : Finset Unit) : (o : Ob) →
    LOutcome regionU (fun _ => 0) 1 (fun _ _ => True) (fun _ _ K => () ∉ K) K o
  | .a => if h : () ∈ K then .discharge 0 (fun _ _ => trivial)
      else .refuse {Cause.ty .weakSupport} (by simp) h
  | .b => if h : () ∈ K then .discharge 0 (fun _ _ => trivial) else .learn () h [.b] (by simp) (by simp [qw])

/-- The derive lane's stale-refusal problem, with honest refusals (a refusal says the fact is not yet known, and
the library certifies exactly when it is) and a footprint parameter. -/
def twoFP (fpa : Finset Unit) : LProblem Ob Unit ℕ where
  region := regionU
  size := fun _ => 0
  hsize := by intro o; simp [regionU]
  Claim := fun _ _ => True
  Fails := fun _ _ K => () ∉ K
  cert := fun K _ => () ∈ K
  cert_sound := by intro _ _ _ _ _; trivial
  honest := by intro _ _ _ h; exact h
  fp := fun o => match o with | .a => fpa | .b => {()}
  R := 1
  attempt := attemptFP

theorem fp_closed : (lrun (twoFP {()}) ∅ [.a, .b] []).2.2.1 = [] := by
  simp [lrun.eq_1, lrun.eq_2, twoFP, attemptFP, aff, keepAff, dropAff]

theorem fp_local : Local (twoFP {()}) := by
  intro K o f hf _
  cases o with
  | a => exact absurd (Finset.mem_singleton_self ()) (by simpa [twoFP] using hf)
  | b => exact absurd (Finset.mem_singleton_self ()) (by simpa [twoFP] using hf)

theorem fp_empty_stale :
    (lrun (twoFP ∅) ∅ [.a, .b] []).2.2.1 = [.a] ∧
      ¬ IsRefuse ((twoFP ∅).attempt (lrun (twoFP ∅) ∅ [.a, .b] []).1 .a) := by
  constructor
  · simp [lrun.eq_1, lrun.eq_2, twoFP, attemptFP, aff, keepAff, dropAff]
  · simp [lrun.eq_1, lrun.eq_2, twoFP, attemptFP, aff, keepAff, dropAff, IsRefuse]

theorem fp_empty_not_local : ¬ Local (twoFP ∅) := by
  intro h
  have h1 := h ∅ .a () (by simp [twoFP]) (by simp [twoFP, attemptFP, IsRefuse])
  simp [twoFP, attemptFP, IsRefuse] at h1

/-! ### The linear budget does not bound the closing loop (against BREAK §9's "a budget of Ψ₀ attempts suffices") -/

inductive Ob4 | a1 | a2 | c1 | c2
  deriving DecidableEq

def regionU4 : Ob4 → Finset ℕ := fun _ => {0}

def attempt4 (K : Finset Bool) : (o : Ob4) →
    LOutcome regionU4 (fun _ => 0) 1 (fun _ _ => True) (fun _ _ _ => True) K o
  | .a1 => .refuse {Cause.variation} (by simp) trivial
  | .a2 => .refuse {Cause.variation} (by simp) trivial
  | .c1 => if h : true ∈ K then .discharge 0 (fun _ _ => trivial) else .learn true h [.c1] (by simp) (by simp [qw])
  | .c2 => if h : false ∈ K then .discharge 0 (fun _ _ => trivial) else .learn false h [.c2] (by simp) (by simp [qw])

/-- Two refusals that stay refused, two learners that each learn one fact; the refusals' footprints hold both facts. -/
def four : LProblem Ob4 Bool ℕ where
  region := regionU4
  size := fun _ => 0
  hsize := by intro o; simp [regionU4]
  Claim := fun _ _ => True
  Fails := fun _ _ _ => True
  cert := fun _ _ => False
  cert_sound := by intro _ _ h; exact h.elim
  honest := by intro _ _ _ _ h; exact h
  fp := fun _ => {true, false}
  R := 1
  attempt := attempt4

/-- The closing loop makes 10 attempts, while the linear budget (R+1)·|F| + qw(q₀) of the non-closing loop is 8; the
closure price Φ (here 21) bounds it, as `lrun_price` says. -/
theorem closure_exceeds_linear :
    (lrun four ∅ [.a1, .a2, .c1, .c2] []).2.2.2 = 10 ∧
      (four.R + 1) * (Fintype.card Bool - (∅ : Finset Bool).card) + qw four.size [.a1, .a2, .c1, .c2] = 8 ∧
      Φ four ∅ [.a1, .a2, .c1, .c2] [] = 21 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [lrun.eq_1, lrun.eq_2, four, attempt4, aff, keepAff, dropAff]
  · simp [four, qw]
  · simp [Φ, four, qw, tri]

end A13Opus.LoopFinal


/-! # AUD_6 (A13-Opus wave 2, audit): adversaries against LOOP FINAL S4 `lrun_sound_closed`, and the repaired statement.

(A) The first disjunct of `lrun_sound_closed` is `P.Claim o x`, the TRUTH of the claim, not that the loop proved it. On a
    problem whose claims are all true the conclusion holds with no use of the loop, of locality or of honesty.
(B) A LAZY owner (every attempt is `exhaust`) with a library that certifies EVERY obligation is local, and the theorem
    holds; every terminal is a resource exit while the library certifies the obligation under the final knowledge.
    So S4 does not give FULL-4's "every obligation discharged or carrying a typed refusal": S7's totality is needed.
(C) The repaired statement: the first disjunct becomes "x lies in a DISCHARGED obligation's region whose claim implies
    the original claim at x" (from `lrun_covers`, already in the file), and with S7's totality premise the resource-exit
    disjunct vanishes: every atom is discharged, refuted or in a current honest refusal.
-/

namespace A13Opus.AUD6

open A13Opus.LoopFinal

section Adv
variable {O : Type u} {F : Type v} {X : Type w} [DecidableEq F] [Fintype F]

/-- (A) On true claims the conclusion of `lrun_sound_closed` holds without the loop. -/
theorem sound_closed_of_true (P : LProblem O F X) (K : Finset F) (q : List O)
    (hT : ∀ o x, x ∈ P.region o → P.Claim o x) :
    ∀ o ∈ q, ∀ x ∈ P.region o, P.Claim o x ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ e.2 = LResult.exhausted) ∨
      (∃ o' ∈ (lrun P K q []).2.2.1, x ∈ P.region o' ∧ IsRefuse (P.attempt (lrun P K q []).1 o') ∧
        (∃ cs, cs.Nonempty ∧ P.Fails cs o' (lrun P K q []).1) ∧ ¬ P.cert (lrun P K q []).1 o') :=
  fun o _ x hx => Or.inl (hT o x hx)

/-- (C) THE REPAIRED STATEMENT: PROVED means a discharged terminal holds the atom, with its claim carried back. -/
theorem sound_closed_proved (P : LProblem O F X) (hloc : Local P) (K : Finset F) (q : List O) :
    ∀ o ∈ q, ∀ x ∈ P.region o,
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o x) ∧
          ∃ l hc, e.2 = LResult.discharged l hc) ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ e.2 = LResult.exhausted) ∨
      (∃ o' ∈ (lrun P K q []).2.2.1, x ∈ P.region o' ∧ IsRefuse (P.attempt (lrun P K q []).1 o') ∧
        (∃ cs, cs.Nonempty ∧ P.Fails cs o' (lrun P K q []).1) ∧ ¬ P.cert (lrun P K q []).1 o') := by
  intro o ho x hx
  rcases lrun_covers P K q [] o (Or.inl ho) x hx with ⟨⟨o₁, r⟩, he, hxe, hcl⟩ | ⟨o', hp, hxo, _⟩
  · cases r with
    | discharged l hc => exact Or.inl ⟨⟨o₁, .discharged l hc⟩, he, hxe, hcl, l, hc, rfl⟩
    | refuted y hy hn => exact Or.inr (Or.inl ⟨⟨o₁, .refuted y hy hn⟩, he, hxe, y, hy, hn, rfl⟩)
    | exhausted => exact Or.inr (Or.inr (Or.inl ⟨⟨o₁, .exhausted⟩, he, hxe, rfl⟩))
  · have hcur := lrun_closed P hloc K q [] (by simp) o' hp
    obtain ⟨cs, hne, w⟩ := isRefuse_witness _ hcur
    exact Or.inr (Or.inr (Or.inr ⟨o', hp, hxo, hcur, ⟨cs, hne, w⟩, P.honest cs o' _ w⟩))

/-- (C) with S7's totality: discharged, refuted, or a current honest refusal (FULL-4's sentence, per atom). -/
theorem typed_closure (P : LProblem O F X) (hloc : Local P)
    (htot : ∀ K o, ¬ IsExhaust (P.attempt K o)) (K : Finset F) (q : List O) :
    ∀ o ∈ q, ∀ x ∈ P.region o,
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ (P.Claim e.1 x → P.Claim o x) ∧
          ∃ l hc, e.2 = LResult.discharged l hc) ∨
      (∃ e ∈ (lrun P K q []).2.1, x ∈ P.region e.1 ∧ ∃ y hy hn, e.2 = LResult.refuted y hy hn) ∨
      (∃ o' ∈ (lrun P K q []).2.2.1, x ∈ P.region o' ∧ IsRefuse (P.attempt (lrun P K q []).1 o') ∧
        (∃ cs, cs.Nonempty ∧ P.Fails cs o' (lrun P K q []).1) ∧ ¬ P.cert (lrun P K q []).1 o') := by
  intro o ho x hx
  rcases sound_closed_proved P hloc K q o ho x hx with h | h | ⟨e, he, _, hex⟩ | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact absurd (by rw [hex]; trivial : IsExhausted e.2) (lrun_no_exhaust P htot K q [] e he)
  · exact Or.inr (Or.inr h)

end Adv

/-! (B) the lazy owner -/

inductive AOb | a
  deriving DecidableEq

def lazyRegion : AOb → Finset ℕ := fun _ => {0, 1}

def lazyAttempt (K : Finset Unit) (o : AOb) :
    LOutcome lazyRegion (fun _ => 0) 0 (fun _ x => x ≤ 1) (fun _ _ _ => False) K o :=
  LOutcome.exhaust

def lazy : LProblem AOb Unit ℕ where
  region := lazyRegion
  size := fun _ => 0
  hsize := by intro o; simp [lazyRegion]
  Claim := fun _ x => x ≤ 1
  Fails := fun _ _ _ => False
  cert := fun _ _ => True
  cert_sound := by
    intro _ _ _ x hx
    simp only [lazyRegion, Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl <;> norm_num
  honest := by intro _ _ _ h; exact h.elim
  fp := fun _ => ∅
  R := 0
  attempt := lazyAttempt

theorem lazy_local : Local lazy := by
  intro K o f _ h
  exact absurd h (by simp [lazy, lazyAttempt, IsRefuse])

/-- The lazy loop: one terminal, a resource exit, no pending refusal, under a library that certifies the obligation. -/
theorem lazy_does_nothing :
    (∀ e ∈ (lrun lazy ∅ [AOb.a] []).2.1, IsExhausted e.2) ∧ (lrun lazy ∅ [AOb.a] []).2.2.1 = [] ∧
      lazy.cert (lrun lazy ∅ [AOb.a] []).1 AOb.a := by
  refine ⟨?_, ?_, trivial⟩
  · intro e he
    simp [lrun.eq_1, lrun.eq_2, lazy, lazyAttempt] at he
    obtain rfl := List.mem_singleton.mp he
    trivial
  · simp [lrun.eq_1, lrun.eq_2, lazy, lazyAttempt]

/-- ... and `lrun_sound_closed` holds for it. -/
def lazy_sound_closed := lrun_sound_closed lazy lazy_local ∅ [AOb.a]

end A13Opus.AUD6
