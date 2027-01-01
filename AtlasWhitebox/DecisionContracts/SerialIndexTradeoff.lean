import VerificationKernel.Kernel.Semantics.Factorization
import Mathlib

/-! # Exact memory of a partial serial index task

An ordinary original supplies an index, then a Boolean table, then the original
index again. Another admitted continuation asks whether the first symbol was
the reserved guard. A first alphabet of size k+1 leaves k ordinary messages,
each retrieving at most s bits of the table from the second interface.
-/
namespace AtlasWhitebox.DecisionContracts.SerialIndexTradeoff

/-- Two individually attainable interface widths always compose on a full
product. A representative of each first message supplies the middle program. -/
theorem full_product_attains_both {X Y Z O : Type*} [Nonempty X]
    (out : X → Y → Z → O) {k m : ℕ} (a : X → Fin k) (b : Fin k → Y → Z → O)
    (ha : ∀ x y z, b (a x) y z = out x y z)
    (c : X → Y → Fin m) (d : Fin m → Z → O)
    (hc : ∀ x y z, d (c x y) z = out x y z) :
    ∃ t : Fin k → Y → Fin m, ∀ x y z, d (t (a x) y) z = out x y z := by
  classical
  let r := Function.invFun a
  have hr (x : X) : a (r (a x)) = a x := Function.apply_invFun_apply
  exact ⟨fun v => c (r v), fun x y z => by
    rw [hc, ← ha (r (a x)), hr, ha]⟩

/-- The entire tradeoff for all deterministic encoders and transitions. The
result is a worst-case theorem on the displayed partial original-input roster. -/
theorem exact_index_memory {n k s : ℕ} (_hn : 0 < n) (hs : 0 < s) :
    (∃ (e : Option (Fin n) → Option (Fin k))
       (t : Option (Fin k) → Option (Fin n → Bool) → (Fin s → Bool))
       (d : (Fin s → Bool) → Option (Fin n) → Bool),
       (∀ x, d (t (e x) none) none = x.isNone) ∧
       (∀ (u : Fin n → Bool) i, d (t (e (some i)) (some u)) (some i) = u i)) ↔ n ≤ k*s := by
  classical
  constructor
  · rintro ⟨e,t,d,guard,reads⟩
    let π := Equiv.swap (e none) (none : Option (Fin k))
    have reserved : π (e none) = none := Equiv.swap_apply_left _ _
    have distinct (i : Fin n) : e (some i) ≠ e none := by
      intro he
      have lhs := guard (some i)
      rw [he,guard] at lhs
      contradiction
    let tape (u : Fin n → Bool) (a : Fin k) := t (π.symm (some a)) (some u)
    have injects : Function.Injective tape := by
      intro u v he
      funext i
      cases h : π (e (some i)) with
      | none => exact ((distinct i) (π.injective (h.trans reserved.symm))).elim
      | some a =>
        have back : π.symm (some a) = e (some i) := by rw [← h]; exact π.symm_apply_apply _
        have equal := congrArg (fun bits => d bits (some i)) (congrFun he a)
        simpa only [tape,back,reads] using equal
    have cap := Fintype.card_le_of_injective tape injects
    have hpow : 2^n ≤ (2^s)^k := by simpa [Fintype.card_fun] using cap
    rw [← Nat.pow_mul, Nat.mul_comm s k] at hpow
    exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp hpow
  · intro cap
    obtain ⟨place⟩ := Function.Embedding.nonempty_of_card_le
      (α := Fin n) (β := Fin k × Fin s) (by simpa using cap)
    let pack (u : Fin n → Bool) (a : Fin k) (j : Fin s) :=
      if h : ∃ i, place i = (a,j) then u h.choose else false
    have recover (u : Fin n → Bool) (i : Fin n) :
        pack u (place i).1 (place i).2 = u i := by
      have h : ∃ j, place j = ((place i).1,(place i).2) := ⟨i,rfl⟩
      have eq : h.choose = i := place.injective h.choose_spec
      simp only [pack,dif_pos h,eq]
    let enc := Option.map (fun i : Fin n => (place i).1)
    let step : Option (Fin k) → Option (Fin n → Bool) → Fin s → Bool
      | a, none => fun _ => a.isNone
      | some a, some u => pack u a
      | none, some _ => fun _ => false
    let read : (Fin s → Bool) → Option (Fin n) → Bool
      | bits, none => bits ⟨0,hs⟩
      | bits, some i => bits (place i).2
    exact ⟨enc,step,read,fun x => by cases x <;> rfl,fun u i => recover u i⟩

end AtlasWhitebox.DecisionContracts.SerialIndexTradeoff
