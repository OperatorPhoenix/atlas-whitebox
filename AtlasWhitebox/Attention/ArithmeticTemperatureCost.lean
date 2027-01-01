import AtlasWhitebox.Attention.ArithmeticTemperaturePeriod
import AtlasWhitebox.Attention.MinimumTemperatureComparisons

/-!
# Exact probe count for heads whose logits are arithmetic progressions

For lengths m and n and a shared nonzero score spacing, equality of the response curves for
arbitrary values takes exactly m+n−gcd(m,n) comparisons in the optimal preset design.
-/
namespace AtlasWhitebox.Attention.ArithmeticTemperatureCost

open AtlasWhitebox.Attention.ArithmeticTemperaturePeriod
open AtlasWhitebox.Attention.MinimumTemperatureComparisons
open AtlasWhitebox.Attention.TemperatureReadoutEquivalence
open scoped Matrix

theorem rank_arithmetic {m n : ℕ} [NeZero m] [NeZero n] (a b h : ℝ) (hh : h ≠ 0) :
    (incidence (fun i : Fin m => a + (i.val : ℝ) * h)
      (fun j : Fin n => b + (j.val : ℝ) * h)).rank = m+n-m.gcd n := by
  classical
  let d := m.gcd n
  have hd : 0 < d := Nat.gcd_pos_of_pos_left n (NeZero.pos m)
  have hm : d ≤ m := Nat.le_of_dvd (NeZero.pos _) (Nat.gcd_dvd_left _ _)
  have hn : d ≤ n := Nat.le_of_dvd (NeZero.pos _) (Nat.gcd_dvd_right _ _)
  let left (r : Fin d) : Fin m := ⟨r.val, lt_of_lt_of_le r.isLt hm⟩
  let right (r : Fin d) : Fin n := ⟨r.val, lt_of_lt_of_le r.isLt hn⟩
  let residue (k : ℕ) : Fin d := ⟨k % d, Nat.mod_lt _ hd⟩
  let lookup : Fin m ⊕ Fin n → Fin d := Sum.elim (fun i => residue i.val) (fun j => residue j.val)
  have hleft (r : Fin d) : lookup (.inl (left r)) = r := Fin.ext (Nat.mod_eq_of_lt r.isLt)
  have hright (r : Fin d) : lookup (.inr (right r)) = r := Fin.ext (Nat.mod_eq_of_lt r.isLt)
  let tile : (Fin d → ℝ) →ₗ[ℝ] (Fin m ⊕ Fin n → ℝ) :=
    LinearMap.pi (fun p => LinearMap.proj (lookup p))
  have htile (u : Fin d → ℝ) (p : Fin m ⊕ Fin n) : tile u p = u (lookup p) := rfl
  have hinj : Function.Injective tile := by
    intro u v he
    funext r
    simpa only [htile, hleft] using congrFun he (.inl (left r))
  let C := incidence (fun i : Fin m => a + (i.val : ℝ) * h) (fun j : Fin n => b + (j.val : ℝ) * h)
  have hker (x : Fin m ⊕ Fin n → ℝ) :
      x ∈ LinearMap.ker C.mulVecLin ↔ ∀ i j, lookup (.inl i) = lookup (.inr j) → x (.inl i) = x (.inr j) := by
    change C *ᵥ x = 0 ↔ _
    rw [incidence_zero_iff, all_iff_common_period a b h hh]
    simp [lookup, residue, d, Fin.ext_iff]
  have hrange : LinearMap.ker C.mulVecLin = LinearMap.range tile := by
    ext x
    constructor
    · intro hx
      have hpair := (hker x).mp hx
      refine ⟨fun r => x (.inl (left r)), ?_⟩
      funext p
      rw [htile]
      cases p with
      | inl i =>
        let r := lookup (.inl i)
        calc
          x (.inl (left r)) = x (.inr (right r)) := hpair _ _ ((hleft r).trans (hright r).symm)
          _ = x (.inl i) := (hpair _ _ (hright r).symm).symm
      | inr j => exact hpair _ _ (hleft _)
    · rintro ⟨u, rfl⟩
      exact (hker _).mpr (fun i j he => (htile u _).trans ((congrArg u he).trans (htile u _).symm))
  have hdim : Module.finrank ℝ (LinearMap.ker C.mulVecLin) = d := by
    rw [hrange, LinearMap.finrank_range_of_inj hinj]
    simp
  have ht := C.mulVecLin.finrank_range_add_finrank_ker
  rw [hdim, Module.finrank_fintype_fun_eq_card, Fintype.card_sum, Fintype.card_fin, Fintype.card_fin] at ht
  change Module.finrank ℝ (LinearMap.range C.mulVecLin) = m+n-d
  omega

theorem least_arithmetic_comparisons {m n : ℕ} [NeZero m] [NeZero n] (a b h : ℝ) (hh : h ≠ 0) :
    IsLeast {r : ℕ | ∃ P : Finset ℝ, P.card = r ∧
      Certifies (fun i : Fin m => a + (i.val : ℝ) * h) (fun j : Fin n => b + (j.val : ℝ) * h) P}
      (m+n-m.gcd n) := by
  rw [← rank_arithmetic a b h hh]
  exact least_comparisons _ _

end AtlasWhitebox.Attention.ArithmeticTemperatureCost
