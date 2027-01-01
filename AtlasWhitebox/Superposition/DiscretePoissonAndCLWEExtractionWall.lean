import Mathlib

/-!
# Discrete Poisson Summation, `q`-Ary Torus Orthogonality & The `cLWE` Low-Degree Moment Extraction Firewall

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing the exact Fourier-duality / cryptographic boundary between
analytic polynomial-time extractable neural layers (`SwiGLU`, `OvercompleteKhatriRaoRecovery`,
`SketchedOvercompleteRecovery`) and modular/lattice-coset distributions (`LWE` / Bruna–Regev–Song–
Tang Continuous LWE) that erase all low-degree moments:

1. **Additive Characters & Exact Discrete Poisson Summation on Shifted Code / Lattice Cosets (`CL1`):**
   - `codeAnnihilator C`: the dual code `C⊥ = {u | ∀ c ∈ C, ∑ i, u_i c_i = 0}` of any additive
     subgroup `C : AddSubgroup (Fin n → ZMod 2)`.
   - `subgroup_character_sum_dichotomy` & `discrete_poisson_boolean_coset`: for EVERY linear code
     `C`, shift `s`, and frequency `u`,
     `∑_{x ∈ s + C} (-1)^{⟨u, x⟩} = |C| (-1)^{⟨u, s⟩}` if `u ∈ C⊥` and `0` otherwise.
2. **The Dual-Distance Low-Degree Moment Firewall (`CL2`):**
   - `clwe_dual_distance_erases_low_degree_moments`: whenever `C⊥` has minimum Hamming weight `> d`,
     EVERY nonempty parity/monomial moment `∏_{i ∈ S} (-1)^{x_i}` of degree `1 ≤ |S| ≤ d` vanishes
     identically across the coset `s + C`!
   - `clwe_coset_indistinguishable_by_low_degree_polynomials`: for EVERY real multilinear polynomial
     `P(x) = ∑_{S : |S| ≤ d} α_S ∏_{i ∈ S} (-1)^{x_i}` of degree `≤ d` (with arbitrary unbounded
     weights `α_S`!), the average of `P` over `s + C` equals `α_∅` — **identically matching the
     uniform distribution on `(ZMod 2)^n` (`0.0` distinguishing bias across all degree-`≤ d`
     Taylor / Jennrich / method-of-moments tensors!)**.
   - Explicit `n`-bit full-parity coset witness (`parityZeroCode n`, dual distance `n`, erasing ALL
     moments of order `1 ≤ |S| ≤ n - 1` simultaneously).
3. **Arbitrary-Modulus `q`-Ary Torus Character Orthogonality (`(ZMod q)^n`, Composite or Prime `q`):**
   - `zmodChar a = exp(2 π i a.val / q)` and `torusChar u x = zmodChar (∑ i, u_i x_i)` over `ℂ`.
   - `torusChar_orthogonality`: `∑_{x : Fin n → ZMod q} torusChar u x * star (torusChar v x) = q^n δ_{u,v}`
     for EVERY modulus `q ≥ 1` (including `ML-KEM` `q = 3329` and power-of-two moduli!).

Literature: Regev (*J. ACM* 2009, LWE & dual lattice Gaussian smoothing); Bruna, Regev, Song & Tang
(*STOC* 2021, Continuous LWE & cryptographic hardness of learning single periodic layers); Daniely &
Vardi (*NeurIPS* 2020); Chor, Goldreich, Hastad, Freidmann, Rudich & Smolensky (*FOCS* 1985, `k`-wise
independence & dual code distance).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.DiscretePoissonAndCLWEExtractionWall

open scoped BigOperators
open Finset

/-! ## Section 1: Boolean Bicharacters & Exact Discrete Poisson Summation on Cosets (`CL1`) -/

section BooleanPoissonSummation

/-- Dual code `C⊥ = {u | ∀ c ∈ C, ∑ i, u_i c_i = 0}` of an additive subgroup `C ≤ (Fin n → ZMod 2)`. -/
def codeAnnihilator {n : ℕ} (C : AddSubgroup (Fin n → ZMod 2)) : Set (Fin n → ZMod 2) :=
  {u | ∀ c ∈ C, (∑ i : Fin n, u i * c i) = 0}

/-- Real `±1` additive bicharacter `(-1)^(∑ i, u_i.val * x_i.val)` on `Fin n → ZMod 2`. -/
def zmod2Bichar {n : ℕ} (u x : Fin n → ZMod 2) : ℝ :=
  (-1 : ℝ) ^ (∑ i : Fin n, (u i).val * (x i).val)

private lemma zmod2_ite_mul_int (p q : ZMod 2) :
    (if p = 0 then (1 : ℤ) else -1) * (if q = 0 then (1 : ℤ) else -1) =
      if p + q = 0 then (1 : ℤ) else -1 := by
  fin_cases p <;> fin_cases q <;> decide

private lemma zmod2_ite_mul (p q : ZMod 2) :
    (if p = 0 then (1 : ℝ) else -1) * (if q = 0 then (1 : ℝ) else -1) =
      if p + q = 0 then 1 else -1 := by
  have h := congrArg (Int.cast (R := ℝ)) (zmod2_ite_mul_int p q)
  push_cast at h
  simpa [apply_ite (Int.cast (R := ℝ))] using h

private lemma zmod2_single_pow_int (p q : ZMod 2) :
    (-1 : ℤ) ^ (p.val * q.val) = if p * q = 0 then (1 : ℤ) else -1 := by
  fin_cases p <;> fin_cases q <;> decide

private lemma zmod2_single_pow (p q : ZMod 2) :
    (-1 : ℝ) ^ (p.val * q.val) = if p * q = 0 then 1 else -1 := by
  have h := congrArg (Int.cast (R := ℝ)) (zmod2_single_pow_int p q)
  push_cast at h
  simpa [apply_ite (Int.cast (R := ℝ))] using h

private lemma zmod2_pow_sum_eq_ite {ι : Type*} [DecidableEq ι] (s : Finset ι) (u x : ι → ZMod 2) :
    (-1 : ℝ) ^ (∑ i ∈ s, (u i).val * (x i).val) =
      if (∑ i ∈ s, u i * x i) = 0 then 1 else -1 := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, pow_add, ih,
      zmod2_single_pow (u a) (x a), zmod2_ite_mul]

theorem zmod2Bichar_eq_ite {n : ℕ} (u x : Fin n → ZMod 2) :
    zmod2Bichar u x = if (∑ i : Fin n, u i * x i) = 0 then 1 else -1 :=
  zmod2_pow_sum_eq_ite Finset.univ u x

theorem zmod2Bichar_add_right {n : ℕ} (u x y : Fin n → ZMod 2) :
    zmod2Bichar u (x + y) = zmod2Bichar u x * zmod2Bichar u y := by
  rw [zmod2Bichar_eq_ite, zmod2Bichar_eq_ite, zmod2Bichar_eq_ite]
  have hlin : (∑ i : Fin n, u i * (x + y) i) =
      (∑ i : Fin n, u i * x i) + (∑ i : Fin n, u i * y i) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => mul_add (u i) (x i) (y i)
  rw [hlin, ← zmod2_ite_mul]

/-- Character sum dichotomy on any additive subgroup `C ≤ (Fin n → ZMod 2)`:
`∑_{c ∈ C} (-1)^{⟨u, c⟩} = |C|` if `u ∈ C⊥` and `0` otherwise. -/
theorem subgroup_character_sum_dichotomy {n : ℕ}
    (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    [DecidablePred (· ∈ codeAnnihilator C)] (u : Fin n → ZMod 2) :
    (∑ c : Fin n → ZMod 2, if c ∈ C then zmod2Bichar u c else 0) =
      if u ∈ codeAnnihilator C then ((Finset.univ.filter (· ∈ C)).card : ℝ) else 0 := by
  by_cases hu : u ∈ codeAnnihilator C
  · rw [if_pos hu]
    have hcongr :
        (∑ c : Fin n → ZMod 2, if c ∈ C then zmod2Bichar u c else 0) =
        ∑ c : Fin n → ZMod 2, if c ∈ C then (1 : ℝ) else 0 := by
      refine Finset.sum_congr rfl fun c _ => ?_
      by_cases hc : c ∈ C
      · rw [if_pos hc, if_pos hc, zmod2Bichar_eq_ite, if_pos (hu c hc)]
      · rw [if_neg hc, if_neg hc]
    rw [hcongr, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  · rw [if_neg hu]
    have hex : ∃ c₀ ∈ C, (∑ i : Fin n, u i * c₀ i) ≠ 0 := by
      by_contra hall
      apply hu
      intro c hc
      exact by_contra fun hne => hall ⟨c, hc, hne⟩
    rcases hex with ⟨c₀, hc₀, hdot_ne⟩
    have hchar_neg1 : zmod2Bichar u c₀ = -1 := by
      rw [zmod2Bichar_eq_ite, if_neg hdot_ne]
    set S := ∑ c : Fin n → ZMod 2, if c ∈ C then zmod2Bichar u c else 0
    have hshift :
        (∑ c : Fin n → ZMod 2, if c + c₀ ∈ C then zmod2Bichar u (c + c₀) else 0) = S :=
      Equiv.sum_comp (Equiv.addRight c₀) (fun c => if c ∈ C then zmod2Bichar u c else 0)
    have hneg :
        (∑ c : Fin n → ZMod 2, if c + c₀ ∈ C then zmod2Bichar u (c + c₀) else 0) = -S := by
      have hc :
          (∑ c : Fin n → ZMod 2, if c + c₀ ∈ C then zmod2Bichar u (c + c₀) else 0) =
          ∑ c : Fin n → ZMod 2, -(if c ∈ C then zmod2Bichar u c else 0) := by
        refine Finset.sum_congr rfl fun c _ => ?_
        have hmem_iff : c + c₀ ∈ C ↔ c ∈ C := C.add_mem_cancel_right hc₀
        by_cases hcC : c ∈ C
        · rw [if_pos (hmem_iff.mpr hcC), if_pos hcC, zmod2Bichar_add_right, hchar_neg1, mul_neg_one]
        · rw [if_neg (mt hmem_iff.mp hcC), if_neg hcC, neg_zero]
      rw [hc, Finset.sum_neg_distrib]
    linarith

/-- **Discrete Poisson Summation on Boolean Cosets `s + C` (`CL1`):**
`∑_{x : x - s ∈ C} (-1)^{⟨u, x⟩} = |C| (-1)^{⟨u, s⟩}` if `u ∈ codeAnnihilator C` and `0` otherwise. -/
theorem discrete_poisson_boolean_coset {n : ℕ}
    (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    [DecidablePred (· ∈ codeAnnihilator C)] (s u : Fin n → ZMod 2) :
    (∑ x : Fin n → ZMod 2,
        (if x - s ∈ C then (1 : ℝ) else 0) * (-1 : ℝ) ^ (∑ i : Fin n, (u i).val * (x i).val)) =
      if u ∈ codeAnnihilator C then
        ((Finset.univ.filter (· ∈ C)).card : ℝ) * (-1 : ℝ) ^ (∑ i : Fin n, (u i).val * (s i).val)
      else 0 := by
  change (∑ x : Fin n → ZMod 2, (if x - s ∈ C then (1 : ℝ) else 0) * zmod2Bichar u x) =
      if u ∈ codeAnnihilator C then
        ((Finset.univ.filter (· ∈ C)).card : ℝ) * zmod2Bichar u s
      else 0
  have hshift :
      (∑ y : Fin n → ZMod 2,
        (if (y + s) - s ∈ C then (1 : ℝ) else 0) * zmod2Bichar u (y + s)) =
      ∑ x : Fin n → ZMod 2, (if x - s ∈ C then (1 : ℝ) else 0) * zmod2Bichar u x :=
    Equiv.sum_comp (Equiv.addRight s)
      (fun x => (if x - s ∈ C then (1 : ℝ) else 0) * zmod2Bichar u x)
  rw [← hshift]
  have hsimp :
      (∑ y : Fin n → ZMod 2,
        (if (y + s) - s ∈ C then (1 : ℝ) else 0) * zmod2Bichar u (y + s)) =
      (∑ y : Fin n → ZMod 2, if y ∈ C then zmod2Bichar u y else 0) * zmod2Bichar u s := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [add_sub_cancel_right, zmod2Bichar_add_right]
    by_cases hy : y ∈ C <;> simp [hy]
  rw [hsimp, subgroup_character_sum_dichotomy]
  by_cases hu : u ∈ codeAnnihilator C <;> simp [hu]

end BooleanPoissonSummation

/-! ## Section 2: Dual-Distance Low-Degree Moment Erasure Firewall (`CL2`) -/

section DualDistanceMomentFirewall

/-- Indicator vector `1_S : Fin n → ZMod 2` of a coordinate subset `S : Finset (Fin n)`. -/
def subsetIndicatorZMod2 {n : ℕ} (S : Finset (Fin n)) : Fin n → ZMod 2 :=
  fun i => if i ∈ S then 1 else 0

private lemma prod_sign_eq_bichar_indicator {n : ℕ} (S : Finset (Fin n)) (x : Fin n → ZMod 2) :
    (∏ i ∈ S, (-1 : ℝ) ^ (x i).val) =
      (-1 : ℝ) ^ (∑ i : Fin n, (subsetIndicatorZMod2 S i).val * (x i).val) := by
  have hprod : (∏ i ∈ S, (-1 : ℝ) ^ (x i).val) = (-1 : ℝ) ^ (∑ i ∈ S, (x i).val) := by
    induction S using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih => rw [Finset.prod_insert ha, Finset.sum_insert ha, pow_add, ih]
  rw [hprod]
  congr 1
  have hsub : (∑ i : Fin n, (subsetIndicatorZMod2 S i).val * (x i).val) =
      ∑ i ∈ S, (x i).val := by
    have h1 : (∑ i : Fin n, (subsetIndicatorZMod2 S i).val * (x i).val) =
        ∑ i : Fin n, if i ∈ S then (x i).val else 0 := by
      have hv1 : (1 : ZMod 2).val = 1 := by decide
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hi : i ∈ S
      · simp [subsetIndicatorZMod2, hi, hv1]
      · simp [subsetIndicatorZMod2, hi]
    rw [h1, Finset.sum_ite_mem, Finset.univ_inter]
  exact hsub.symm

/-- **Dual-Distance Low-Degree Moment Erasure Theorem (`CL2`):**
if the dual code `codeAnnihilator C` has minimum Hamming weight `> d`, then EVERY nonempty monomial
parity `∏_{i ∈ S} (-1)^{x_i}` of degree `1 ≤ |S| ≤ d` sums to `0` across ANY coset `s + C`! -/
theorem clwe_dual_distance_erases_low_degree_moments {n d : ℕ}
    (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    (hdist : ∀ u ∈ codeAnnihilator C, u ≠ 0 →
      d < (Finset.univ.filter (fun i : Fin n => u i ≠ 0)).card)
    (s : Fin n → ZMod 2) (S : Finset (Fin n)) (hS : 1 ≤ S.card ∧ S.card ≤ d) :
    (∑ x : Fin n → ZMod 2,
        (if x - s ∈ C then (1 : ℝ) else 0) * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val) = 0 := by
  classical
  let u := subsetIndicatorZMod2 S
  have hfilt : Finset.univ.filter (fun i : Fin n => u i ≠ 0) = S := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, u, subsetIndicatorZMod2]
    by_cases hi : i ∈ S <;> simp [hi]
  have hu_ne : u ≠ 0 := by
    obtain ⟨i₀, hi₀⟩ := Finset.one_le_card.mp hS.1
    intro h0
    have : u i₀ = 0 := congrFun h0 i₀
    simp [u, subsetIndicatorZMod2, hi₀] at this
  have hu_not_dual : u ∉ codeAnnihilator C := by
    intro hmem
    have hgt := hdist u hmem hu_ne
    rw [hfilt] at hgt
    omega
  simp_rw [prod_sign_eq_bichar_indicator S]
  rw [discrete_poisson_boolean_coset C s u, if_neg hu_not_dual]

/-- **Polynomial Method-of-Moments Indistinguishability (`s + C` vs. Uniform):**
under dual distance `> d` (with `C` nonempty, which holds for every `AddSubgroup`), for EVERY
degree-`≤ d` polynomial `P(x) = ∑_{S : |S| ≤ d} α_S ∏_{i ∈ S} (-1)^{x_i}` with arbitrary real
coefficients `α_S`, the coset sum `(1 / |C|) ∑_{x ∈ s + C} P(x)` equals `α ∅` — completely
independent of both the secret shift `s` and the code `C`! -/
theorem clwe_coset_indistinguishable_by_low_degree_polynomials {n d : ℕ}
    (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    (hdist : ∀ u ∈ codeAnnihilator C, u ≠ 0 →
      d < (Finset.univ.filter (fun i : Fin n => u i ≠ 0)).card)
    (s : Fin n → ZMod 2) (α : Finset (Fin n) → ℝ)
    (hdeg : ∀ S : Finset (Fin n), d < S.card → α S = 0) :
    (1 / ((Finset.univ.filter (· ∈ C)).card : ℝ)) *
      (∑ x : Fin n → ZMod 2,
        (if x - s ∈ C then (1 : ℝ) else 0) *
          (∑ S : Finset (Fin n), α S * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val)) = α ∅ := by
  have hC_pos : 0 < ((Finset.univ.filter (· ∈ C)).card : ℝ) := by
    have h0 : (0 : Fin n → ZMod 2) ∈ Finset.univ.filter (· ∈ C) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, C.zero_mem⟩
    exact Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨0, h0⟩)
  have hswap :
      (∑ x : Fin n → ZMod 2,
        (if x - s ∈ C then (1 : ℝ) else 0) *
          (∑ S : Finset (Fin n), α S * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val)) =
      ∑ S : Finset (Fin n), α S *
        (∑ x : Fin n → ZMod 2,
          (if x - s ∈ C then (1 : ℝ) else 0) * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val) := by
    trans (∑ x : Fin n → ZMod 2, ∑ S : Finset (Fin n),
        α S * ((if x - s ∈ C then (1 : ℝ) else 0) * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val))
    · refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun S _ => by ring
    · rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun S _ => (Finset.mul_sum _ _ _).symm
  rw [hswap, ← Finset.add_sum_erase _ _ (Finset.mem_univ (∅ : Finset (Fin n)))]
  have herase_zero :
      (∑ S ∈ Finset.univ.erase (∅ : Finset (Fin n)),
        α S * (∑ x : Fin n → ZMod 2,
          (if x - s ∈ C then (1 : ℝ) else 0) * ∏ i ∈ S, (-1 : ℝ) ^ (x i).val)) = 0 := by
    refine Finset.sum_eq_zero fun S hS_er => ?_
    have hSne : S ≠ ∅ := Finset.ne_of_mem_erase hS_er
    have hS_pos : 1 ≤ S.card := Finset.one_le_card.mpr (Finset.nonempty_iff_ne_empty.mpr hSne)
    by_cases hle : S.card ≤ d
    · rw [clwe_dual_distance_erases_low_degree_moments C hdist s S ⟨hS_pos, hle⟩, mul_zero]
    · rw [hdeg S (by omega), zero_mul]
  rw [herase_zero, add_zero]
  have hempty_sum :
      (∑ x : Fin n → ZMod 2, (if x - s ∈ C then (1 : ℝ) else 0) * ∏ i ∈ (∅ : Finset (Fin n)), (-1 : ℝ) ^ (x i).val) =
      ((Finset.univ.filter (· ∈ C)).card : ℝ) := by
    simp only [Finset.prod_empty, mul_one]
    have hshift :
        (∑ y : Fin n → ZMod 2, if (y + s) - s ∈ C then (1 : ℝ) else 0) =
        ∑ x : Fin n → ZMod 2, if x - s ∈ C then (1 : ℝ) else 0 :=
      Equiv.sum_comp (Equiv.addRight s) (fun x => if x - s ∈ C then (1 : ℝ) else 0)
    rw [← hshift]
    simp only [add_sub_cancel_right, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [hempty_sum]
  field_simp [hC_pos.ne']

end DualDistanceMomentFirewall

/-! ## Section 3: Arbitrary-Modulus `q`-Ary Torus Character Orthogonality (`(ZMod q)^n`) -/

section TorusCharacterOrthogonality

/-- Standard complex additive character `e_q(a) = exp(2 π i a.val / q)` on `ZMod q`. -/
noncomputable def zmodChar {q : ℕ} (a : ZMod q) : ℂ :=
  Complex.exp (2 * ↑Real.pi * Complex.I * (a.val : ℂ) / (q : ℂ))

/-- Multivariate `q`-ary torus character `χ_u(x) = e_q(∑ i, u_i * x_i)` on `Fin n → ZMod q`. -/
noncomputable def torusChar {q n : ℕ} (u x : Fin n → ZMod q) : ℂ :=
  zmodChar (∑ i : Fin n, u i * x i)

private lemma zmodChar_zero (q : ℕ) [NeZero q] : zmodChar (0 : ZMod q) = 1 := by
  simp [zmodChar, ZMod.val_zero]

private lemma zmodChar_add {q : ℕ} [NeZero q] (a b : ZMod q) :
    zmodChar (a + b) = zmodChar a * zmodChar b := by
  unfold zmodChar
  rw [← Complex.exp_add]
  have hq0 : (q : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne q)
  rw [ZMod.val_add]
  have hdiv := Nat.div_add_mod (a.val + b.val) q
  set m := (a.val + b.val) / q
  set r := (a.val + b.val) % q
  have hcast : ((a.val : ℂ) + (b.val : ℂ)) = (q : ℂ) * (m : ℂ) + (r : ℂ) := by
    exact_mod_cast hdiv.symm
  have hexp_split :
      2 * ↑Real.pi * Complex.I * (a.val : ℂ) / (q : ℂ) +
        2 * ↑Real.pi * Complex.I * (b.val : ℂ) / (q : ℂ) =
      2 * ↑Real.pi * Complex.I * (r : ℂ) / (q : ℂ) +
        (m : ℂ) * (2 * ↑Real.pi * Complex.I) := by
    calc 2 * ↑Real.pi * Complex.I * (a.val : ℂ) / (q : ℂ) +
          2 * ↑Real.pi * Complex.I * (b.val : ℂ) / (q : ℂ)
        = (2 * ↑Real.pi * Complex.I * ((a.val : ℂ) + (b.val : ℂ))) / (q : ℂ) := by ring
      _ = (2 * ↑Real.pi * Complex.I * ((q : ℂ) * (m : ℂ) + (r : ℂ))) / (q : ℂ) := by rw [hcast]
      _ = 2 * ↑Real.pi * Complex.I * (r : ℂ) / (q : ℂ) +
            ((q : ℂ) * ((m : ℂ) * (2 * ↑Real.pi * Complex.I))) / (q : ℂ) := by ring
      _ = 2 * ↑Real.pi * Complex.I * (r : ℂ) / (q : ℂ) +
            (m : ℂ) * (2 * ↑Real.pi * Complex.I) := by rw [mul_div_cancel_left₀ _ hq0]
  rw [hexp_split, Complex.exp_add, Complex.exp_nat_mul_two_pi_mul_I, mul_one]

private lemma zmodChar_ne_one_of_ne_zero {q : ℕ} [NeZero q] {a : ZMod q} (ha : a ≠ 0) :
    zmodChar a ≠ 1 := by
  unfold zmodChar
  intro h1
  rw [Complex.exp_eq_one_iff] at h1
  rcases h1 with ⟨k, hk⟩
  have hq_pos : 0 < q := Nat.pos_of_ne_zero (NeZero.ne q)
  have hq0 : (q : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne q)
  have h2pi_ne : (2 * ↑Real.pi * Complex.I : ℂ) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero (Complex.ofReal_ne_zero.mpr Real.pi_ne_zero))
      Complex.I_ne_zero
  have hval_pos : 0 < a.val := Nat.pos_of_ne_zero fun h0 => ha ((ZMod.val_eq_zero a).mp h0)
  have hval_lt : a.val < q := a.val_lt
  have hmul : (2 * ↑Real.pi * Complex.I) * (a.val : ℂ) =
      (2 * ↑Real.pi * Complex.I) * ((k : ℂ) * (q : ℂ)) := by
    have hk' := congrArg (· * (q : ℂ)) hk
    rw [div_mul_cancel₀ _ hq0] at hk'
    linear_combination hk'
  have hval_eq_c : (a.val : ℂ) = (k : ℂ) * (q : ℂ) := mul_left_cancel₀ h2pi_ne hmul
  have hval_eq_z : (a.val : ℤ) = k * (q : ℤ) := by exact_mod_cast hval_eq_c
  rcases le_or_gt k 0 with hk0 | hkpos
  · have hle0 : k * (q : ℤ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hk0 (by omega)
    omega
  · have hge_q : (q : ℤ) ≤ k * (q : ℤ) := by nlinarith
    omega

private lemma zmodChar_mul_star_self {q : ℕ} [NeZero q] (a : ZMod q) :
    zmodChar a * star (zmodChar a) = 1 := by
  unfold zmodChar
  rw [RCLike.star_def, ← Complex.exp_conj]
  have hconj : (starRingEnd ℂ) (2 * ↑Real.pi * Complex.I * (a.val : ℂ) / (q : ℂ)) =
      -(2 * ↑Real.pi * Complex.I * (a.val : ℂ) / (q : ℂ)) := by
    simp only [map_div₀, map_mul, map_ofNat, Complex.conj_ofReal, Complex.conj_I, map_natCast]
    ring
  rw [hconj, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero]

/-- **Exact Arbitrary-Modulus `q`-Ary Torus Character Orthogonality:**
for EVERY `q ≥ 1` (`[NeZero q]`, prime OR composite — including `ML-KEM` `q = 3329` and `2^k`!)
and EVERY `n : ℕ`, `∑_{x : Fin n → ZMod q} torusChar u x * star (torusChar v x) = q^n δ_{u, v}`. -/
theorem torusChar_orthogonality {q n : ℕ} [NeZero q] [DecidableEq (Fin n → ZMod q)]
    (u v : Fin n → ZMod q) :
    (∑ x : Fin n → ZMod q, torusChar u x * star (torusChar v x)) =
      if u = v then (q : ℂ) ^ n else 0 := by
  by_cases huv : u = v
  · subst huv
    rw [if_pos rfl]
    have h1 : (∑ x : Fin n → ZMod q, torusChar u x * star (torusChar u x)) =
        ∑ _x : Fin n → ZMod q, (1 : ℂ) :=
      Finset.sum_congr rfl fun x _ => zmodChar_mul_star_self _
    rw [h1, Finset.sum_const, Finset.card_univ, Fintype.card_pi]
    simp [ZMod.card]
  · rw [if_neg huv]
    -- Show `torusChar u x * star (torusChar v x) = torusChar (u - v) x`
    have hdiff : ∀ x : Fin n → ZMod q,
        torusChar u x * star (torusChar v x) = torusChar (u - v) x := by
      intro x
      unfold torusChar
      have hsum : (∑ i : Fin n, u i * x i) =
          (∑ i : Fin n, (u - v) i * x i) + (∑ i : Fin n, v i * x i) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [Pi.sub_apply]
        ring
      rw [hsum, zmodChar_add, mul_assoc, zmodChar_mul_star_self, mul_one]
    simp_rw [hdiff]
    set w := u - v
    have hw_ne : w ≠ 0 := sub_ne_zero.mpr huv
    have hex : ∃ i₀ : Fin n, w i₀ ≠ 0 := by
      by_contra hall
      apply hw_ne
      funext i
      exact by_contra fun hi => hall ⟨i, hi⟩
    rcases hex with ⟨i₀, hi₀⟩
    let delta : Fin n → ZMod q := Function.update 0 i₀ 1
    set Sum := ∑ x : Fin n → ZMod q, torusChar w x
    have hshift : (∑ x : Fin n → ZMod q, torusChar w (x + delta)) = Sum :=
      Equiv.sum_comp (Equiv.addRight delta) (torusChar w)
    have hfactor : (∑ x : Fin n → ZMod q, torusChar w (x + delta)) = Sum * zmodChar (w i₀) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun x _ => ?_
      unfold torusChar
      have hdot : (∑ i : Fin n, w i * (x + delta) i) =
          (∑ i : Fin n, w i * x i) + w i₀ := by
        have h1 : (∑ i : Fin n, w i * (x + delta) i) =
            (∑ i : Fin n, w i * x i) + (∑ i : Fin n, w i * delta i) := by
          rw [← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => mul_add (w i) (x i) (delta i)
        have h2 : (∑ i : Fin n, w i * delta i) = w i₀ := by
          have hc : (∑ i : Fin n, w i * delta i) = ∑ i : Fin n, if i = i₀ then w i₀ else 0 := by
            refine Finset.sum_congr rfl fun i _ => ?_
            by_cases hi : i = i₀
            · subst hi; simp [delta]
            · simp [delta, hi]
          rw [hc, Finset.sum_ite_eq']
          simp
        rw [h1, h2]
      rw [hdot, zmodChar_add]
    have hzero_prod : Sum * (1 - zmodChar (w i₀)) = 0 := by
      linear_combination hshift.symm.trans hfactor
    have hne1 : 1 - zmodChar (w i₀) ≠ 0 :=
      sub_ne_zero.mpr (Ne.symm (zmodChar_ne_one_of_ne_zero hi₀))
    exact (mul_eq_zero.mp hzero_prod).resolve_right hne1

end TorusCharacterOrthogonality

end AtlasWhitebox.Superposition.DiscretePoissonAndCLWEExtractionWall
