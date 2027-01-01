import Mathlib
import AtlasWhitebox.Superposition.SuperpositionWelchInterference
import AtlasWhitebox.Superposition.GroupFourierExactRead.MarginAndControlFlip

/-!
# Complete-Spectrum Fourier Unembedding as Welch-Optimal Simplex ETF

Proves that the normalized complete-Nyquist Fourier unembedding matrix `fourierUnembed p m`
(`p = 2m + 1`) is a unit dictionary with uniform off-diagonal Gram entries `-1 / (p - 1)`,
attaining exact Welch equality (`SuperpositionWelchInterference.welch_equality_iff_etf`) and
obeying the full Farkas zero-leakage preservation wall.
-/

namespace AtlasWhitebox.Superposition.GroupFourierExactRead

set_option autoImplicit false

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.SuperpositionWelchInterference

section FourierSimplexETF

/-- Normalized complete-Nyquist Fourier unembedding matrix `U ∈ ℝ^{(2m) × p}` for odd `p = 2m + 1`:
rows `2j` and `2j + 1` carry `√(2 / (p - 1)) * cos(2π(j+1)c/p)` and `√(2 / (p - 1)) * sin(2π(j+1)c/p)`. -/
noncomputable def fourierUnembed (p m : ℕ) : Matrix (Fin (2 * m)) (Fin p) ℝ :=
  fun r c =>
    Real.sqrt (2 / ((p : ℝ) - 1)) *
      (if r.1 % 2 = 0 then cosChar p (r.1 / 2 + 1) (c.1 : ZMod p)
       else sinChar p (r.1 / 2 + 1) (c.1 : ZMod p))

/-- Exact Gram entry of `fourierUnembed p m`:
`(Uᵀ U)_{c₁, c₂} = (2 / (p - 1)) ∑_{k=1}^m cos(2π k (c₁ - c₂) / p)`. -/
theorem fourierUnembed_gram_apply {p m : ℕ} [NeZero p] (hp : 1 < p) (c₁ c₂ : Fin p) :
    gram (fourierUnembed p m) c₁ c₂ =
      (2 / ((p : ℝ) - 1)) *
        ∑ k ∈ Finset.Ico 1 (m + 1), cosChar p k ((c₁.1 : ZMod p) - (c₂.1 : ZMod p)) := by
  have hpos : 0 ≤ 2 / ((p : ℝ) - 1) := by
    have : (1 : ℝ) < (p : ℝ) := Nat.one_lt_cast.mpr hp; positivity
  have hsq : Real.sqrt (2 / ((p : ℝ) - 1)) * Real.sqrt (2 / ((p : ℝ) - 1)) =
      2 / ((p : ℝ) - 1) := Real.mul_self_sqrt hpos
  unfold gram fourierUnembed
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  let e2 : Fin m × Fin 2 ≃ Fin (2 * m) :=
    { toFun := fun jb => ⟨2 * jb.1.1 + jb.2.1, by omega⟩
      invFun := fun r => (⟨r.1 / 2, by omega⟩, ⟨r.1 % 2, by omega⟩)
      left_inv := fun ⟨_, _⟩ => Prod.ext (Fin.ext (by dsimp only; omega)) (Fin.ext (by dsimp only; omega))
      right_inv := fun _ => Fin.ext (by dsimp only; omega) }
  rw [← Fintype.sum_equiv e2 _ _ (fun _ => rfl), Fintype.sum_prod_type]
  have hpair : ∀ j : Fin m,
      (∑ b : Fin 2,
        Real.sqrt (2 / ((p : ℝ) - 1)) *
            (if (e2 (j, b)).1 % 2 = 0 then cosChar p ((e2 (j, b)).1 / 2 + 1) (c₁.1 : ZMod p)
             else sinChar p ((e2 (j, b)).1 / 2 + 1) (c₁.1 : ZMod p)) *
          (Real.sqrt (2 / ((p : ℝ) - 1)) *
            (if (e2 (j, b)).1 % 2 = 0 then cosChar p ((e2 (j, b)).1 / 2 + 1) (c₂.1 : ZMod p)
             else sinChar p ((e2 (j, b)).1 / 2 + 1) (c₂.1 : ZMod p)))) =
      (2 / ((p : ℝ) - 1)) * cosChar p (j.1 + 1) ((c₁.1 : ZMod p) - (c₂.1 : ZMod p)) := by
    intro j
    rw [Fin.sum_univ_two]
    dsimp only [e2, Equiv.coe_fn_mk, Fin.val_zero, Fin.val_one]
    have hev : (2 * j.1) % 2 = 0 := by omega
    have hodd : (2 * j.1 + 1) % 2 ≠ 0 := by omega
    have hd1 : (2 * j.1) / 2 = j.1 := by omega
    have hd2 : (2 * j.1 + 1) / 2 = j.1 := by omega
    simp only [add_zero, hev, hodd, ↓reduceIte, hd1, hd2, cosChar_sub]
    linear_combination
      (cosChar p (j.1 + 1) (c₁.1 : ZMod p) * cosChar p (j.1 + 1) (c₂.1 : ZMod p) +
        sinChar p (j.1 + 1) (c₁.1 : ZMod p) * sinChar p (j.1 + 1) (c₂.1 : ZMod p)) * hsq
  simp_rw [hpair, ← Finset.mul_sum]
  congr 1
  rw [Fin.sum_univ_eq_sum_range (fun j => cosChar p (j + 1) ((c₁.1 : ZMod p) - (c₂.1 : ZMod p))) m]
  refine Finset.sum_bij (fun j _ => j + 1)
    (fun j hj => by simp only [Finset.mem_range] at hj; simp only [Finset.mem_Ico]; omega)
    (fun _ _ _ _ h => by omega)
    (fun k hk => by simp only [Finset.mem_Ico] at hk; exact ⟨k - 1, Finset.mem_range.mpr (by omega), by omega⟩)
    (fun _ _ => rfl)

/-- Every column of `fourierUnembed p m` (`p = 2m + 1`, `m > 0`) has unit Euclidean norm. -/
theorem fourierUnembed_isUnitDictionary {p m : ℕ} [NeZero p] (hp : p = 2 * m + 1) (hm : 0 < m) :
    IsUnitDictionary (fourierUnembed p m) := by
  intro c
  rw [fourierUnembed_gram_apply (by omega : 1 < p) c c]
  simp only [sub_self, cosChar_zero, Finset.sum_const, Nat.card_Ico, add_tsub_cancel_right,
    nsmul_eq_mul, mul_one]
  have hpR : (p : ℝ) = 2 * (m : ℝ) + 1 := by exact_mod_cast hp
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [hpR]; field_simp [hm_ne]; ring

/-- Off-diagonal Gram entries of `fourierUnembed p m` are identically `-1 / (p - 1)` (Simplex ETF!). -/
theorem fourierUnembed_gram_offdiag {p m : ℕ} [NeZero p] (hp : p = 2 * m + 1) (hm : 0 < m)
    {c₁ c₂ : Fin p} (hne : c₁ ≠ c₂) :
    gram (fourierUnembed p m) c₁ c₂ = -(1 / ((p : ℝ) - 1)) := by
  rw [fourierUnembed_gram_apply (by omega : 1 < p) c₁ c₂]
  have hneZ : (c₂.1 : ZMod p) ≠ (c₁.1 : ZMod p) + 0 := by
    rw [add_zero]; intro hEq
    have hval := congrArg ZMod.val hEq
    rw [ZMod.val_natCast_of_lt c₂.2, ZMod.val_natCast_of_lt c₁.2] at hval
    exact hne (Fin.ext hval.symm)
  have hsum : (∑ k ∈ Finset.Ico 1 (m + 1), cosChar p k ((c₁.1 : ZMod p) - (c₂.1 : ZMod p))) =
      -(1 / 2 : ℝ) := by
    have h := nyquist_complete_wrong_eq_neg_half hp hm (c₁.1 : ZMod p) 0 (c₂.1 : ZMod p) hneZ
    unfold fourierLogit at h; simpa only [one_mul, add_zero] using h
  rw [hsum]; ring

/-- **Complete-Spectrum Fourier Unembedding Is a Welch-Optimal Simplex ETF (`SuperpositionWelchInterference` Bridge):**
For every odd modulus `p = 2m + 1 ≥ 3`, `fourierUnembed p m ∈ ℝ^{(p-1) × p}` satisfies exact Welch
equality in `SuperpositionWelchInterference.welch_equality_iff_etf`:
1. Exact tight frame `frameOp U = (p / (p - 1)) • I_{p-1}`, AND
2. Exact Welch coherence `(gram U c₁ c₂)² = welchSq (2 * m) p` for all `c₁ ≠ c₂`! -/
theorem fourierUnembed_is_welch_etf {p m : ℕ} [NeZero p] (hp : p = 2 * m + 1) (hm : 0 < m) :
    frameOp (fourierUnembed p m) =
        ((p : ℝ) / ((2 * m : ℕ) : ℝ)) • (1 : Matrix (Fin (2 * m)) (Fin (2 * m)) ℝ) ∧
    ∀ c₁ c₂ : Fin p, c₁ ≠ c₂ → (gram (fourierUnembed p m) c₁ c₂) ^ 2 = welchSq (2 * m) p := by
  apply (welch_equality_iff_etf (by omega : 0 < 2 * m) (by omega : 2 * m < p)
    (fourierUnembed p m) (fourierUnembed_isUnitDictionary hp hm)).mp
  intro c₁ c₂ hne
  rw [fourierUnembed_gram_offdiag hp hm hne]
  unfold welchSq
  have hpR : (p : ℝ) = 2 * (m : ℝ) + 1 := by exact_mod_cast hp
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  push_cast; rw [hpR]
  exact le_of_eq (by field_simp [hm_ne]; ring)

/-- **Farkas Zero-Leakage Preservation Wall for Complete-Spectrum Fourier Unembeddings:**
Wired directly to `SuperpositionWelchInterference.etf_superposition_editability_tradeoff`: for
every odd modulus `p = 2m + 1 ≥ 3`, target direction `a : Fin (2 * m) → ℝ`, and `τ > 0`, NO
unembedding edit `w` can achieve `τ ≤ a ⬝ᵥ w` with zero leakage across all `p` modular classes
(`(fourierUnembed p m)ᵀ *ᵥ w = 0`). -/
theorem fourierUnembed_farkas_preservation_wall {p m : ℕ} [NeZero p]
    (hp : p = 2 * m + 1) (hm : 0 < m) (a : Fin (2 * m) → ℝ) (τ : ℝ) (hτ : 0 < τ) :
    ¬ ∃ w : Fin (2 * m) → ℝ, (fourierUnembed p m).transpose.mulVec w = 0 ∧ τ ≤ a ⬝ᵥ w :=
  (etf_superposition_editability_tradeoff (by omega : 0 < 2 * m) (by omega : 2 * m < p)
    (fourierUnembed p m) (fourierUnembed_isUnitDictionary hp hm)
    (fun c₁ c₂ hne => ((fourierUnembed_is_welch_etf hp hm).2 c₁ c₂ hne).le) a τ hτ).2

end FourierSimplexETF

end AtlasWhitebox.Superposition.GroupFourierExactRead
