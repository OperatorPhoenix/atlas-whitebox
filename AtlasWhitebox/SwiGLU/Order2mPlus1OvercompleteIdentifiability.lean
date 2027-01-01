import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Order-`(2m+1)` Overcomplete Symmetric-Power Identifiability & Welch Recovery Ceiling

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) lifting `OvercompleteKhatriRaoRecovery` past the degree-5 `Sym²` ceiling
`k ≤ d(d + 1)/2` to arbitrary odd Taylor order `2m + 1` (`m`-fold symmetric-power lifting):

1. **Symmetric-Power Dimension & Strict Domination Over `Sym²` (`OM1`):**
   - `symPowerDim d m := Nat.choose (d + m - 1) m` (exact dimension of `Sym^m(ℝ^d)`).
   - `order_2m_plus_1_strictly_beats_sym2`: for all `d ≥ 2` and `m ≥ 3`,
     `Nat.choose (d + 1) 2 < Nat.choose (d + m - 1) m`.
   - `witness_d4_m3_beats_sym2`: at `d = 4`, `Sym²` saturates at `10` while `Sym³` reaches `20`
     (strictly accommodating `k = 14 > 10` neurons).
2. **`m`-Fold Khatri–Rao Gram–Hadamard Power Law (`OM2`):**
   - `mfoldKhatriRao A`: the `(Fin m → Fin d) × k` matrix with entries `∏ t : Fin m, A (α t) i`.
   - `mfoldKhatriRao_gram_eq_hadamard_pow`: proves `((K_m A)ᵀ * K_m A) i j = ((Aᵀ * A) i j)^m`
     for all `d, k, m : ℕ` (generalizing `khatriRao_gram_eq_hadamard` to arbitrary `m`).
3. **Symmetric-Subspace Rank Ceiling & Overcomplete Impossibility Converse (`OM3`):**
   - `symPowMatrix A`: factors `mfoldKhatriRao A` through `Sym (Fin d) m` (cardinality
     `Nat.choose (d + m - 1) m`).
   - `order_2m_plus_1_overcomplete_rank_ceiling_impossible`: if `k > Fintype.card (Sym (Fin d) m)`,
     NO left-inverse matrix `L` can satisfy `L * symPowMatrix A = 1`, establishing the exact
     algebraic ceiling `k ≤ Nat.choose (d + m - 1) m`.
4. **Welch Coherence Sufficient Recovery Criterion (`OM4`):**
   - `welch_coherence_mfold_gram_injective`: if unit columns of `A` have pairwise coherence
     `|⟨a_i, a_j⟩| ≤ μ` (`i ≠ j`) with `(k - 1) * μ^m < 1`, then the `m`-fold Gram matrix
     `(K_m A)ᵀ * K_m A` is strictly diagonally dominant and hence injective (`ker = 0`), certifying
     full column rank of `K_m A` and exact overcomplete identifiability!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.Order2mPlus1OvercompleteIdentifiability

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

noncomputable section

/-! ## Section 1: Symmetric-Power Capacity Ceiling & Separation from `Sym²` (`OM1`) -/

/-- Exact dimension of the `m`-th symmetric tensor power `Sym^m(ℝ^d)`: `C(d + m - 1, m)`. -/
def symPowerDim (d m : ℕ) : ℕ :=
  Nat.choose (d + m - 1) m

/-- For `d ≥ 2`, `C(d + 1, 2) < C(d + 2, 3)`. -/
private lemma choose_d_plus_1_two_lt_three {d : ℕ} (hd : 2 ≤ d) :
    Nat.choose (d + 1) 2 < Nat.choose (d + 2) 3 := by
  have h1 : 2 * Nat.choose (d + 1) 2 = (d + 1) * d := by
    have := Nat.choose_two_right (d + 1)
    have hsub : d + 1 - 1 = d := by omega
    rw [hsub] at this
    have hdvd : 2 ∣ (d + 1) * d := by
      rcases Nat.even_or_odd d with ⟨r, rfl⟩ | ⟨r, rfl⟩
      · exact ⟨(r + r + 1) * r, by ring⟩
      · exact ⟨(r + 1) * (2 * r + 1), by ring⟩
    omega
  have h2 : 6 * Nat.choose (d + 2) 3 = (d + 2) * (d + 1) * d := by
    have hrec := Nat.choose_succ_right_eq (d + 2) 2
    have hsub : d + 2 - 2 = d := by omega
    rw [hsub] at hrec
    have h2' : 2 * Nat.choose (d + 2) 2 = (d + 2) * (d + 1) := by
      have := Nat.choose_two_right (d + 2)
      have hsub2 : d + 2 - 1 = d + 1 := by omega
      rw [hsub2] at this
      have hdvd : 2 ∣ (d + 2) * (d + 1) := by
        rcases Nat.even_or_odd d with ⟨r, rfl⟩ | ⟨r, rfl⟩
        · exact ⟨(r + 1) * (2 * r + 1), by ring⟩
        · exact ⟨(2 * r + 3) * (r + 1), by ring⟩
      omega
    nlinarith
  nlinarith

/-- For `d ≥ 2`, `symPowerDim d m` is strictly increasing in `m` for `m ≥ 2`. -/
private lemma symPowerDim_step_lt {d m : ℕ} (hd : 2 ≤ d) (hm : 1 ≤ m) :
    Nat.choose (d + m - 1) m < Nat.choose (d + m) (m + 1) := by
  have hpascal : Nat.choose (d + m) (m + 1) =
      Nat.choose (d + m - 1) m + Nat.choose (d + m - 1) (m + 1) := by
    have hrew : d + m = (d + m - 1) + 1 := by omega
    conv_lhs => rw [hrew]
    exact Nat.choose_succ_succ (d + m - 1) m
  have hpos : 0 < Nat.choose (d + m - 1) (m + 1) :=
    Nat.choose_pos (by omega)
  omega

/-- **Strict Overcomplete Separation (`OM1`):**
for all ambient dimensions `d ≥ 2` and lifting orders `m ≥ 3`, the order-`(2m+1)` symmetric-power
ceiling `C(d + m - 1, m)` strictly exceeds the degree-5 `Sym²` ceiling `C(d + 1, 2)`. -/
theorem order_2m_plus_1_strictly_beats_sym2 (d m : ℕ) (hd : 2 ≤ d) (hm : 3 ≤ m) :
    Nat.choose (d + 1) 2 < symPowerDim d m := by
  unfold symPowerDim
  induction m with
  | zero => omega
  | succ k ih =>
      by_cases hk : k = 2
      · subst hk
        simpa using choose_d_plus_1_two_lt_three hd
      · have hk3 : 3 ≤ k := by omega
        have hprev := ih hk3
        have hstep := symPowerDim_step_lt hd (by omega : 1 ≤ k)
        have hrew : d + (k + 1) - 1 = d + k := by omega
        rw [hrew]
        exact lt_trans hprev hstep

/-- Concrete `d = 4` witness: `Sym²` caps at `10`, while `Sym³` reaches `20` (`14` fits easily). -/
theorem witness_d4_m3_beats_sym2 :
    symPowerDim 4 2 = 10 ∧ symPowerDim 4 3 = 20 ∧ symPowerDim 4 2 < 14 ∧ 14 ≤ symPowerDim 4 3 := by
  decide

/-! ## Section 2: `m`-Fold Khatri–Rao Gram–Hadamard Power Identity (`OM2`) -/

/-- `m`-fold self-Khatri–Rao lifted matrix `(K_m A)_{α, i} = ∏ t : Fin m, A (α t) i`. -/
def mfoldKhatriRao {d k : Type*} (m : ℕ) (A : Matrix d k ℝ) :
    Matrix (Fin m → d) k ℝ :=
  Matrix.of fun α i => ∏ t : Fin m, A (α t) i

@[simp] theorem mfoldKhatriRao_apply {d k : Type*} (m : ℕ) (A : Matrix d k ℝ)
    (α : Fin m → d) (i : k) :
    mfoldKhatriRao m A α i = ∏ t : Fin m, A (α t) i := rfl

/-- **Exact `m`-Fold Gram–Hadamard Power Law (`OM2`):**
`((K_m A)ᵀ * (K_m A))_{i, j} = ((Aᵀ * A)_{i, j})^m` for every `d, k, m`. -/
theorem mfoldKhatriRao_gram_eq_hadamard_pow {d k : Type*} [Fintype d]
    (m : ℕ) (A : Matrix d k ℝ) (i j : k) :
    ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i j = ((Aᵀ * A) i j) ^ m := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, mfoldKhatriRao_apply]
  calc (∑ α : Fin m → d, (∏ t : Fin m, A (α t) i) * (∏ t : Fin m, A (α t) j))
      = ∑ α : Fin m → d, ∏ t : Fin m, (A (α t) i * A (α t) j) := by
        refine Finset.sum_congr rfl fun α _ => (Finset.prod_mul_distrib).symm
    _ = ∏ _t : Fin m, (∑ p : d, A p i * A p j) :=
        (Fintype.prod_sum (fun (_ : Fin m) (p : d) => A p i * A p j)).symm
    _ = (∑ p : d, A p i * A p j) ^ m := by
        simp [Finset.prod_const, Fintype.card_fin]

/-! ## Section 3: Symmetric-Subspace Ceiling & Overcomplete Rank Impossibility (`OM3`) -/

/-- Exact symmetric monomial matrix `S_m(A)` indexed by unordered multisets `s : Sym (Fin d) m`. -/
def symPowMatrix {d k : ℕ} (m : ℕ) (A : Matrix (Fin d) (Fin k) ℝ) :
    Matrix (Sym (Fin d) m) (Fin k) ℝ :=
  Matrix.of fun s i => (s.val.map (fun p => A p i)).prod

/-- **Overcomplete Rank Ceiling Impossibility (`OM3`):**
whenever `k > Fintype.card (Sym (Fin d) m)`, NO left-inverse matrix `L` can satisfy
`L * symPowMatrix m A = 1` (since `mulVecLin` cannot inject `ℝ^k` into a strictly smaller space). -/
theorem order_2m_plus_1_overcomplete_rank_ceiling_impossible {d k m : ℕ}
    (hgt : Fintype.card (Sym (Fin d) m) < k)
    (A : Matrix (Fin d) (Fin k) ℝ) :
    ¬ ∃ L : Matrix (Fin k) (Sym (Fin d) m) ℝ, L * symPowMatrix m A = 1 := by
  rintro ⟨L, hL⟩
  have hinj : Function.Injective (symPowMatrix m A).mulVecLin := by
    intro u v huv
    have h1 := congrArg (L.mulVecLin) huv
    simp only [Matrix.mulVecLin_apply, Matrix.mulVec_mulVec, hL, Matrix.one_mulVec] at h1
    exact h1
  have hle : Module.finrank ℝ (Fin k → ℝ) ≤ Module.finrank ℝ (Sym (Fin d) m → ℝ) :=
    LinearMap.finrank_le_finrank_of_injective hinj
  simp only [Module.finrank_pi, Fintype.card_fin] at hle
  omega

/-- Exact cardinality bridge: `Fintype.card (Sym (Fin d) m) = Nat.choose (d + m - 1) m` for `d ≥ 1`. -/
theorem card_sym_eq_symPowerDim {d m : ℕ} (_hd : 0 < d) :
    Fintype.card (Sym (Fin d) m) = symPowerDim d m := by
  rw [Sym.card_sym_eq_choose, Fintype.card_fin]
  rfl

/-! ## Section 4: Welch Coherence Sufficient Recovery Criterion (`OM4`) -/

/-- **Welch Coherence `m`-Fold Recovery Criterion (`OM4`):**
if unit columns of `A` (`((Aᵀ * A) i i) = 1`) satisfy pairwise mutual coherence
`|((Aᵀ * A) i j)| ≤ μ` for all `i ≠ j` with `(k - 1) * μ^m < 1`, then the `m`-fold Khatri–Rao
Gram matrix `(K_m A)ᵀ * K_m A` has trivial kernel (`mulVec` injective), certifying full column
rank of `mfoldKhatriRao m A`! -/
theorem welch_coherence_mfold_gram_injective {d k m : ℕ}
    (A : Matrix (Fin d) (Fin k) ℝ) (μ : ℝ)
    (hμ : 0 ≤ μ)
    (hunit : ∀ i : Fin k, (Aᵀ * A) i i = 1)
    (hcoh : ∀ i j : Fin k, i ≠ j → |(Aᵀ * A) i j| ≤ μ)
    (hwelch : ((k - 1 : ℕ) : ℝ) * μ ^ m < 1) :
    Function.Injective ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A).mulVec := by
  intro u v huv
  have hsub : ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) *ᵥ (u - v) = 0 := by
    rw [Matrix.mulVec_sub, huv, sub_self]
  suffices hz : u - v = 0 by exact sub_eq_zero.mp hz
  set w : Fin k → ℝ := u - v
  by_contra hne
  have hex : ∃ i₀ : Fin k, w i₀ ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  have hkpos : Nonempty (Fin k) := ⟨hex.choose⟩
  obtain ⟨i₀, _, hi₀max⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin k))
    (fun i => |w i|) Finset.univ_nonempty
  have hw0 : 0 < |w i₀| := by
    rcases hex with ⟨j, hj⟩
    exact lt_of_lt_of_le (abs_pos.mpr hj) (hi₀max j (Finset.mem_univ j))
  have hrow := congrFun hsub i₀
  simp only [Matrix.mulVec, dotProduct, Pi.zero_apply] at hrow
  have hsplit :
      ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ i₀ * w i₀ +
        ∑ j ∈ Finset.univ.erase i₀,
          ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j * w j = 0 := by
    have hadd := Finset.add_sum_erase (Finset.univ : Finset (Fin k))
      (fun j => ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j * w j) (Finset.mem_univ i₀)
    exact hadd.trans hrow
  have hdiag : ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ i₀ = 1 := by
    rw [mfoldKhatriRao_gram_eq_hadamard_pow, hunit i₀, one_pow]
  rw [hdiag, one_mul] at hsplit
  have hwi₀_eq : w i₀ = -(∑ j ∈ Finset.univ.erase i₀,
      ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j * w j) := by linarith
  have habs_le : |w i₀| ≤
      ∑ j ∈ Finset.univ.erase i₀,
        |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j| * |w j| := by
    rw [hwi₀_eq, abs_neg]
    calc |∑ j ∈ Finset.univ.erase i₀,
            ((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j * w j|
        ≤ ∑ j ∈ Finset.univ.erase i₀,
            |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j * w j| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j ∈ Finset.univ.erase i₀,
            |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j| * |w j| := by
          refine Finset.sum_congr rfl fun j _ => abs_mul _ _
  have hoff : ∑ j ∈ Finset.univ.erase i₀,
      |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j| * |w j| ≤
      ((k - 1 : ℕ) : ℝ) * μ ^ m * |w i₀| := by
    calc ∑ j ∈ Finset.univ.erase i₀,
            |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j| * |w j|
        ≤ ∑ _j ∈ Finset.univ.erase i₀, (μ ^ m * |w i₀|) := by
          refine Finset.sum_le_sum fun j hj => ?_
          have hne_ji : i₀ ≠ j := (Finset.mem_erase.mp hj).1.symm
          have hg : |((mfoldKhatriRao m A)ᵀ * mfoldKhatriRao m A) i₀ j| ≤ μ ^ m := by
            rw [mfoldKhatriRao_gram_eq_hadamard_pow, abs_pow]
            exact pow_le_pow_left₀ (abs_nonneg _) (hcoh i₀ j hne_ji) m
          have hwm : |w j| ≤ |w i₀| := hi₀max j (Finset.mem_univ j)
          exact mul_le_mul hg hwm (abs_nonneg _) (pow_nonneg hμ m)
      _ = ((Finset.univ.erase i₀).card : ℝ) * (μ ^ m * |w i₀|) := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((k - 1 : ℕ) : ℝ) * μ ^ m * |w i₀| := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_fin]
          ring
  have hlt : ((k - 1 : ℕ) : ℝ) * μ ^ m * |w i₀| < 1 * |w i₀| :=
    mul_lt_mul_of_pos_right hwelch hw0
  linarith

end

end AtlasWhitebox.SwiGLU.Order2mPlus1OvercompleteIdentifiability
