import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty
import AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Coupled `Wd`-Hadamard-Gram Even/Odd `SwiGLU` Bound & Khatri–Rao Differential Jacobian Law

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing both remaining verification bottlenecks identified in Wave 5 and
Wave 6:

1. **Exact `silu` Half-Slope Even/Odd Split (`CH1`):**
   - `siluOddHalf z := siluReal z - z / 2` satisfies `|siluOddHalf z| ≤ |z| / 2` and
     `(siluOddHalf z)² ≤ z² / 4` globally on `ℝ` (`siluOddHalf_bounds`, calculus-free!), splitting
     every `SwiGLU` write into an exact quadratic half `(1/2) Wd ((Wg x) ⊙ (Wu x))` plus a half-scale
     odd remainder.
2. **Coupled `d_out × d_out` `Wd`-Hadamard-Gram Bound (`CH2`):**
   - Because the even half `(1/2) Wd (Wgᵀ ⊙ Wuᵀ)ᵀ (x ⊗ x)` is linear outside `x ⊗ x`, applying
     `transpose_op_norm_sq_le_of_gram_le` to `M = (Wgᵀ ⊙ Wuᵀ) Wdᵀ` folds `Wd` cancellation
     **directly inside the `m × m` PSD matrix `Wd ((Wg Wgᵀ) ∘ (Wu Wuᵀ)) Wdᵀ`** without ever
     allocating `d_in²` (`swiglu_even_half_coupled_gram_sq_bound`)!
   - Combining even + odd halves (`swiglu_coupled_even_odd_l2_ball_bound`) tightens the uncoupled
     Khatri–Rao bound `R² √(λ_d λ_kr)` to `(1/2) R² (√λ_coupled + √(λ_d λ_kr))`!
3. **Khatri–Rao Differential Jacobian Lipschitz Bound (`CH3` — Breaking the Multi-Layer `L_unit` Wall):**
   - `swiglu_khatriRao_jacobian_lipschitz_bound`: replaces the loose 3-spectral product
     `3 R ‖Wd‖_op ‖Wg‖_op ‖Wu‖_op` (`~9,000`/block on `Qwen2.5-1.5B`, which compounded to `6.06e18`
     across 4 blocks in Wave 6!) with **`3 R √(λ_d λ_kr) ‖x' - x‖₂`** by factoring both
     `x' ⊗ (x' - x)` and `(x' - x) ⊗ x` through `K = Wgᵀ ⊙ Wuᵀ`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty
open AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

/-! ## Section 1: Exact `silu` Half-Slope Split (`CH1`) -/

section SiluHalfSlopeSplit

/-- Odd `silu` component `siluReal z - z / 2 = (z / 2) tanh(z / 2)`. -/
noncomputable def siluOddHalf (z : ℝ) : ℝ :=
  siluReal z - z / 2

theorem siluReal_eq_half_add_oddHalf (z : ℝ) :
    siluReal z = (1 / 2 : ℝ) * z + siluOddHalf z := by
  unfold siluOddHalf
  ring

/-- **Global Half-Slope Bound on `siluOddHalf` (`CH1`, Calculus-Free):**
`|siluReal z - z / 2| ≤ |z| / 2` and `(siluReal z - z / 2)² ≤ z² / 4` for ALL `z ∈ ℝ`! -/
theorem siluOddHalf_bounds (z : ℝ) :
    |siluReal z - z / 2| ≤ |z| / 2 ∧ (siluReal z - z / 2) ^ 2 ≤ z ^ 2 / 4 := by
  have hexp_pos : 0 < Real.exp (-z) := Real.exp_pos (-z)
  have hden_pos : 0 < 1 + Real.exp (-z) := by linarith
  have h2den_pos : 0 < 2 * (1 + Real.exp (-z)) := by linarith
  have hfrac : siluReal z - z / 2 =
      z * ((1 - Real.exp (-z)) / (2 * (1 + Real.exp (-z)))) := by
    unfold siluReal
    field_simp [hden_pos.ne']
    ring
  have hratio_abs : |(1 - Real.exp (-z)) / (2 * (1 + Real.exp (-z)))| ≤ 1 / 2 := by
    rw [abs_div, abs_of_pos h2den_pos, div_le_div_iff₀ h2den_pos (by norm_num)]
    have habs_num : |1 - Real.exp (-z)| ≤ 1 + Real.exp (-z) :=
      abs_le.mpr ⟨by linarith, by linarith⟩
    linarith
  have habs_bound : |siluReal z - z / 2| ≤ |z| / 2 := by
    rw [hfrac, abs_mul]
    calc |z| * |(1 - Real.exp (-z)) / (2 * (1 + Real.exp (-z)))|
        ≤ |z| * (1 / 2) := mul_le_mul_of_nonneg_left hratio_abs (abs_nonneg z)
      _ = |z| / 2 := by ring
  refine ⟨habs_bound, ?_⟩
  have hsq := pow_le_pow_left₀ (abs_nonneg _) habs_bound 2
  rw [sq_abs, div_pow, sq_abs] at hsq
  linarith

end SiluHalfSlopeSplit

/-! ## Section 2: Coupled `m × m` `Wd`-Hadamard-Gram Even+Odd Ball Warranty (`CH2`) -/

section CoupledWdHadamardGram

/-- **Coupled `Wd`-Hadamard-Gram Quadratic Bound on the Even `SwiGLU` Half (`CH2`):**
folds `Wd` cancellation directly inside the `m × m` PSD matrix
`G_c = Wd * ((Wg Wgᵀ) ∘ (Wu Wuᵀ)) * Wdᵀ` with zero `d_in²` allocation! -/
theorem swiglu_even_half_coupled_gram_sq_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin m) (Fin p) ℝ)
    (lam_c R : ℝ) (hlc : 0 ≤ lam_c)
    (hc_gram : ∀ y : Fin m → ℝ,
      (∑ k1 : Fin m, ∑ k2 : Fin m,
        y k1 * (Wd * Matrix.of (fun i j => (Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) *
          Wd.transpose) k1 k2 * y k2) ≤ lam_c * (∑ k : Fin m, (y k) ^ 2))
    (x : Fin n → ℝ) (hx : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2) :
    (∑ k : Fin m, (∑ i : Fin p,
      Wd k i * ((1 / 2 : ℝ) * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) ^ 2) ≤
      (1 / 4 : ℝ) * lam_c * R ^ 4 := by
  let K : Matrix (Fin n × Fin n) (Fin p) ℝ := khatriRao Wg.transpose Wu.transpose
  let M : Matrix (Fin n × Fin n) (Fin m) ℝ := K * Wd.transpose
  have hKtK : K.transpose * K =
      Matrix.of (fun i j => (Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) := by
    ext i j
    have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wu.transpose i j
    simp only [Matrix.transpose_transpose, Matrix.of_apply] at hkr ⊢
    exact hkr
  have hMtM : M.transpose * M =
      Wd * Matrix.of (fun i j => (Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * Wd.transpose := by
    dsimp [M]
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, ← Matrix.mul_assoc, Matrix.mul_assoc Wd, hKtK]
  have hM_gram : ∀ y : Fin m → ℝ,
      (∑ k1 : Fin m, ∑ k2 : Fin m, y k1 * (M.transpose * M) k1 k2 * y k2) ≤
        lam_c * (∑ k : Fin m, (y k) ^ 2) := by
    intro y
    rw [hMtM]
    exact hc_gram y
  let u_xx : Fin n × Fin n → ℝ := fun ab => x ab.1 * x ab.2
  have hdual := transpose_op_norm_sq_le_of_gram_le M lam_c hlc hM_gram u_xx
  have hM_dot : ∀ k : Fin m,
      (∑ ab : Fin n × Fin n, M ab k * u_xx ab) =
        ∑ i : Fin p, Wd k i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
    intro k
    have hK_dot : ∀ i : Fin p,
        (∑ ab : Fin n × Fin n, K ab i * u_xx ab) =
          (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b) := by
      intro i
      dsimp [K, u_xx]
      rw [Fintype.sum_prod_type, Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => by ring
    calc (∑ ab : Fin n × Fin n, M ab k * u_xx ab)
        = ∑ ab : Fin n × Fin n, (∑ i : Fin p, K ab i * Wd k i) * u_xx ab := by
            refine Finset.sum_congr rfl fun ab _ => ?_
            simp [M, Matrix.mul_apply]
      _ = ∑ ab : Fin n × Fin n, ∑ i : Fin p, Wd k i * (K ab i * u_xx ab) := by
            refine Finset.sum_congr rfl fun ab _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin p, ∑ ab : Fin n × Fin n, Wd k i * (K ab i * u_xx ab) := Finset.sum_comm
      _ = ∑ i : Fin p, Wd k i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.mul_sum, hK_dot i]
  have huxx_norm : (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2) ≤ R ^ 4 := by
    dsimp [u_xx]
    rw [Fintype.sum_prod_type, kron_self_norm_sq x]
    calc ((∑ a : Fin n, (x a) ^ 2)) ^ 2
        ≤ (R ^ 2) ^ 2 := pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hx 2
      _ = R ^ 4 := by ring
  have hlhs_eq :
      (∑ k : Fin m, (∑ i : Fin p,
        Wd k i * ((1 / 2 : ℝ) * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) ^ 2) =
      (1 / 4 : ℝ) * (∑ k : Fin m, (∑ ab : Fin n × Fin n, M ab k * u_xx ab) ^ 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [hM_dot k]
    have hpull : (∑ i : Fin p, Wd k i * ((1 / 2 : ℝ) * ((∑ a, Wg i a * x a) * (∑ b, Wu i b * x b)))) =
        (1 / 2 : ℝ) * (∑ i : Fin p, Wd k i * ((∑ a, Wg i a * x a) * (∑ b, Wu i b * x b))) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hpull]
    ring
  rw [hlhs_eq]
  calc (1 / 4 : ℝ) * (∑ k : Fin m, (∑ ab : Fin n × Fin n, M ab k * u_xx ab) ^ 2)
      ≤ (1 / 4 : ℝ) * (lam_c * (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2)) :=
        mul_le_mul_of_nonneg_left hdual (by norm_num)
    _ ≤ (1 / 4 : ℝ) * (lam_c * R ^ 4) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left huxx_norm hlc) (by norm_num)
    _ = (1 / 4 : ℝ) * lam_c * R ^ 4 := by ring

/-- **Combined Coupled Even + Odd `SwiGLU` Ball Bound:**
`‖F(x)‖₂ ≤ (1 / 2) R² (√lam_c + √(lam_d * lam_kr))` across all `‖x‖₂ ≤ R`! -/
theorem swiglu_coupled_even_odd_l2_ball_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin m) (Fin p) ℝ)
    (lam_c lam_kr lam_d R : ℝ)
    (hlc : 0 ≤ lam_c) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R)
    (hc_gram : ∀ y : Fin m → ℝ,
      (∑ k1 : Fin m, ∑ k2 : Fin m,
        y k1 * (Wd * Matrix.of (fun i j => (Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) *
          Wd.transpose) k1 k2 * y k2) ≤ lam_c * (∑ k : Fin m, (y k) ^ 2))
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x : Fin n → ℝ) (hx : vecL2 x ≤ R) :
    vecL2 (fun k => ∑ i : Fin p,
      Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))) ≤
      (1 / 2 : ℝ) * R ^ 2 * (Real.sqrt lam_c + Real.sqrt (lam_d * lam_kr)) := by
  have hx_sq : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x]
    exact pow_le_pow_left₀ (vecL2_nonneg x) hx 2
  let f_even : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * ((1 / 2 : ℝ) * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))
  let f_odd : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * (siluOddHalf (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))
  have hsplit : (fun k => ∑ i : Fin p,
      Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))) =
      fun k => f_even k + f_odd k := by
    ext k
    dsimp [f_even, f_odd]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [siluReal_eq_half_add_oddHalf]
    ring
  rw [hsplit]
  -- Bound `vecL2 f_even ≤ (1/2) R² √lam_c`
  have heven_sq := swiglu_even_half_coupled_gram_sq_bound Wg Wu Wd lam_c R hlc hc_gram x hx_sq
  have heven_l2 : vecL2 f_even ≤ (1 / 2 : ℝ) * R ^ 2 * Real.sqrt lam_c := by
    have hrt := Real.sqrt_le_sqrt heven_sq
    have hrhs : Real.sqrt ((1 / 4 : ℝ) * lam_c * R ^ 4) =
        (1 / 2 : ℝ) * R ^ 2 * Real.sqrt lam_c := by
      have hrew : (1 / 4 : ℝ) * lam_c * R ^ 4 = ((1 / 2 : ℝ) * R ^ 2) ^ 2 * lam_c := by ring
      rw [hrew, Real.sqrt_mul (sq_nonneg _),
        Real.sqrt_sq (mul_nonneg (by norm_num) (sq_nonneg R))]
    rwa [hrhs] at hrt
  -- Bound `vecL2 f_odd ≤ (1/2) R² √(lam_d * lam_kr)` using `(siluOddHalf z)² ≤ z² / 4`!
  let K : Matrix (Fin n × Fin n) (Fin p) ℝ := khatriRao Wg.transpose Wu.transpose
  have hK_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2) := by
    intro z
    have hEq : (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) =
        ∑ i : Fin p, ∑ j : Fin p,
          z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wu.transpose i j
      simp only [Matrix.transpose_transpose] at hkr
      rw [hkr]
    rw [hEq]
    exact hkr_gram z
  let u_xx : Fin n × Fin n → ℝ := fun ab => x ab.1 * x ab.2
  have hdual := transpose_op_norm_sq_le_of_gram_le K lam_kr hlkr hK_gram u_xx
  have hodd_sq : (∑ k : Fin m, (f_odd k) ^ 2) ≤ (1 / 4 : ℝ) * (lam_d * lam_kr) * R ^ 4 := by
    let v_odd : Fin p → ℝ := fun i =>
      siluOddHalf (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)
    have hv_le : (∑ i : Fin p, (v_odd i) ^ 2) ≤
        (1 / 4 : ℝ) * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u_xx ab) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have hKd : (∑ ab : Fin n × Fin n, K ab i * u_xx ab) =
          (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b) := by
        dsimp [K, u_xx]
        rw [Fintype.sum_prod_type, Finset.sum_mul]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => by ring
      rw [hKd]
      dsimp [v_odd]
      have hb := (siluOddHalf_bounds (∑ a : Fin n, Wg i a * x a)).2
      unfold siluOddHalf at *
      calc ((siluReal (∑ a, Wg i a * x a) - (∑ a, Wg i a * x a) / 2) * (∑ b, Wu i b * x b)) ^ 2
          = (siluReal (∑ a, Wg i a * x a) - (∑ a, Wg i a * x a) / 2) ^ 2 * (∑ b, Wu i b * x b) ^ 2 :=
            mul_pow _ _ 2
        _ ≤ ((∑ a, Wg i a * x a) ^ 2 / 4) * (∑ b, Wu i b * x b) ^ 2 :=
            mul_le_mul_of_nonneg_right hb (sq_nonneg _)
        _ = (1 / 4 : ℝ) * ((∑ a, Wg i a * x a) * (∑ b, Wu i b * x b)) ^ 2 := by ring
    have huxx_norm : (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2) ≤ R ^ 4 := by
      dsimp [u_xx]
      rw [Fintype.sum_prod_type, kron_self_norm_sq x]
      calc ((∑ a : Fin n, (x a) ^ 2)) ^ 2
          ≤ (R ^ 2) ^ 2 := pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hx_sq 2
        _ = R ^ 4 := by ring
    calc (∑ k : Fin m, (f_odd k) ^ 2)
        ≤ lam_d * (∑ i : Fin p, (v_odd i) ^ 2) := hd_op v_odd
      _ ≤ lam_d * ((1 / 4 : ℝ) * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u_xx ab) ^ 2) :=
          mul_le_mul_of_nonneg_left hv_le hld
      _ ≤ lam_d * ((1 / 4 : ℝ) * (lam_kr * (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdual (by norm_num)) hld
      _ ≤ lam_d * ((1 / 4 : ℝ) * (lam_kr * R ^ 4)) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left huxx_norm hlkr) (by norm_num)) hld
      _ = (1 / 4 : ℝ) * (lam_d * lam_kr) * R ^ 4 := by ring
  have hodd_l2 : vecL2 f_odd ≤ (1 / 2 : ℝ) * R ^ 2 * Real.sqrt (lam_d * lam_kr) := by
    have hrt := Real.sqrt_le_sqrt hodd_sq
    have hrhs : Real.sqrt ((1 / 4 : ℝ) * (lam_d * lam_kr) * R ^ 4) =
        (1 / 2 : ℝ) * R ^ 2 * Real.sqrt (lam_d * lam_kr) := by
      have hrew : (1 / 4 : ℝ) * (lam_d * lam_kr) * R ^ 4 =
          ((1 / 2 : ℝ) * R ^ 2) ^ 2 * (lam_d * lam_kr) := by ring
      rw [hrew, Real.sqrt_mul (sq_nonneg _),
        Real.sqrt_sq (mul_nonneg (by norm_num) (sq_nonneg R))]
    rwa [hrhs] at hrt
  have htri := vecL2_add_le f_even f_odd
  have _ := hR
  linarith

end CoupledWdHadamardGram

/-! ## Section 3: Khatri–Rao Differential Jacobian Bound (`CH3`) -/

section KhatriRaoJacobianLipschitz

private lemma kron_pair_norm_sq {n : ℕ} (u v : Fin n → ℝ) :
    (∑ ab : Fin n × Fin n, (u ab.1 * v ab.2) ^ 2) =
      (∑ a : Fin n, (u a) ^ 2) * (∑ b : Fin n, (v b) ^ 2) := by
  rw [Fintype.sum_prod_type]
  calc (∑ a : Fin n, ∑ b : Fin n, (u a * v b) ^ 2)
      = ∑ a : Fin n, ∑ b : Fin n, (u a) ^ 2 * (v b) ^ 2 := by
          refine Finset.sum_congr rfl fun a _ =>
            Finset.sum_congr rfl fun b _ => mul_pow (u a) (v b) 2
    _ = ∑ a : Fin n, (u a) ^ 2 * (∑ b : Fin n, (v b) ^ 2) := by
          refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
    _ = (∑ a : Fin n, (u a) ^ 2) * (∑ b : Fin n, (v b) ^ 2) := (Finset.sum_mul _ _ _).symm

/-- **Khatri–Rao Differential Jacobian Lipschitz Bound (`CH3`):**
across ALL `‖x‖₂ ≤ R, ‖x'‖₂ ≤ R`, `‖F(x') - F(x)‖₂ ≤ 3 R √(lam_d * lam_kr) ‖x' - x‖₂` —
replacing `‖Wg‖_op ‖Wu‖_op` in multi-layer `L_unit` with the much smaller Hadamard-Gram `√lam_kr`! -/
theorem swiglu_khatriRao_jacobian_lipschitz_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_kr lam_d R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x x' : Fin n → ℝ) (hx : vecL2 x ≤ R) (hx' : vecL2 x' ≤ R) :
    vecL2 (fun k =>
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * x' b))) -
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) ≤
      3 * R * Real.sqrt (lam_d * lam_kr) * vecL2 (fun j => x' j - x j) := by
  let δ : Fin n → ℝ := fun j => x' j - x j
  have hx_sq : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x]
    exact pow_le_pow_left₀ (vecL2_nonneg x) hx 2
  have hx'_sq : (∑ j : Fin n, (x' j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x']
    exact pow_le_pow_left₀ (vecL2_nonneg x') hx' 2
  have hδ_sq : (∑ j : Fin n, (δ j) ^ 2) = (vecL2 δ) ^ 2 := (vecL2_sq δ).symm
  let K : Matrix (Fin n × Fin n) (Fin p) ℝ := khatriRao Wg.transpose Wu.transpose
  have hK_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2) := by
    intro z
    have hEq : (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) =
        ∑ i : Fin p, ∑ j : Fin p,
          z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wu.transpose i j
      simp only [Matrix.transpose_transpose] at hkr
      rw [hkr]
    rw [hEq]
    exact hkr_gram z
  have hK_dot_pair : ∀ (u v : Fin n → ℝ) (i : Fin p),
      (∑ ab : Fin n × Fin n, K ab i * (u ab.1 * v ab.2)) =
        (∑ a : Fin n, Wg i a * u a) * (∑ b : Fin n, Wu i b * v b) := by
    intro u v i
    dsimp [K]
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  let f1 : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * δ b))
  let f2 : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * ((siluReal (∑ a : Fin n, Wg i a * x' a) - siluReal (∑ a : Fin n, Wg i a * x a)) *
      (∑ b : Fin n, Wu i b * x b))
  have hsplit : (fun k =>
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * x' b))) -
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) =
      fun k => f1 k + f2 k := by
    ext k
    dsimp [f1, f2]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hwu_diff : (∑ b : Fin n, Wu i b * x' b) - (∑ b : Fin n, Wu i b * x b) =
        ∑ b : Fin n, Wu i b * δ b := by
      dsimp [δ]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun b _ => by ring
    rw [← hwu_diff]
    ring
  rw [hsplit]
  -- Bound `vecL2 f1 ≤ R * √(lam_d * lam_kr) * vecL2 δ`
  let u1 : Fin n × Fin n → ℝ := fun ab => x' ab.1 * δ ab.2
  have hdual1 := transpose_op_norm_sq_le_of_gram_le K lam_kr hlkr hK_gram u1
  have hu1_sq : (∑ ab : Fin n × Fin n, (u1 ab) ^ 2) ≤ R ^ 2 * (vecL2 δ) ^ 2 := by
    dsimp [u1]
    rw [kron_pair_norm_sq x' δ, hδ_sq]
    exact mul_le_mul_of_nonneg_right hx'_sq (sq_nonneg _)
  have hf1_sq : (∑ k : Fin m, (f1 k) ^ 2) ≤ (R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by
    let v1 : Fin p → ℝ := fun i =>
      siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * δ b)
    have hv1 : (∑ i : Fin p, (v1 i) ^ 2) ≤ ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u1 ab) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [hK_dot_pair x' δ i]
      dsimp [v1]
      rw [mul_pow, mul_pow]
      exact mul_le_mul_of_nonneg_right (siluReal_sq_le_sq _) (sq_nonneg _)
    calc (∑ k : Fin m, (f1 k) ^ 2)
        ≤ lam_d * (∑ i : Fin p, (v1 i) ^ 2) := hd_op v1
      _ ≤ lam_d * (∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u1 ab) ^ 2) :=
          mul_le_mul_of_nonneg_left hv1 hld
      _ ≤ lam_d * (lam_kr * (∑ ab : Fin n × Fin n, (u1 ab) ^ 2)) :=
          mul_le_mul_of_nonneg_left hdual1 hld
      _ ≤ lam_d * (lam_kr * (R ^ 2 * (vecL2 δ) ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu1_sq hlkr) hld
      _ = (R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by ring
  have hf1_l2 : vecL2 f1 ≤ R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
    have hrt := Real.sqrt_le_sqrt hf1_sq
    have hrhs : Real.sqrt ((R * vecL2 δ) ^ 2 * (lam_d * lam_kr)) =
        R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg hR (vecL2_nonneg δ))]
      ring
    rwa [hrhs] at hrt
  -- Bound `vecL2 f2 ≤ 2 * R * √(lam_d * lam_kr) * vecL2 δ`
  let u2 : Fin n × Fin n → ℝ := fun ab => δ ab.1 * x ab.2
  have hdual2 := transpose_op_norm_sq_le_of_gram_le K lam_kr hlkr hK_gram u2
  have hu2_sq : (∑ ab : Fin n × Fin n, (u2 ab) ^ 2) ≤ (vecL2 δ) ^ 2 * R ^ 2 := by
    dsimp [u2]
    rw [kron_pair_norm_sq δ x, hδ_sq]
    exact mul_le_mul_of_nonneg_left hx_sq (sq_nonneg _)
  have hf2_sq : (∑ k : Fin m, (f2 k) ^ 2) ≤ (2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by
    let v2 : Fin p → ℝ := fun i =>
      (siluReal (∑ a : Fin n, Wg i a * x' a) - siluReal (∑ a : Fin n, Wg i a * x a)) *
        (∑ b : Fin n, Wu i b * x b)
    have hv2 : (∑ i : Fin p, (v2 i) ^ 2) ≤
        4 * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u2 ab) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [hK_dot_pair δ x i]
      dsimp [v2]
      have hwg_diff : (∑ a : Fin n, Wg i a * x' a) - (∑ a : Fin n, Wg i a * x a) =
          ∑ a : Fin n, Wg i a * δ a := by
        dsimp [δ]
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun a _ => by ring
      have hlip := siluReal_global_two_lipschitz
        (∑ a : Fin n, Wg i a * x' a) (∑ a : Fin n, Wg i a * x a)
      rw [hwg_diff] at hlip
      have hlip_sq := pow_le_pow_left₀ (abs_nonneg _) hlip 2
      rw [sq_abs, mul_pow, sq_abs] at hlip_sq
      calc ((siluReal (∑ a, Wg i a * x' a) - siluReal (∑ a, Wg i a * x a)) * (∑ b, Wu i b * x b)) ^ 2
          = (siluReal (∑ a, Wg i a * x' a) - siluReal (∑ a, Wg i a * x a)) ^ 2 * (∑ b, Wu i b * x b) ^ 2 :=
            mul_pow _ _ 2
        _ ≤ (2 ^ 2 * (∑ a, Wg i a * δ a) ^ 2) * (∑ b, Wu i b * x b) ^ 2 :=
            mul_le_mul_of_nonneg_right hlip_sq (sq_nonneg _)
        _ = 4 * ((∑ a, Wg i a * δ a) * (∑ b, Wu i b * x b)) ^ 2 := by ring
    calc (∑ k : Fin m, (f2 k) ^ 2)
        ≤ lam_d * (∑ i : Fin p, (v2 i) ^ 2) := hd_op v2
      _ ≤ lam_d * (4 * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u2 ab) ^ 2) :=
          mul_le_mul_of_nonneg_left hv2 hld
      _ ≤ lam_d * (4 * (lam_kr * (∑ ab : Fin n × Fin n, (u2 ab) ^ 2))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdual2 (by norm_num)) hld
      _ ≤ lam_d * (4 * (lam_kr * ((vecL2 δ) ^ 2 * R ^ 2))) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu2_sq hlkr) (by norm_num)) hld
      _ = (2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by ring
  have hf2_l2 : vecL2 f2 ≤ 2 * R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
    have hrt := Real.sqrt_le_sqrt hf2_sq
    have hrhs : Real.sqrt ((2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr)) =
        2 * R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
      rw [Real.sqrt_mul (sq_nonneg _),
        Real.sqrt_sq (mul_nonneg (mul_nonneg (by norm_num) hR) (vecL2_nonneg δ))]
      ring
    rwa [hrhs] at hrt
  have htri := vecL2_add_le f1 f2
  linarith

end KhatriRaoJacobianLipschitz

end AtlasWhitebox.SwiGLU.CoupledHadamardGramAndJacobianBounds
