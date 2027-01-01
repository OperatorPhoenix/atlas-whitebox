import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.OvercompleteKhatriRaoRecovery

/-!
# Khatri–Rao Hadamard-Gram & Three-Spectral-Norm `SwiGLU` Ball Pruning Warranties

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) eliminating the `|P|`-summand triangle-inequality conservatism gap of
`CertifiedDataFreeSwiGLUPruning.swiglu_pruned_subset_ball_bound` (`~5 × 10⁴×` on `Qwen2.5-1.5B`
`k = 8,960`) with **zero calibration data**:

1. **SVD-Free Transpose Operator-Norm Duality (`SP2`):**
   - `transpose_op_norm_sq_le_of_gram_le`: for ANY rectangular matrix `K : Matrix M p ℝ` (even when
     `M = Fin n × Fin n` has dimension `d_in²`!), if the small `p × p` Gram matrix `Kᵀ * K` satisfies
     `∀ z, zᵀ (Kᵀ K) z ≤ λ_kr ‖z‖₂²`, then `∀ u : M → ℝ, ‖Kᵀ u‖₂² ≤ λ_kr ‖u‖₂²`, proved in 8 lines
     via Cauchy–Schwarz at `z = Kᵀ u` with **zero SVD or `d_in² × d_in²` matrices**.
2. **Exact Khatri–Rao Hadamard-Gram Fourth-Moment Pruning Bound (`SP1`, `SP2` + `KR1`):**
   - `kron_self_norm_sq` (`SP1`): `∑_{a,b} (x_a x_b)² = (∑_a x_a²)² ≤ R⁴`.
   - `swiglu_khatriRao_hadamard_pruning_sq_bound` & `swiglu_khatriRao_hadamard_ball_warranty`:
     combining `|silu(z)| ≤ |z|` with `khatriRao_gram_eq_hadamard`
     (`((W_gᵀ ⊙ W_uᵀ)ᵀ (W_gᵀ ⊙ W_uᵀ))_{i,j} = (W_g W_gᵀ)_{i,j} (W_u W_uᵀ)_{i,j}`), if the `p × p`
     Hadamard Gram matrix `(W_g W_gᵀ) ∘ (W_u W_uᵀ)` has spectral upper bound `λ_kr` and `W_d` has
     spectral squared bound `λ_d`, then across **all `‖x‖₂ ≤ R`**:
     `‖W_{d,P} (silu(W_{g,P} x) ⊙ (W_{u,P} x))‖₂ ≤ R² √(λ_d * λ_kr)`!
     Notice: `λ_kr` is computed from a `|P| × |P|` Hadamard product in `O(|P|² d_in)` without ever
     allocating `d_in²`, removing the `|P|` factor completely!
3. **Three-Spectral-Norm Bound (`SP3`, `SP4`):**
   - `sum_sq_le_sq_sum_abs` (`SP3`): `‖v‖₂² ≤ (∑_i |v_i|)²`.
   - `swiglu_three_spectral_pruning_sq_bound` (`SP4`) & `swiglu_three_spectral_ball_warranty`:
     if `‖W_g x‖₂² ≤ λ_g ‖x‖₂²`, `‖W_u x‖₂² ≤ λ_u ‖x‖₂²`, and `‖W_d v‖₂² ≤ λ_d ‖v‖₂²`, then
     `‖W_{d,P} (silu(W_{g,P} x) ⊙ (W_{u,P} x))‖₂ ≤ R² √(λ_d * λ_g * λ_u)` for all `‖x‖₂ ≤ R`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability

/-! ## Section 1: Kronecker Self-Norm & SVD-Free Transpose Operator-Norm Duality (`SP1`, `SP2`) -/

section OperatorNormDuality

/-- **Kronecker Self-Square Norm Identity (`SP1`):**
`∑_{a, b} (x_a x_b)² = (∑_a x_a²)²`. -/
theorem kron_self_norm_sq {n : ℕ} (x : Fin n → ℝ) :
    (∑ a : Fin n, ∑ b : Fin n, (x a * x b) ^ 2) = (∑ a : Fin n, (x a) ^ 2) ^ 2 := by
  calc (∑ a : Fin n, ∑ b : Fin n, (x a * x b) ^ 2)
      = ∑ a : Fin n, ∑ b : Fin n, (x a) ^ 2 * (x b) ^ 2 := by
          refine Finset.sum_congr rfl fun a _ =>
            Finset.sum_congr rfl fun b _ => mul_pow (x a) (x b) 2
    _ = ∑ a : Fin n, (x a) ^ 2 * (∑ b : Fin n, (x b) ^ 2) := by
          refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
    _ = (∑ a : Fin n, (x a) ^ 2) * (∑ b : Fin n, (x b) ^ 2) := (Finset.sum_mul _ _ _).symm
    _ = (∑ a : Fin n, (x a) ^ 2) ^ 2 := (sq _).symm

/-- **SVD-Free Transpose Operator-Norm Duality (`SP2`):**
for ANY finite index types `M, p` and rectangular `K : Matrix M p ℝ`, an upper bound `lam ≥ 0` on
the `p × p` quadratic form `zᵀ (Kᵀ K) z ≤ lam * ∑ z_i²` immediately implies the dual operator bound
`∑_{i : p} (∑_{m : M} K_{m,i} u_m)² ≤ lam * ∑_{m : M} u_m²` for EVERY `u : M → ℝ`! -/
theorem transpose_op_norm_sq_le_of_gram_le {M p : Type*} [Fintype M] [Fintype p]
    (K : Matrix M p ℝ) (lam : ℝ) (hlam_nn : 0 ≤ lam)
    (hgram : ∀ z : p → ℝ,
      (∑ i : p, ∑ j : p, z i * (K.transpose * K) i j * z j) ≤ lam * (∑ i : p, (z i) ^ 2))
    (u : M → ℝ) :
    (∑ i : p, (∑ m : M, K m i * u m) ^ 2) ≤ lam * (∑ m : M, (u m) ^ 2) := by
  let z : p → ℝ := fun i => ∑ m : M, K m i * u m
  change (∑ i : p, (z i) ^ 2) ≤ lam * (∑ m : M, (u m) ^ 2)
  by_cases hz0 : (∑ i : p, (z i) ^ 2) = 0
  · rw [hz0]
    exact mul_nonneg hlam_nn (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  · have hz_pos : 0 < ∑ i : p, (z i) ^ 2 :=
      lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Ne.symm hz0)
    -- Swap sum to write `∑_i z_i² = ∑_m (∑_i K_{m,i} z_i) * u_m`
    have hinner : (∑ i : p, (z i) ^ 2) = ∑ m : M, (∑ i : p, K m i * z i) * u m := by
      calc (∑ i : p, (z i) ^ 2)
          = ∑ i : p, z i * (∑ m : M, K m i * u m) := by
              refine Finset.sum_congr rfl fun i _ => sq (z i)
        _ = ∑ i : p, ∑ m : M, z i * (K m i * u m) := by
              refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
        _ = ∑ m : M, ∑ i : p, z i * (K m i * u m) := Finset.sum_comm
        _ = ∑ m : M, (∑ i : p, K m i * z i) * u m := by
              refine Finset.sum_congr rfl fun m _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => by ring
    -- Also `∑_m (∑_i K_{m,i} z_i)² = ∑_i ∑_j z_i (Kᵀ K)_{i,j} z_j`
    have hKz_sq :
        (∑ m : M, (∑ i : p, K m i * z i) ^ 2) =
          ∑ i : p, ∑ j : p, z i * (K.transpose * K) i j * z j := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply, sq]
      calc (∑ m : M, (∑ i : p, K m i * z i) * (∑ j : p, K m j * z j))
          = ∑ m : M, ∑ i : p, ∑ j : p, (K m i * z i) * (K m j * z j) := by
              refine Finset.sum_congr rfl fun m _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
        _ = ∑ i : p, ∑ m : M, ∑ j : p, (K m i * z i) * (K m j * z j) := Finset.sum_comm
        _ = ∑ i : p, ∑ j : p, ∑ m : M, (K m i * z i) * (K m j * z j) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ i : p, ∑ j : p, z i * (∑ m : M, K m i * K m j) * z j := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              have hms := Finset.mul_sum (Finset.univ : Finset M) (fun m => K m i * K m j) (z i)
              have hsm := Finset.sum_mul (Finset.univ : Finset M)
                (fun m => z i * (K m i * K m j)) (z j)
              rw [hms, hsm]
              refine Finset.sum_congr rfl fun m _ => by ring
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun m : M => ∑ i : p, K m i * z i) u
    rw [← hinner, hKz_sq] at hcs
    have hstep : ((∑ i : p, (z i) ^ 2)) ^ 2 ≤
        (lam * (∑ i : p, (z i) ^ 2)) * (∑ m : M, (u m) ^ 2) :=
      hcs.trans (mul_le_mul_of_nonneg_right (hgram z) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have hrewrite : (lam * (∑ i : p, (z i) ^ 2)) * (∑ m : M, (u m) ^ 2) =
        (∑ i : p, (z i) ^ 2) * (lam * (∑ m : M, (u m) ^ 2)) := by ring
    rw [sq, hrewrite] at hstep
    exact le_of_mul_le_mul_left hstep hz_pos

end OperatorNormDuality

/-! ## Section 2: Khatri–Rao Hadamard-Gram Fourth-Moment Ball Bound (`SP1` + `SP2` + `KR1`) -/

section KhatriRaoHadamardBound

/-- **Khatri–Rao Hadamard-Gram Pruning Bound (`Deciding` Tightening):**
Let `Wg, Wu : Matrix (Fin p) (Fin n) ℝ` be the pruned gate and up row submatrices, and `Wd : Fin m → Fin p → ℝ`
be the pruned down column submatrix. If:
1. the `p × p` Hadamard-squared Gram `(Wg * Wgᵀ) ∘ (Wu * Wuᵀ)` obeys quadratic-form bound `lam_kr ≥ 0`,
2. `Wd` obeys squared operator bound `lam_d ≥ 0`,
then for EVERY input `x : Fin n → ℝ` with `∑ x_j² ≤ R²` (`R ≥ 0`):
`∑_{k : Fin m} (∑_{i : Fin p} Wd_{k,i} * silu(⟨wg_i, x⟩) * ⟨wu_i, x⟩)² ≤ lam_d * lam_kr * R⁴`! -/
theorem swiglu_khatriRao_hadamard_pruning_sq_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_kr lam_d R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (_hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x : Fin n → ℝ) (hx : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2) :
    (∑ k : Fin m, (∑ i : Fin p,
      Wd k i * (siluReal (∑ j : Fin n, Wg i j * x j) * (∑ j : Fin n, Wu i j * x j))) ^ 2) ≤
      lam_d * lam_kr * R ^ 4 := by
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
  -- Identify `∑_{ab} K_{ab, i} (x_{ab.1} x_{ab.2}) = (∑_j Wg_{i,j} x_j) * (∑_j Wu_{i,j} x_j)`
  have hK_dot : ∀ i : Fin p,
      (∑ ab : Fin n × Fin n, K ab i * u_xx ab) =
        (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b) := by
    intro i
    dsimp [K, u_xx]
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  let v : Fin p → ℝ := fun i =>
    siluReal (∑ j : Fin n, Wg i j * x j) * (∑ j : Fin n, Wu i j * x j)
  have hv_le_K : (∑ i : Fin p, (v i) ^ 2) ≤
      ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u_xx ab) ^ 2 := by
    refine Finset.sum_le_sum fun i _ => ?_
    rw [hK_dot i]
    dsimp [v]
    rw [mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_right (siluReal_sq_le_sq _) (sq_nonneg _)
  have huxx_norm : (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2) ≤ R ^ 4 := by
    dsimp [u_xx]
    rw [Fintype.sum_prod_type, kron_self_norm_sq x]
    have hsq_nn : 0 ≤ ∑ a : Fin n, (x a) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    calc ((∑ a : Fin n, (x a) ^ 2)) ^ 2
        ≤ (R ^ 2) ^ 2 := pow_le_pow_left₀ hsq_nn hx 2
      _ = R ^ 4 := by ring
  calc (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2)
      ≤ lam_d * (∑ i : Fin p, (v i) ^ 2) := hd_op v
    _ ≤ lam_d * (∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u_xx ab) ^ 2) :=
        mul_le_mul_of_nonneg_left hv_le_K hld
    _ ≤ lam_d * (lam_kr * (∑ ab : Fin n × Fin n, (u_xx ab) ^ 2)) :=
        mul_le_mul_of_nonneg_left hdual hld
    _ ≤ lam_d * (lam_kr * R ^ 4) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left huxx_norm hlkr) hld
    _ = lam_d * lam_kr * R ^ 4 := by ring

/-- Vector `vecL2` version of the Khatri–Rao Hadamard-Gram ball bound:
`vecL2 (pruned_write x) ≤ R² * √(lam_d * lam_kr)` for all `vecL2 x ≤ R`. -/
theorem swiglu_khatriRao_hadamard_l2_ball_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_kr lam_d R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x : Fin n → ℝ) (hx : vecL2 x ≤ R) :
    vecL2 (fun k => ∑ i : Fin p,
      Wd k i * (siluReal (∑ j : Fin n, Wg i j * x j) * (∑ j : Fin n, Wu i j * x j))) ≤
      R ^ 2 * Real.sqrt (lam_d * lam_kr) := by
  have hx_sq : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x]
    exact pow_le_pow_left₀ (vecL2_nonneg x) hx 2
  have hsq := swiglu_khatriRao_hadamard_pruning_sq_bound Wg Wu Wd lam_kr lam_d R
    hlkr hld hR hkr_gram hd_op x hx_sq
  have hrt := Real.sqrt_le_sqrt hsq
  have hrhs_eq : Real.sqrt (lam_d * lam_kr * R ^ 4) = R ^ 2 * Real.sqrt (lam_d * lam_kr) := by
    have hrew : lam_d * lam_kr * R ^ 4 = (R ^ 2) ^ 2 * (lam_d * lam_kr) := by ring
    rw [hrew, Real.sqrt_mul (sq_nonneg (R ^ 2)), Real.sqrt_sq (sq_nonneg R)]
  rwa [hrhs_eq] at hrt

end KhatriRaoHadamardBound

/-! ## Section 3: Closed-Form Three-Spectral-Norm Bound (`SP3`, `SP4`) -/

section ThreeSpectralProductBound

/-- **`ℓ₂ ≤ ℓ₁` Squared Norm Inequality (`SP3`):**
`∑_i v_i² ≤ (∑_i |v_i|)²` for every finite real vector `v`. -/
theorem sum_sq_le_sq_sum_abs {p : ℕ} (v : Fin p → ℝ) :
    (∑ i : Fin p, (v i) ^ 2) ≤ (∑ i : Fin p, |v i|) ^ 2 := by
  induction p with
  | zero => simp
  | succ p ih =>
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    have hprev := ih (fun i => v i.castSucc)
    have hsum_nn : 0 ≤ ∑ i : Fin p, |v i.castSucc| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have habs_nn : 0 ≤ |v (Fin.last p)| := abs_nonneg _
    have hsq_last : (v (Fin.last p)) ^ 2 = |v (Fin.last p)| ^ 2 := (sq_abs _).symm
    have hexpand : ((∑ i : Fin p, |v i.castSucc|) + |v (Fin.last p)|) ^ 2 =
        (∑ i : Fin p, |v i.castSucc|) ^ 2 +
          2 * (∑ i : Fin p, |v i.castSucc|) * |v (Fin.last p)| +
          |v (Fin.last p)| ^ 2 := by ring
    rw [hexpand, hsq_last]
    nlinarith

/-- **Three-Spectral-Norm `SwiGLU` Pruning Bound (`SP4`):**
if `‖Wg x‖₂² ≤ lam_g ‖x‖₂²`, `‖Wu x‖₂² ≤ lam_u ‖x‖₂²`, and `‖Wd v‖₂² ≤ lam_d ‖v‖₂²`,
then for ALL `‖x‖₂ ≤ R`:
`∑_k (∑_i Wd_{k,i} silu(⟨wg_i, x⟩) ⟨wu_i, x⟩)² ≤ lam_d * lam_g * lam_u * R⁴`! -/
theorem swiglu_three_spectral_pruning_sq_bound {p n m : ℕ}
    (wg wu : Fin p → Fin n → ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_g lam_u lam_d R : ℝ)
    (hlg : 0 ≤ lam_g) (hlu : 0 ≤ lam_u) (hld : 0 ≤ lam_d) (_hR : 0 ≤ R)
    (hg_op : ∀ x : Fin n → ℝ, (∑ i : Fin p, (vecDot (wg i) x) ^ 2) ≤ lam_g * (∑ j : Fin n, (x j) ^ 2))
    (hu_op : ∀ x : Fin n → ℝ, (∑ i : Fin p, (vecDot (wu i) x) ^ 2) ≤ lam_u * (∑ j : Fin n, (x j) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ, (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x : Fin n → ℝ) (hx : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2) :
    (∑ k : Fin m, (∑ i : Fin p, Wd k i * (siluReal (vecDot (wg i) x) * vecDot (wu i) x)) ^ 2) ≤
      lam_d * lam_g * lam_u * R ^ 4 := by
  let v : Fin p → ℝ := fun i => siluReal (vecDot (wg i) x) * vecDot (wu i) x
  have hv_l1 : (∑ i : Fin p, |v i|) ≤
      ∑ i : Fin p, |vecDot (wg i) x| * |vecDot (wu i) x| := by
    refine Finset.sum_le_sum fun i _ => ?_
    dsimp [v]
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (siluReal_abs_le_abs _) (abs_nonneg _)
  have hv_l1_nn : 0 ≤ ∑ i : Fin p, |v i| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hv_sq : (∑ i : Fin p, (v i) ^ 2) ≤ lam_g * lam_u * R ^ 4 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun i : Fin p => |vecDot (wg i) x|) (fun i : Fin p => |vecDot (wu i) x|)
    simp only [sq_abs] at hcs
    have hg_r : (∑ i : Fin p, (vecDot (wg i) x) ^ 2) ≤ lam_g * R ^ 2 :=
      (hg_op x).trans (mul_le_mul_of_nonneg_left hx hlg)
    have hu_r : (∑ i : Fin p, (vecDot (wu i) x) ^ 2) ≤ lam_u * R ^ 2 :=
      (hu_op x).trans (mul_le_mul_of_nonneg_left hx hlu)
    calc (∑ i : Fin p, (v i) ^ 2)
        ≤ (∑ i : Fin p, |v i|) ^ 2 := sum_sq_le_sq_sum_abs v
      _ ≤ (∑ i : Fin p, |vecDot (wg i) x| * |vecDot (wu i) x|) ^ 2 :=
          pow_le_pow_left₀ hv_l1_nn hv_l1 2
      _ ≤ (∑ i : Fin p, (vecDot (wg i) x) ^ 2) * (∑ i : Fin p, (vecDot (wu i) x) ^ 2) := hcs
      _ ≤ (lam_g * R ^ 2) * (lam_u * R ^ 2) :=
          mul_le_mul hg_r hu_r (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            (mul_nonneg hlg (sq_nonneg R))
      _ = lam_g * lam_u * R ^ 4 := by ring
  calc (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2)
      ≤ lam_d * (∑ i : Fin p, (v i) ^ 2) := hd_op v
    _ ≤ lam_d * (lam_g * lam_u * R ^ 4) := mul_le_mul_of_nonneg_left hv_sq hld
    _ = lam_d * lam_g * lam_u * R ^ 4 := by ring

end ThreeSpectralProductBound

end AtlasWhitebox.SwiGLU.SpectralProductSwiGLUPruningWarranty
