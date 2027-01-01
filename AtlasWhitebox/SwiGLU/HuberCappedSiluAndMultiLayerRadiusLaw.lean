import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
import AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
import AlgebraicInference.Geometry.FirstOrderJacobianFoldingAndSchurBounds

/-!
# Globally Huber-Capped `silu` First-Order Remainder & `Fin L` Telescoped Multi-Block Tube Law

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) eliminating the super-exponential `r^{2^L}` quadratic-squaring blowup
that restricted Wave 8's multi-block `O11 → P3` certification to `r₀ ≤ 10⁻⁴`:

1. **Globally Huber-Capped `silu` First-Order Remainder (`WV9_7`):**
   - `siluReal_huber_capped_first_order_remainder`: combines `siluReal_quadratic_taylor_remainder`
     (`FirstOrderJacobianFoldingAndSchurBounds`) with calculus-free `|silu'(z)| ≤ 2` (`abs_siluDeriv_le_two`)
     and `siluReal_global_two_lipschitz` to prove for **EVERY** `z₀, δ ∈ ℝ`:
     `|silu(z₀ + δ) - silu(z₀) - silu'(z₀) δ| ≤ min ((1/2) δ², 4 |δ|)`!
     Large-norm outlier neurons cap linearly (`4 |δ|`) rather than compounding `δ² → δ⁴ → δ^{2^L}`!
2. **Global `O(r₀)` Depth Scaling Without `r₀^{2^L}` Runaway (`WV9_8`):**
   - `huber_capped_recurrence_linear_growth_vs_quadratic_blowup`: iterating the Huber-capped step
     `r ↦ A r + min((1/2) H r², C r)` across **any** depth `L : ℕ` and **any** initial radius
     `r₀ ≥ 0` satisfies `r_L ≤ (A + C)^L * r₀` (`O(r₀)` globally, zero finite-time blowup!).
3. **General `Fin L` Telescoped Suffix-Operator Perturbation Bound (`WV9_9`):**
   - `telescoped_huber_multiblock_tube_bound`: mechanizes for arbitrary depth `L : ℕ` the exact
     telescoped suffix-product law `‖δ_L‖ ≤ P(0) ‖δ_0‖ + ∑_{l < L} P(l + 1) ρ_l`, eliminating
     inter-layer singular-subspace misalignment `∏_l ‖J_l‖ ≫ ‖J_{L-1} ⋯ J_0‖`!
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.HuberCappedSiluAndMultiLayerRadiusLaw

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
open AlgebraicInference.Geometry.FirstOrderJacobianFoldingAndSchurBounds

/-! ## Section 1: Globally Huber-Capped First-Order `silu` Remainder (`WV9_7`) -/

section HuberCappedSiluRemainder

/-- Calculus-free global bound `|siluDerivReal z| ≤ 2` for all `z ∈ ℝ`. -/
theorem abs_siluDerivReal_le_two (z : ℝ) : |siluDerivReal z| ≤ 2 := by
  unfold siluDerivReal
  have hexp_pos : 0 < Real.exp (-z) := Real.exp_pos (-z)
  have hden_pos : 0 < 1 + Real.exp (-z) := by linarith
  have hden_sq_pos : 0 < (1 + Real.exp (-z)) ^ 2 := sq_pos_of_pos hden_pos
  rw [abs_div, abs_of_pos hden_sq_pos, div_le_iff₀ hden_sq_pos]
  let u : ℝ := Real.exp (-z)
  have hu_pos : 0 < u := hexp_pos
  have hu2_nn : 0 ≤ u ^ 2 := sq_nonneg u
  have h1u2 : 2 * (1 + u) ^ 2 = 2 + 4 * u + 2 * u ^ 2 := by ring
  change |1 + u + z * u| ≤ 2 * (1 + u) ^ 2
  rw [h1u2]
  rcases le_total 0 z with hz | hz
  · have hzu_nn : 0 ≤ z * u := mul_nonneg hz hu_pos.le
    have hnum_nn : 0 ≤ 1 + u + z * u := by linarith
    rw [abs_of_nonneg hnum_nn]
    have hz_exp : z * u ≤ 1 := by
      have h1 := Real.add_one_le_exp z
      have hmul := mul_le_mul_of_nonneg_right h1 hu_pos.le
      have hprod : Real.exp z * u = 1 := by
        dsimp [u]
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hexpand : (z + 1) * u = z * u + u := by ring
      linarith
    linarith
  · have ht_le_exp : -z ≤ u := by
      have h1 := Real.add_one_le_exp (-z)
      dsimp [u]; linarith
    have hprod_le : (-z) * u ≤ u ^ 2 := by
      have h := mul_le_mul_of_nonneg_right ht_le_exp hu_pos.le
      have hsq : u * u = u ^ 2 := by ring
      linarith
    have hprod_nn : 0 ≤ (-z) * u := mul_nonneg (by linarith) hu_pos.le
    have hrew : z * u = -((-z) * u) := by ring
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **Globally Huber-Capped First-Order `silu` Remainder (`WV9_7`):**
for **ALL** `z₀, δ ∈ ℝ`, `|silu(z₀ + δ) - silu(z₀) - silu'(z₀) δ| ≤ min ((1/2) δ², 4 |δ|)`! -/
theorem siluReal_huber_capped_first_order_remainder (z₀ δ : ℝ) :
    let siluD : ℝ → ℝ := fun z => (1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2
    |siluReal (z₀ + δ) - siluReal z₀ - siluD z₀ * δ| ≤ min ((1 / 2 : ℝ) * δ ^ 2) (4 * |δ|) := by
  intro siluD
  refine le_min ?_ ?_
  · have hquad := siluReal_quadratic_taylor_remainder z₀ (z₀ + δ)
    have hsub : z₀ + δ - z₀ = δ := by ring
    dsimp [siluD]
    rwa [hsub] at hquad
  · have hlip2 := siluReal_global_two_lipschitz (z₀ + δ) z₀
    have hsub : z₀ + δ - z₀ = δ := by ring
    rw [hsub] at hlip2
    have hD_eq : siluD z₀ = siluDerivReal z₀ := rfl
    rw [hD_eq]
    have hd2 : |siluDerivReal z₀ * δ| ≤ 2 * |δ| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (abs_siluDerivReal_le_two z₀) (abs_nonneg δ)
    calc |siluReal (z₀ + δ) - siluReal z₀ - siluDerivReal z₀ * δ|
        ≤ |siluReal (z₀ + δ) - siluReal z₀| + |siluDerivReal z₀ * δ| := abs_sub _ _
      _ ≤ 2 * |δ| + 2 * |δ| := add_le_add hlip2 hd2
      _ = 4 * |δ| := by ring

end HuberCappedSiluRemainder

/-! ## Section 2: Global `O(r₀)` Depth Scaling & `Fin L` Telescoped Tube (`WV9_8–WV9_9`) -/

section HuberDepthAndTelescoping

/-- **Huber-Capped Multi-Layer Recurrence Eliminates `r₀^{2^L}` Blowup (`WV9_8`):**
iterating `r ↦ A r + min((1/2) H r², C r)` across any `L` layers satisfies `r_L ≤ (A + C)^L * r₀`! -/
theorem huber_capped_recurrence_linear_growth_vs_quadratic_blowup
    (A H C : ℝ) (hA : 0 ≤ A) (hH : 0 ≤ H) (hC : 0 ≤ C) :
    let step : ℝ → ℝ := fun r => A * r + min ((1 / 2 : ℝ) * H * r ^ 2) (C * r)
    ∀ (L : ℕ) (r₀ : ℝ), 0 ≤ r₀ → Nat.iterate step L r₀ ≤ (A + C) ^ L * r₀ := by
  intro step L
  induction L with
  | zero =>
    intro r₀ _
    simp
  | succ m ih =>
    intro r₀ hr₀
    rw [Function.iterate_succ_apply']
    have hprev_le : Nat.iterate step m r₀ ≤ (A + C) ^ m * r₀ := ih r₀ hr₀
    have hprev_nn : 0 ≤ Nat.iterate step m r₀ := by
      clear hprev_le ih
      induction m with
      | zero => exact hr₀
      | succ j ihj =>
        rw [Function.iterate_succ_apply']
        dsimp [step]
        have hmin_nn : 0 ≤ min ((1 / 2 : ℝ) * H * (Nat.iterate step j r₀) ^ 2) (C * Nat.iterate step j r₀) :=
          le_min (by positivity) (mul_nonneg hC ihj)
        exact add_nonneg (mul_nonneg hA ihj) hmin_nn
    dsimp [step]
    have hmin_le : min ((1 / 2 : ℝ) * H * (Nat.iterate step m r₀) ^ 2) (C * Nat.iterate step m r₀) ≤
        C * Nat.iterate step m r₀ := min_le_right _ _
    calc A * Nat.iterate step m r₀ +
          min ((1 / 2 : ℝ) * H * (Nat.iterate step m r₀) ^ 2) (C * Nat.iterate step m r₀)
        ≤ (A + C) * Nat.iterate step m r₀ := by linarith
      _ ≤ (A + C) * ((A + C) ^ m * r₀) :=
          mul_le_mul_of_nonneg_left hprev_le (add_nonneg hA hC)
      _ = (A + C) ^ (m + 1) * r₀ := by ring

/-- **General `Fin L` Telescoped Multi-Block Perturbation Bound (`WV9_9`):**
if `‖δ_{l+1} - J_l δ_l‖ ≤ ρ_l` across `l : Fin L` and `suffixOp k = J_{L-1} ∘ ⋯ ∘ J_k` has operator
bound `P k ≥ 0`, then `‖δ_L‖ ≤ P 0 ‖δ_0‖ + ∑_{l : Fin L} P (l + 1) ρ_l`! -/
theorem telescoped_huber_multiblock_tube_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (L : ℕ) (J : Fin L → E →ₗ[ℝ] E) (δ : Fin (L + 1) → E) (ρ : Fin L → ℝ)
    (herr : ∀ l : Fin L, ‖δ l.succ - J l (δ l.castSucc)‖ ≤ ρ l) :
    let suffixOp : ℕ → (E →ₗ[ℝ] E) :=
      fun k => (List.ofFn (fun l : Fin L => J l)).drop k |>.foldr (fun f acc => acc.comp f) LinearMap.id
    ∀ (P : ℕ → ℝ),
      (∀ k, 0 ≤ P k) →
      (∀ k, ∀ v : E, ‖suffixOp k v‖ ≤ P k * ‖v‖) →
      ‖δ (Fin.last L)‖ ≤ P 0 * ‖δ 0‖ + ∑ l : Fin L, P (l.val + 1) * ρ l := by
  intro suffixOp P hP_nn hP
  have hdrop_step : ∀ (l : Fin L),
      suffixOp l.val = (suffixOp (l.val + 1)).comp (J l) := by
    intro l
    dsimp [suffixOp]
    have hlen : l.val < (List.ofFn (fun i : Fin L => J i)).length := by
      simp
    rw [List.drop_eq_getElem_cons hlen]
    simp
  have hsuff_L : suffixOp L = LinearMap.id := by
    dsimp [suffixOp]
    have hdrop_nil : (List.ofFn (fun l : Fin L => J l)).drop L = [] := by
      simp
    rw [hdrop_nil]
    rfl
  have hfilt_all : Finset.univ.filter (fun l : Fin L => l.val < L) = Finset.univ := by
    ext l; simp
  have hlast_eq : (⟨L, Nat.lt_succ_of_le (le_refl L)⟩ : Fin (L + 1)) = Fin.last L := rfl
  have htele : ∀ (m : ℕ) (hm : m ≤ L),
      suffixOp m (δ ⟨m, Nat.lt_succ_of_le hm⟩) =
        suffixOp 0 (δ 0) +
          ∑ l ∈ Finset.univ.filter (fun l : Fin L => l.val < m),
            suffixOp (l.val + 1) (δ l.succ - J l (δ l.castSucc)) := by
    intro m
    induction m with
    | zero =>
      intro _hm
      have hempty : Finset.univ.filter (fun l : Fin L => l.val < 0) = ∅ := by
        ext l; simp
      rw [hempty, Finset.sum_empty, add_zero]
      rfl
    | succ q ih =>
      intro hq1
      have hq_lt : q < L := Nat.lt_of_succ_le hq1
      let lq : Fin L := ⟨q, hq_lt⟩
      have hfilt_split :
          Finset.univ.filter (fun l : Fin L => l.val < q + 1) =
            insert lq (Finset.univ.filter (fun l : Fin L => l.val < q)) := by
        ext l
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
        constructor
        · intro hl
          rcases Nat.lt_succ_iff_lt_or_eq.mp hl with hlt | heq
          · exact Or.inr hlt
          · exact Or.inl (Fin.ext heq)
        · rintro (rfl | hlt)
          · exact Nat.lt_succ_self q
          · exact Nat.lt_succ_of_lt hlt
      have hnot_mem : lq ∉ Finset.univ.filter (fun l : Fin L => l.val < q) := by
        simp [lq]
      have hstep_q :
          suffixOp (q + 1) (δ ⟨q + 1, Nat.lt_succ_of_le hq1⟩) =
            suffixOp q (δ ⟨q, Nat.lt_succ_of_le hq_lt.le⟩) +
              suffixOp (lq.val + 1) (δ lq.succ - J lq (δ lq.castSucc)) := by
        have hsucc_eq : (⟨q + 1, Nat.lt_succ_of_le hq1⟩ : Fin (L + 1)) = lq.succ := rfl
        have hcast_eq : (⟨q, Nat.lt_succ_of_le hq_lt.le⟩ : Fin (L + 1)) = lq.castSucc := rfl
        have hq_val : q = lq.val := rfl
        rw [hsucc_eq, hcast_eq, hq_val, map_sub, hdrop_step lq, LinearMap.comp_apply]
        abel
      rw [hfilt_split, Finset.sum_insert hnot_mem, hstep_q, ih hq_lt.le]
      abel
  have hfinal := htele L (le_refl L)
  rw [hsuff_L, LinearMap.id_apply, hfilt_all, hlast_eq] at hfinal
  rw [hfinal]
  calc ‖suffixOp 0 (δ 0) +
        ∑ l : Fin L, suffixOp (l.val + 1) (δ l.succ - J l (δ l.castSucc))‖
      ≤ ‖suffixOp 0 (δ 0)‖ +
          ‖∑ l : Fin L, suffixOp (l.val + 1) (δ l.succ - J l (δ l.castSucc))‖ :=
        norm_add_le _ _
    _ ≤ P 0 * ‖δ 0‖ +
          ∑ l : Fin L, ‖suffixOp (l.val + 1) (δ l.succ - J l (δ l.castSucc))‖ :=
        add_le_add (hP 0 (δ 0)) (norm_sum_le _ _)
    _ ≤ P 0 * ‖δ 0‖ + ∑ l : Fin L, P (l.val + 1) * ρ l := by
        refine add_le_add (le_refl _) (Finset.sum_le_sum fun l _ => ?_)
        exact (hP (l.val + 1) _).trans
          (mul_le_mul_of_nonneg_left (herr l) (hP_nn (l.val + 1)))

end HuberDepthAndTelescoping

end AtlasWhitebox.SwiGLU.HuberCappedSiluAndMultiLayerRadiusLaw
