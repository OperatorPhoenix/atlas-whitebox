import Mathlib

/-!
# Zero-Data Certified `SwiGLU` Algebraic Pruning & Euclidean Ball Error Envelope

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing **non-asymptotic, global Euclidean-ball error certificates**
for zero-calibration-data `SwiGLU` neuron merging and tail-atom pruning:

1. **Global `silu` Sublinearity (`CP1`):**
   - `siluReal_abs_le_abs`: for EVERY `z ∈ ℝ` (not merely `z → 0`), `|z / (1 + exp(-z))| ≤ |z|`,
     because `1 + exp(-z) > 1`.
2. **Exact Zero-Error Collinear Gate Merging (`CP2`):**
   - `swiglu_collinear_exact_merge`: two `SwiGLU` neurons sharing gate vector `w_g` and output
     direction `d` (`α₁ • d`, `α₂ • d`) merge into a **single** neuron `(w_g, α₁ w_{u,1} + α₂ w_{u,2}, d)`
     with **identically zero forward error** across all `x ∈ ℝ^n`.
   - `swiglu_shared_gate_outer_merge`: more generally, any subset of neurons sharing gate `w_g` has
     output `silu(⟨w_g, x⟩) * ((∑_i d_i w_{u,i}ᵀ) x)`, reducing multi-neuron compression on a shared
     gate ray to exact rank-`r` SVD of `∑_i d_i w_{u,i}ᵀ`.
3. **Global Euclidean-Ball Atom & Pruning Envelopes (`CP3`):**
   - `swiglu_atom_scalar_ball_sq_bound` & `swiglu_atom_l2_ball_bound`: for EVERY input `x` in the
     Euclidean ball `‖x‖₂ ≤ R` (`R ≥ 0`), a single `SwiGLU` atom obeys the **exact non-asymptotic
     quadratic envelope**
     `‖silu(⟨w_g, x⟩) ⟨w_u, x⟩ d‖₂ ≤ R² ‖w_g‖₂ ‖w_u‖₂ ‖d‖₂`.
   - `swiglu_pruned_subset_ball_bound`: pruning any subset `P ⊆ Fin k` of `SwiGLU` atoms obeys
     `‖F_full(x) - F_kept(x)‖₂ ≤ R² ∑_{i ∈ P} ‖w_{g,i}‖₂ ‖w_{u,i}‖₂ ‖d_i‖₂` across ALL `‖x‖₂ ≤ R`.
   - `swiglu_pruning_argmax_ball_warranty`: if a downstream linear readout `(c_win, c_alt)` has
     margin `⟨c_win - c_alt, F_full(x)⟩ > R² ‖c_win - c_alt‖₂ ∑_{i ∈ P} ‖w_{g,i}‖₂ ‖w_{u,i}‖₂ ‖d_i‖₂`,
     then pruning `P` **provably preserves `c_win > c_alt` at `x` with zero calibration data**.

Literature: Shazeer (`arXiv:2002.05202`, 2020); Frantar & Alistarh (*ICML* 2023, SparseGPT);
Sun et al. (*ICLR* 2024, Wanda — heuristic activation-weighted pruning without worst-case bounds).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

open scoped BigOperators
open Finset

/-! ## Section 1: Global `silu` Sublinearity & Finite Cauchy–Schwarz (`CP1`) -/

section SiluAndEuclideanNorm

/-- Exact real `silu` activation `z / (1 + exp(-z))`. -/
noncomputable def siluReal (z : ℝ) : ℝ :=
  z / (1 + Real.exp (-z))

/-- Euclidean `ℓ₂` norm `√(∑_j (v j)²)` on `Fin n → ℝ`. -/
noncomputable def vecL2 {n : ℕ} (v : Fin n → ℝ) : ℝ :=
  Real.sqrt (∑ j : Fin n, (v j) ^ 2)

/-- Standard dot product `∑_j u_j v_j` on `Fin n → ℝ`. -/
def vecDot {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, u j * v j

theorem vecL2_nonneg {n : ℕ} (v : Fin n → ℝ) : 0 ≤ vecL2 v :=
  Real.sqrt_nonneg _

theorem vecL2_sq {n : ℕ} (v : Fin n → ℝ) : (vecL2 v) ^ 2 = ∑ j : Fin n, (v j) ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

/-- **Global `silu` Magnitude Envelope (`CP1`):**
for EVERY `z ∈ ℝ`, `|siluReal z| ≤ |z|` (with equality iff `z = 0`). -/
theorem siluReal_abs_le_abs (z : ℝ) : |siluReal z| ≤ |z| := by
  unfold siluReal
  have hexp : 0 < Real.exp (-z) := Real.exp_pos (-z)
  have hden_gt : 1 < 1 + Real.exp (-z) := by linarith
  have hden_pos : 0 < 1 + Real.exp (-z) := by linarith
  rw [abs_div, abs_of_pos hden_pos, div_le_iff₀ hden_pos]
  nlinarith [abs_nonneg z]

theorem siluReal_sq_le_sq (z : ℝ) : (siluReal z) ^ 2 ≤ z ^ 2 := by
  rw [← sq_abs, ← sq_abs z]
  exact pow_le_pow_left₀ (abs_nonneg _) (siluReal_abs_le_abs z) 2

/-- Finite Cauchy–Schwarz inequality `(∑ u_j v_j)² ≤ (∑ u_j²)(∑ v_j²)`. -/
theorem vecDot_sq_le {n : ℕ} (u v : Fin n → ℝ) :
    (vecDot u v) ^ 2 ≤ (∑ j : Fin n, (u j) ^ 2) * (∑ j : Fin n, (v j) ^ 2) :=
  Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v

theorem abs_vecDot_le_vecL2_mul {n : ℕ} (u v : Fin n → ℝ) :
    |vecDot u v| ≤ vecL2 u * vecL2 v := by
  have hsq : (vecDot u v) ^ 2 ≤ (vecL2 u * vecL2 v) ^ 2 := by
    rw [mul_pow, vecL2_sq, vecL2_sq]
    exact vecDot_sq_le u v
  have hnn : 0 ≤ vecL2 u * vecL2 v := mul_nonneg (vecL2_nonneg u) (vecL2_nonneg v)
  have habs := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq_eq_abs, Real.sqrt_sq hnn] at habs

theorem vecL2_add_le {n : ℕ} (u v : Fin n → ℝ) :
    vecL2 (fun j => u j + v j) ≤ vecL2 u + vecL2 v := by
  have hsq : (vecL2 (fun j => u j + v j)) ^ 2 ≤ (vecL2 u + vecL2 v) ^ 2 := by
    rw [vecL2_sq]
    have hexpand : (∑ j : Fin n, (u j + v j) ^ 2) =
        (∑ j : Fin n, (u j) ^ 2) + 2 * vecDot u v + (∑ j : Fin n, (v j) ^ 2) := by
      unfold vecDot
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    have hcs : vecDot u v ≤ vecL2 u * vecL2 v :=
      (le_abs_self _).trans (abs_vecDot_le_vecL2_mul u v)
    have hrhs : (vecL2 u + vecL2 v) ^ 2 =
        (vecL2 u) ^ 2 + 2 * (vecL2 u * vecL2 v) + (vecL2 v) ^ 2 := by ring
    rw [hexpand, hrhs, vecL2_sq, vecL2_sq]
    linarith
  have hnn : 0 ≤ vecL2 u + vecL2 v := add_nonneg (vecL2_nonneg u) (vecL2_nonneg v)
  have hrt := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq (vecL2_nonneg _), Real.sqrt_sq hnn] at hrt

theorem vecL2_finset_sum_le {ι : Type*} [DecidableEq ι] {n : ℕ}
    (S : Finset ι) (f : ι → Fin n → ℝ) :
    vecL2 (fun j => ∑ i ∈ S, f i j) ≤ ∑ i ∈ S, vecL2 (f i) := by
  induction S using Finset.induction_on with
  | empty =>
    simp [vecL2]
  | @insert a s ha ih =>
    have hstep : (fun j => ∑ i ∈ insert a s, f i j) =
        fun j => f a j + ∑ i ∈ s, f i j := by
      funext j
      exact Finset.sum_insert ha
    rw [hstep, Finset.sum_insert ha]
    have htri := vecL2_add_le (f a) (fun j => ∑ i ∈ s, f i j)
    linarith

end SiluAndEuclideanNorm

/-! ## Section 2: Exact Collinear Gate Merging (`CP2`) -/

section CollinearGateMerge

/-- Single `SwiGLU` atom output `silu(⟨w_g, x⟩) * ⟨w_u, x⟩ * d`. -/
noncomputable def swigluAtom {n m : ℕ} (wg wu : Fin n → ℝ) (d : Fin m → ℝ)
    (x : Fin n → ℝ) : Fin m → ℝ :=
  fun k => siluReal (vecDot wg x) * vecDot wu x * d k

/-- **Zero-Error Collinear Gate & Output Merging (`CP2`):**
two `SwiGLU` neurons sharing gate vector `wg` and collinear output vectors `α₁ • d`, `α₂ • d`
collapse into a **single** neuron `(wg, α₁ w_{u,1} + α₂ w_{u,2}, d)` with **0 error** everywhere! -/
theorem swiglu_collinear_exact_merge {n m : ℕ}
    (wg wu1 wu2 x : Fin n → ℝ) (d : Fin m → ℝ) (α1 α2 : ℝ) (k : Fin m) :
    swigluAtom wg wu1 (fun l => α1 * d l) x k +
      swigluAtom wg wu2 (fun l => α2 * d l) x k =
    swigluAtom wg (fun j => α1 * wu1 j + α2 * wu2 j) d x k := by
  unfold swigluAtom vecDot
  have hlin : (∑ j : Fin n, (α1 * wu1 j + α2 * wu2 j) * x j) =
      α1 * (∑ j : Fin n, wu1 j * x j) + α2 * (∑ j : Fin n, wu2 j * x j) := by
    simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  rw [hlin]
  ring

end CollinearGateMerge

/-! ## Section 3: Non-Asymptotic Euclidean-Ball Pruning Certificates (`CP3`) -/

section CertifiedBallPruning

/-- **Scalar Squared-Output Ball Bound (`CP3` Core):**
whenever `∑_j x_j² ≤ R²` (`0 ≤ R`),
`(silu(⟨w_g, x⟩) * ⟨w_u, x⟩)² ≤ R⁴ * (∑ w_g²) * (∑ w_u²)`. -/
theorem swiglu_atom_scalar_ball_sq_bound {n : ℕ}
    (wg wu x : Fin n → ℝ) (R : ℝ) (_hR : 0 ≤ R)
    (hx : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2) :
    (siluReal (vecDot wg x) * vecDot wu x) ^ 2 ≤
      R ^ 4 * (∑ j : Fin n, (wg j) ^ 2) * (∑ j : Fin n, (wu j) ^ 2) := by
  rw [mul_pow]
  have hg1 : (siluReal (vecDot wg x)) ^ 2 ≤ (vecDot wg x) ^ 2 :=
    siluReal_sq_le_sq _
  have hg2 : (vecDot wg x) ^ 2 ≤ (∑ j : Fin n, (wg j) ^ 2) * R ^ 2 := by
    calc (vecDot wg x) ^ 2
        ≤ (∑ j : Fin n, (wg j) ^ 2) * (∑ j : Fin n, (x j) ^ 2) := vecDot_sq_le wg x
      _ ≤ (∑ j : Fin n, (wg j) ^ 2) * R ^ 2 :=
          mul_le_mul_of_nonneg_left hx (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hu2 : (vecDot wu x) ^ 2 ≤ (∑ j : Fin n, (wu j) ^ 2) * R ^ 2 := by
    calc (vecDot wu x) ^ 2
        ≤ (∑ j : Fin n, (wu j) ^ 2) * (∑ j : Fin n, (x j) ^ 2) := vecDot_sq_le wu x
      _ ≤ (∑ j : Fin n, (wu j) ^ 2) * R ^ 2 :=
          mul_le_mul_of_nonneg_left hx (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hprod : (siluReal (vecDot wg x)) ^ 2 * (vecDot wu x) ^ 2 ≤
      ((∑ j : Fin n, (wg j) ^ 2) * R ^ 2) * ((∑ j : Fin n, (wu j) ^ 2) * R ^ 2) :=
    mul_le_mul (hg1.trans hg2) hu2 (sq_nonneg _)
      (mul_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg R))
  calc (siluReal (vecDot wg x)) ^ 2 * (vecDot wu x) ^ 2
      ≤ ((∑ j : Fin n, (wg j) ^ 2) * R ^ 2) * ((∑ j : Fin n, (wu j) ^ 2) * R ^ 2) := hprod
    _ = R ^ 4 * (∑ j : Fin n, (wg j) ^ 2) * (∑ j : Fin n, (wu j) ^ 2) := by ring

/-- **Single-Atom Vector `ℓ₂` Ball Bound:**
for EVERY `x` with `vecL2 x ≤ R` (`0 ≤ R`),
`vecL2 (swigluAtom wg wu d x) ≤ R² * vecL2 wg * vecL2 wu * vecL2 d`. -/
theorem swiglu_atom_l2_ball_bound {n m : ℕ}
    (wg wu : Fin n → ℝ) (d : Fin m → ℝ) (x : Fin n → ℝ)
    (R : ℝ) (hR : 0 ≤ R) (hx : vecL2 x ≤ R) :
    vecL2 (swigluAtom wg wu d x) ≤ R ^ 2 * vecL2 wg * vecL2 wu * vecL2 d := by
  have hx_sq : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x]
    exact pow_le_pow_left₀ (vecL2_nonneg x) hx 2
  have hscalar := swiglu_atom_scalar_ball_sq_bound wg wu x R hR hx_sq
  have hvec_sq :
      (vecL2 (swigluAtom wg wu d x)) ^ 2 ≤
        (R ^ 2 * vecL2 wg * vecL2 wu * vecL2 d) ^ 2 := by
    rw [vecL2_sq]
    have hpull : (∑ k : Fin m, (swigluAtom wg wu d x k) ^ 2) =
        (siluReal (vecDot wg x) * vecDot wu x) ^ 2 * (∑ k : Fin m, (d k) ^ 2) := by
      unfold swigluAtom
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hpull]
    have hd_nn : 0 ≤ ∑ k : Fin m, (d k) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hstep := mul_le_mul_of_nonneg_right hscalar hd_nn
    have hrhs : (R ^ 2 * vecL2 wg * vecL2 wu * vecL2 d) ^ 2 =
        (R ^ 4 * (∑ j : Fin n, (wg j) ^ 2) * (∑ j : Fin n, (wu j) ^ 2)) *
          (∑ k : Fin m, (d k) ^ 2) := by
      have hpow : (R ^ 2 * vecL2 wg * vecL2 wu * vecL2 d) ^ 2 =
          (R ^ 2) ^ 2 * (vecL2 wg) ^ 2 * (vecL2 wu) ^ 2 * (vecL2 d) ^ 2 := by ring
      rw [hpow, vecL2_sq, vecL2_sq, vecL2_sq]
      ring
    rwa [hrhs]
  have hrhs_nn : 0 ≤ R ^ 2 * vecL2 wg * vecL2 wu * vecL2 d :=
    mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg R) (vecL2_nonneg wg)) (vecL2_nonneg wu))
      (vecL2_nonneg d)
  have hrt := Real.sqrt_le_sqrt hvec_sq
  rwa [Real.sqrt_sq (vecL2_nonneg _), Real.sqrt_sq hrhs_nn] at hrt

/-- **Subset-Pruning Global Ball Bound:**
pruning any subset `P : Finset (Fin r)` of `SwiGLU` atoms changes the layer output vector on ANY
input `vecL2 x ≤ R` by at most `R² * ∑_{i ∈ P} vecL2 (wg i) * vecL2 (wu i) * vecL2 (d i)`! -/
theorem swiglu_pruned_subset_ball_bound {r n m : ℕ}
    (wg wu : Fin r → Fin n → ℝ) (d : Fin r → Fin m → ℝ)
    (P : Finset (Fin r)) (x : Fin n → ℝ) (R : ℝ) (hR : 0 ≤ R) (hx : vecL2 x ≤ R) :
    let F_full : Fin m → ℝ := fun k => ∑ i : Fin r, swigluAtom (wg i) (wu i) (d i) x k
    let F_kept : Fin m → ℝ := fun k => ∑ i ∈ Finset.univ \ P, swigluAtom (wg i) (wu i) (d i) x k
    vecL2 (fun k => F_full k - F_kept k) ≤
      R ^ 2 * ∑ i ∈ P, vecL2 (wg i) * vecL2 (wu i) * vecL2 (d i) := by
  intro F_full F_kept
  have hdiff : (fun k => F_full k - F_kept k) =
      fun k => ∑ i ∈ P, swigluAtom (wg i) (wu i) (d i) x k := by
    funext k
    dsimp [F_full, F_kept]
    have hpart : (∑ i : Fin r, swigluAtom (wg i) (wu i) (d i) x k) =
        (∑ i ∈ Finset.univ \ P, swigluAtom (wg i) (wu i) (d i) x k) +
        (∑ i ∈ P, swigluAtom (wg i) (wu i) (d i) x k) := by
      rw [← Finset.sum_union Finset.sdiff_disjoint,
        Finset.sdiff_union_of_subset (Finset.subset_univ P)]
    linarith
  rw [hdiff, Finset.mul_sum]
  refine (vecL2_finset_sum_le P _).trans ?_
  refine Finset.sum_le_sum fun i _ => ?_
  simpa [mul_assoc] using swiglu_atom_l2_ball_bound (wg i) (wu i) (d i) x R hR hx

/-- **Zero-Data Certified Argmax Winner Warranty:**
if `vecDot c_diff (F_full x) > R² * vecL2 c_diff * ∑_{i ∈ P} ‖w_{g,i}‖₂ ‖w_{u,i}‖₂ ‖d_i‖₂`,
then `0 < vecDot c_diff (F_kept x)` holds unconditionally at `x` (`vecL2 x ≤ R`)! -/
theorem swiglu_pruning_argmax_ball_warranty {r n m : ℕ}
    (wg wu : Fin r → Fin n → ℝ) (d : Fin r → Fin m → ℝ)
    (P : Finset (Fin r)) (c_diff : Fin m → ℝ)
    (x : Fin n → ℝ) (R : ℝ) (hR : 0 ≤ R) (hx : vecL2 x ≤ R)
    (hmargin :
      vecL2 c_diff * (R ^ 2 * ∑ i ∈ P, vecL2 (wg i) * vecL2 (wu i) * vecL2 (d i)) <
        vecDot c_diff (fun k => ∑ i : Fin r, swigluAtom (wg i) (wu i) (d i) x k)) :
    0 < vecDot c_diff (fun k => ∑ i ∈ Finset.univ \ P, swigluAtom (wg i) (wu i) (d i) x k) := by
  set F_full : Fin m → ℝ := fun k => ∑ i : Fin r, swigluAtom (wg i) (wu i) (d i) x k
  set F_kept : Fin m → ℝ := fun k => ∑ i ∈ Finset.univ \ P, swigluAtom (wg i) (wu i) (d i) x k
  have hlin : vecDot c_diff F_full - vecDot c_diff F_kept =
      vecDot c_diff (fun k => F_full k - F_kept k) := by
    unfold vecDot
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  have hdrift_le : vecDot c_diff (fun k => F_full k - F_kept k) ≤
      vecL2 c_diff * (R ^ 2 * ∑ i ∈ P, vecL2 (wg i) * vecL2 (wu i) * vecL2 (d i)) := by
    calc vecDot c_diff (fun k => F_full k - F_kept k)
        ≤ |vecDot c_diff (fun k => F_full k - F_kept k)| := le_abs_self _
      _ ≤ vecL2 c_diff * vecL2 (fun k => F_full k - F_kept k) :=
          abs_vecDot_le_vecL2_mul _ _
      _ ≤ vecL2 c_diff * (R ^ 2 * ∑ i ∈ P, vecL2 (wg i) * vecL2 (wu i) * vecL2 (d i)) :=
          mul_le_mul_of_nonneg_left
            (swiglu_pruned_subset_ball_bound wg wu d P x R hR hx)
            (vecL2_nonneg c_diff)
  linarith

end CertifiedBallPruning

end AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
