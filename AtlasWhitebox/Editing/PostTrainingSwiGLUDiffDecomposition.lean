import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-!
# Post-Training `SwiGLU` Differential Tensor & Functional Attribution (`Instruct − Base`)

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) governing exact native from-weights auditing of post-trained / aligned
`SwiGLU` models (`θ_inst = θ_base + Δθ`, e.g., `Llama-3.1-8B-Instruct − Llama-3.1-8B`):

1. **Exact 7-Channel Multilinear Cubic Slice Decomposition (`PD1`):**
   - `swiglu_cubic_seven_channel_diff`: unlike linear layers (where `Δ(W x) = (ΔW) x`), post-training
     a `SwiGLU` block `(Wg + dWg, Wu + dWu, Wd + dWd)` shifts its third-order cubic operator
     `T_3(g)` by **seven distinct multilinear channels**:
       (1) `dWg`-only (`gate` steering on base `up/down`),
       (2) `dWu`-only (`up` steering on base `gate/down`),
       (3) `dWd`-only (`down` readout steering on base `gate/up`),
       (4) `dWg × dWu` (`input bilinear conjunction` on base `down`),
       (5) `dWg × dWd` (`gate-to-readout` circuit),
       (6) `dWu × dWd` (`up-to-readout` circuit), and
       (7) `dWg × dWu × dWd` (`purely emergent 3-way post-training circuit`!).
2. **Exact 4-Channel Nonlinear `silu` Functional Attribution (`PD2`):**
   - `swiglu_nonlinear_four_channel_diff`: for EVERY input `x ∈ ℝ^n`, the exact nonlinear output
     shift `F_inst(x) - F_base(x)` decomposes with **identically `0` residual** into:
       - `ch1_up_down_on_base_gate`: `dWd(silu(Wg x) ⊙ Wu x) + (Wd + dWd)(silu(Wg x) ⊙ dWu x)`
         (post-training value/readout edits firing on *pre-existing* base gates),
       - `ch2_gate_shift_on_base_up_down`: `Wd((silu((Wg + dWg) x) - silu(Wg x)) ⊙ Wu x)`
         (post-training gate re-routing of *pre-existing* base knowledge),
       - `ch3_gate_shift_cross`: `dWd(Δg ⊙ Wu x) + Wd(Δg ⊙ dWu x)`,
       - `ch4_emergent_triple_delta`: `dWd((silu((Wg + dWg) x) - silu(Wg x)) ⊙ dWu x)`
         (newly synthesized post-training circuits absent from base!).
3. **Calculus-Free Global `2`-Lipschitz `silu` Gate Shift Law (`PD3`):**
   - `siluReal_antipodal_sub`: exact antipodal law `siluReal z - siluReal (-z) = z` for all `z ∈ ℝ`.
   - `siluReal_global_two_lipschitz`: `|siluReal a - siluReal b| ≤ 2 * |a - b|` for ALL `a, b ∈ ℝ`
     (proved purely from `Real.add_one_le_exp` + `siluReal_antipodal_sub` with zero calculus!),
     yielding non-asymptotic Euclidean-ball bounds on all gate-shift channels (`ch2`, `ch3`, `ch4`)!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Exact 7-Channel Cubic Tensor Shift (`PD1`) -/

section CubicSevenChannelDiff

/-- **Exact 7-Channel Cubic Slice Decomposition (`PD1`):**
`(Wg + dWg)ᵀ diag(c + dc) (Wu + dWu) - Wgᵀ diag(c) Wu` decomposes identically into the 3 first-order
single-matrix edits, 3 second-order pairwise cross-edits, and 1 third-order emergent `dWg × dc × dWu`
alignment tensor! -/
theorem swiglu_cubic_seven_channel_diff {n k : ℕ}
    (Wg dWg Wu dWu : Matrix (Fin k) (Fin n) ℝ) (c dc : Fin k → ℝ) :
    (Wg + dWg).transpose * Matrix.diagonal (c + dc) * (Wu + dWu) -
      Wg.transpose * Matrix.diagonal c * Wu =
    dWg.transpose * Matrix.diagonal c * Wu +
      Wg.transpose * Matrix.diagonal c * dWu +
      Wg.transpose * Matrix.diagonal dc * Wu +
      dWg.transpose * Matrix.diagonal c * dWu +
      dWg.transpose * Matrix.diagonal dc * Wu +
      Wg.transpose * Matrix.diagonal dc * dWu +
      dWg.transpose * Matrix.diagonal dc * dWu := by
  have hdiag : Matrix.diagonal (c + dc) = Matrix.diagonal c + Matrix.diagonal dc := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [Matrix.diagonal_apply_ne _ hij]
  rw [Matrix.transpose_add, hdiag]
  simp only [Matrix.add_mul, Matrix.mul_add]
  abel

end CubicSevenChannelDiff

/-! ## Section 2: Exact 4-Channel Nonlinear `SwiGLU` `Instruct − Base` Attribution (`PD2`) -/

section NonlinearFourChannelDiff

/-- **Exact 4-Channel Nonlinear `SwiGLU` Functional Decomposition (`PD2`):**
for ANY base gate vector `g`, aligned gate vector `g_inst`, base up vector `u`, up delta `du`, and
down matrices `Wd, dWd`, `F_inst - F_base` equals the sum of the 4 native channels with **0 residual**! -/
theorem swiglu_nonlinear_four_channel_diff {k m : ℕ}
    (g g_inst u du : Fin k → ℝ) (Wd dWd : Fin m → Fin k → ℝ) (o : Fin m) :
    (∑ i : Fin k, (Wd o i + dWd o i) * (g_inst i * (u i + du i))) -
      (∑ i : Fin k, Wd o i * (g i * u i)) =
    (∑ i : Fin k, (dWd o i * (g i * u i) + (Wd o i + dWd o i) * (g i * du i))) +
      (∑ i : Fin k, Wd o i * ((g_inst i - g i) * u i)) +
      (∑ i : Fin k, (dWd o i * ((g_inst i - g i) * u i) + Wd o i * ((g_inst i - g i) * du i))) +
      (∑ i : Fin k, dWd o i * ((g_inst i - g i) * du i)) := by
  rw [← Finset.sum_sub_distrib]
  repeat rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Concrete instantiation of `swiglu_nonlinear_four_channel_diff` on full `siluReal` `SwiGLU` forward
passes (`g_i = silu(⟨wg_i, x⟩)` and `g_inst_i = silu(⟨wg_i + dwg_i, x⟩)`). -/
theorem swiglu_forward_instruct_minus_base_exact {k n m : ℕ}
    (wg dwg wu dwu : Fin k → Fin n → ℝ) (Wd dWd : Fin m → Fin k → ℝ)
    (x : Fin n → ℝ) (o : Fin m) :
    let g : Fin k → ℝ := fun i => siluReal (vecDot (wg i) x)
    let g_inst : Fin k → ℝ := fun i => siluReal (vecDot (fun j => wg i j + dwg i j) x)
    let u : Fin k → ℝ := fun i => vecDot (wu i) x
    let du : Fin k → ℝ := fun i => vecDot (dwu i) x
    (∑ i : Fin k, (Wd o i + dWd o i) * (g_inst i * vecDot (fun j => wu i j + dwu i j) x)) -
      (∑ i : Fin k, Wd o i * (g i * u i)) =
    (∑ i : Fin k, (dWd o i * (g i * u i) + (Wd o i + dWd o i) * (g i * du i))) +
      (∑ i : Fin k, Wd o i * ((g_inst i - g i) * u i)) +
      (∑ i : Fin k, (dWd o i * ((g_inst i - g i) * u i) + Wd o i * ((g_inst i - g i) * du i))) +
      (∑ i : Fin k, dWd o i * ((g_inst i - g i) * du i)) := by
  intro g g_inst u du
  have hu_add : ∀ i : Fin k, vecDot (fun j => wu i j + dwu i j) x = u i + du i := by
    intro i
    dsimp [u, du, vecDot]
    simp only [add_mul, Finset.sum_add_distrib]
  simp_rw [hu_add]
  exact swiglu_nonlinear_four_channel_diff g g_inst u du Wd dWd o

end NonlinearFourChannelDiff

/-! ## Section 3: Calculus-Free Global `2`-Lipschitz `silu` Gate Shift Bound (`PD3`) -/

section GlobalSiluLipschitz

/-- **Exact `silu` Antipodal Difference Identity:**
`siluReal z - siluReal (-z) = z` identically for EVERY `z ∈ ℝ`! -/
theorem siluReal_antipodal_sub (z : ℝ) :
    siluReal z - siluReal (-z) = z := by
  unfold siluReal
  rw [neg_neg]
  have h1 : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  have h2 : 0 < 1 + Real.exp z := by linarith [Real.exp_pos z]
  have hexp_mul : Real.exp (-z) * Real.exp z = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  field_simp [h1.ne', h2.ne']
  linear_combination -z * hexp_mul

/-- Nonnegative-domain `silu` monotonicity & `2`-Lipschitz bound (`0 ≤ b ≤ a`):
`0 ≤ siluReal a - siluReal b ≤ 2 * (a - b)`. -/
private lemma siluReal_sub_bounds_nonneg {a b : ℝ} (hb0 : 0 ≤ b) (hba : b ≤ a) :
    0 ≤ siluReal a - siluReal b ∧ siluReal a - siluReal b ≤ 2 * (a - b) := by
  unfold siluReal
  set ea := Real.exp (-a)
  set eb := Real.exp (-b)
  have hea_pos : 0 < ea := Real.exp_pos (-a)
  have heb_pos : 0 < eb := Real.exp_pos (-b)
  have hda : 1 < 1 + ea := by linarith
  have hdb : 1 < 1 + eb := by linarith
  have hda_pos : 0 < 1 + ea := by linarith
  have hdb_pos : 0 < 1 + eb := by linarith
  -- Split `a / (1 + ea) - b / (1 + eb) = (a - b) / (1 + ea) + b * (eb - ea) / ((1 + ea)(1 + eb))`
  have hsplit : a / (1 + ea) - b / (1 + eb) =
      (a - b) / (1 + ea) + b * (eb - ea) / ((1 + ea) * (1 + eb)) := by
    field_simp [hda_pos.ne', hdb_pos.ne']
    ring
  rw [hsplit]
  have hea_le_eb : ea ≤ eb := Real.exp_le_exp.mpr (by linarith)
  have hterm1_nn : 0 ≤ (a - b) / (1 + ea) := div_nonneg (by linarith) hda_pos.le
  have hterm2_nn : 0 ≤ b * (eb - ea) / ((1 + ea) * (1 + eb)) :=
    div_nonneg (mul_nonneg hb0 (by linarith)) (mul_pos hda_pos hdb_pos).le
  refine ⟨by linarith, ?_⟩
  have hterm1_le : (a - b) / (1 + ea) ≤ a - b := by
    rw [div_le_iff₀ hda_pos]
    nlinarith
  -- Bound `eb - ea = eb * (1 - exp(-(a - b))) ≤ eb * (a - b)` via `Real.add_one_le_exp`!
  have hexp_diff : eb - ea ≤ eb * (a - b) := by
    have hmul : ea = eb * Real.exp (-(a - b)) := by
      dsimp [ea, eb]
      rw [← Real.exp_add]
      congr 1
      ring
    have h1 : 1 - (a - b) ≤ Real.exp (-(a - b)) := by
      have h := Real.add_one_le_exp (-(a - b))
      linarith
    rw [hmul]
    nlinarith
  -- Also `b * eb ≤ 1 + eb` because `b ≤ exp(b)` => `b * exp(-b) ≤ 1 < 1 + exp(-b)`!
  have hbeb_le : b * eb ≤ (1 + ea) * (1 + eb) := by
    have hb_le_expb : b ≤ Real.exp b := by
      have h := Real.add_one_le_exp b
      linarith
    have hprod1 : Real.exp b * eb = 1 := by
      dsimp [eb]
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hbeb_le_one : b * eb ≤ 1 := by nlinarith
    nlinarith
  have hterm2_le : b * (eb - ea) / ((1 + ea) * (1 + eb)) ≤ a - b := by
    rw [div_le_iff₀ (mul_pos hda_pos hdb_pos)]
    have hstep1 : b * (eb - ea) ≤ (b * eb) * (a - b) := by nlinarith
    have hstep2 : (b * eb) * (a - b) ≤ ((1 + ea) * (1 + eb)) * (a - b) :=
      mul_le_mul_of_nonneg_right hbeb_le (by linarith)
    linarith
  linarith

private lemma siluReal_lip_ordered {a b : ℝ} (hba : b ≤ a) :
    |siluReal a - siluReal b| ≤ 2 * (a - b) := by
  rcases le_or_gt 0 b with hb0 | hb_neg
  · -- Case `0 ≤ b ≤ a`
    have hbnd := siluReal_sub_bounds_nonneg hb0 hba
    rw [abs_of_nonneg hbnd.1]
    exact hbnd.2
  · rcases le_or_gt a 0 with ha0 | ha_pos
    · -- Case `b ≤ a ≤ 0`: reduce to `0 ≤ -a ≤ -b` via `siluReal(-u) = siluReal(u) - u`!
      have hbnd := siluReal_sub_bounds_nonneg (a := -b) (b := -a) (by linarith) (by linarith)
      have ha_anti := siluReal_antipodal_sub (-a)
      have hb_anti := siluReal_antipodal_sub (-b)
      rw [neg_neg] at ha_anti hb_anti
      have hrew : siluReal a - siluReal b = (a - b) - (siluReal (-b) - siluReal (-a)) := by
        linarith
      rw [hrew, abs_le]
      constructor <;> linarith [hbnd.1, hbnd.2]
    · -- Case `b < 0 < a`: triangle inequality at `0` using `|siluReal z| ≤ |z|`!
      have ha_abs := siluReal_abs_le_abs a
      have hb_abs := siluReal_abs_le_abs b
      rw [abs_of_pos ha_pos] at ha_abs
      rw [abs_of_neg hb_neg] at hb_abs
      calc |siluReal a - siluReal b|
          ≤ |siluReal a| + |siluReal b| := abs_sub _ _
        _ ≤ a + (-b) := add_le_add ha_abs hb_abs
        _ ≤ 2 * (a - b) := by linarith

/-- **Calculus-Free Global `2`-Lipschitz `silu` Theorem (`PD3`):**
for EVERY `a, b ∈ ℝ`, `|siluReal a - siluReal b| ≤ 2 * |a - b|`. -/
theorem siluReal_global_two_lipschitz (a b : ℝ) :
    |siluReal a - siluReal b| ≤ 2 * |a - b| := by
  rcases le_total b a with hba | hab
  · simpa [abs_of_nonneg (sub_nonneg.mpr hba)] using siluReal_lip_ordered hba
  · rw [abs_sub_comm, abs_sub_comm a b]
    simpa [abs_of_nonneg (sub_nonneg.mpr hab)] using siluReal_lip_ordered hab

/-- **Gate-Shift Single-Neuron Ball Bound:**
on `vecL2 x ≤ R` (`0 ≤ R`), shifting gate `wg` by `dwg` changes `siluReal` pre-output by at most
`2 * R * vecL2 dwg`! -/
theorem siluReal_gate_shift_ball_bound {n : ℕ}
    (wg dwg x : Fin n → ℝ) (R : ℝ) (_hR : 0 ≤ R) (hx : vecL2 x ≤ R) :
    |siluReal (vecDot (fun j => wg j + dwg j) x) - siluReal (vecDot wg x)| ≤
      2 * R * vecL2 dwg := by
  have hdiff_dot : vecDot (fun j => wg j + dwg j) x - vecDot wg x = vecDot dwg x := by
    unfold vecDot
    simp only [add_mul, Finset.sum_add_distrib, add_sub_cancel_left]
  calc |siluReal (vecDot (fun j => wg j + dwg j) x) - siluReal (vecDot wg x)|
      ≤ 2 * |vecDot (fun j => wg j + dwg j) x - vecDot wg x| :=
        siluReal_global_two_lipschitz _ _
    _ = 2 * |vecDot dwg x| := by rw [hdiff_dot]
    _ ≤ 2 * (vecL2 dwg * vecL2 x) :=
        mul_le_mul_of_nonneg_left (abs_vecDot_le_vecL2_mul dwg x) (by norm_num)
    _ ≤ 2 * (vecL2 dwg * R) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx (vecL2_nonneg dwg)) (by norm_num)
    _ = 2 * R * vecL2 dwg := by ring

end GlobalSiluLipschitz

end AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition
