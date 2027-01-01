import Mathlib
import AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-!
# `SwiGLU` Task-Arithmetic Curvature Defect (`λ = -1` Unlearning Paradox) vs. Exact Slot Algebra

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) uncovering why linear weight-space **Task Arithmetic** (`W₀ + ∑_e λ_e ΔW_e`,
Ilharco et al. / `TIES` / `DARE`) systematically fails under **task negation / unlearning (`λ = -1`)**
and multi-task merging on `SwiGLU` layers — and how **Readout-Scaled Disjoint-Slot Compilation**
restores machine-exact linearity across ALL `λ ∈ ℝ^E`:

1. **The `SwiGLU` Task-Negation (`λ = -1`) Quadratic Doubling Paradox (`WV10_10`):**
   - `swiglu_task_arithmetic_negation_paradox`:
     (a) On the bilinear gate-up interaction `Q(λ) = wd ((wg₀ + λ dwg) x)((wu₀ + λ dwu) x)`,
         linear Task Arithmetic predicts `Q(0) - (Q(1) - Q(0))` at `λ = -1`, missing the exact
         **`+2 * wd * (dwg * x) * (dwu * x)` quadratic self-curvature ghost** (`(-1)(-2) = +2`)!
     (b) On the exact nonlinear `siluReal` gate `f(λ) = siluReal(2λ) · λ`, `f(0) = 0` and
         `f(1) > 0`, yet **negating the task vector (`λ = -1`) STILL produces `f(-1) > 0`**
         (because both `siluReal` and `up` flip sign into the negative trough, multiplying two
         negatives into a strictly positive ghost instead of `-f(1) < 0`!)
2. **Exact Multi-Task `SwiGLU` Bilinear Self-Curvature & Cross-Task Interference (`WV10_11`):**
   - `multi_task_bilinear_cross_interference_exact`: decomposes the multi-task `∑_e λ_e Δ_e` defect
     into `∑_e λ_e(λ_e - 1) B(Δ_e, Δ_e) + ∑_a ∑_{b ≠ a} λ_a λ_b B(Δ_a, Δ_b)`.
3. **All-`λ` Exact Linear Slot-Compiled Task Algebra (`WV10_12`):**
   - `slot_compiled_task_algebra_exact_all_real_lambda`: assigning `E` tasks to pairwise disjoint
     vacated `SwiGLU` slot sets `S_slot e` and scaling **only the linear readout columns**
     `Wd_m[:, i] = λ_e Wd_e[:, i]` (leaving `Wg_e, Wu_e` unscaled) eliminates `100%` of self-curvature
     and cross-task ghosts across **every `λ ∈ ℝ^E`** — including exact `λ_e = -1` surgical task
     negation and `λ_e = 0` erasure!
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.TaskArithmeticCurvatureDefectAndSlotCompiler

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: The `λ = -1` Task-Negation Paradox & Multi-Task Defect (`WV10_10–11`) -/

section TaskArithmeticCurvatureDefect

/-- **The `SwiGLU` Task-Negation (`λ = -1`) Quadratic Doubling Paradox (`WV10_10`):**
proves both the `+2 wd (dwg x)(dwu x)` bilinear negation defect AND the exact nonlinear `siluReal`
sign-inversion failure (`f(0) = 0`, `f(1) > 0`, and `f(-1) > 0` instead of `< 0`!) -/
theorem swiglu_task_arithmetic_negation_paradox
    (wd wg₀ wu₀ dwg dwu x : ℝ) :
    (let Q : ℝ → ℝ := fun lam => wd * ((wg₀ + lam * dwg) * x) * ((wu₀ + lam * dwu) * x)
     Q (-1) - (Q 0 + (-1) * (Q 1 - Q 0)) = 2 * wd * (dwg * x) * (dwu * x)) ∧
    (let f : ℝ → ℝ := fun lam => siluReal (lam * 2) * (lam * 1)
     f 0 = 0 ∧ 0 < f 1 ∧ 0 < f (-1)) := by
  refine ⟨?_, ?_⟩
  · dsimp only
    ring
  · dsimp only
    unfold siluReal
    refine ⟨?_, ?_, ?_⟩
    · norm_num
    · have hexp_pos : 0 < 1 + Real.exp (-(1 * 2 : ℝ)) := by linarith [Real.exp_pos (-(1 * 2 : ℝ))]
      have hrew : (1 * 2 : ℝ) / (1 + Real.exp (-(1 * 2 : ℝ))) * (1 * 1) =
          2 / (1 + Real.exp (-(1 * 2 : ℝ))) := by ring
      rw [hrew]
      exact div_pos (by norm_num) hexp_pos
    · have hexp2_pos : 0 < 1 + Real.exp 2 := by linarith [Real.exp_pos 2]
      have hneg : -(-1 * 2 : ℝ) = 2 := by ring
      rw [hneg]
      have hrew : (-1 * 2 : ℝ) / (1 + Real.exp 2) * (-1 * 1) = 2 / (1 + Real.exp 2) := by ring
      rw [hrew]
      exact div_pos (by norm_num) hexp2_pos

/-- **Exact Multi-Task Bilinear Self-Curvature & Cross-Task Interference (`WV10_11`):**
decomposes `Q(W₀ + ∑_e λ_e Δ_e) - (Q(W₀) + ∑_e λ_e (Q(W₀ + Δ_e) - Q(W₀)))` into `λ_e(λ_e - 1)`
self-curvature plus `λ_a λ_b` (`b ≠ a`) pairwise task cross-talk! -/
theorem multi_task_bilinear_cross_interference_exact
    {E_cnt n : ℕ}
    (lam : Fin E_cnt → ℝ) (wd : ℝ)
    (wg₀ wu₀ : Fin n → ℝ) (dwg dwu : Fin E_cnt → Fin n → ℝ) (x : Fin n → ℝ) :
    let Q_merge : ℝ := wd * vecDot (fun j => wg₀ j + ∑ e : Fin E_cnt, lam e * dwg e j) x *
      vecDot (fun j => wu₀ j + ∑ e : Fin E_cnt, lam e * dwu e j) x
    let Q_zero : ℝ := wd * vecDot wg₀ x * vecDot wu₀ x
    let Q_single : Fin E_cnt → ℝ := fun e =>
      wd * vecDot (fun j => wg₀ j + dwg e j) x * vecDot (fun j => wu₀ j + dwu e j) x
    Q_merge - (Q_zero + ∑ e : Fin E_cnt, lam e * (Q_single e - Q_zero)) =
      (∑ e : Fin E_cnt, lam e * (lam e - 1) * (wd * vecDot (dwg e) x * vecDot (dwu e) x)) +
        ∑ a : Fin E_cnt, ∑ b ∈ Finset.univ.filter (fun b => b ≠ a),
          lam a * lam b * (wd * vecDot (dwg a) x * vecDot (dwu b) x) := by
  intro Q_merge Q_zero Q_single
  have hdot_add_sum : ∀ (w₀ : Fin n → ℝ) (dw : Fin E_cnt → Fin n → ℝ),
      vecDot (fun j => w₀ j + ∑ e : Fin E_cnt, lam e * dw e j) x =
        vecDot w₀ x + ∑ e : Fin E_cnt, lam e * vecDot (dw e) x := by
    intro w₀ dw
    unfold vecDot
    simp_rw [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hdot_add_one : ∀ (w₀ w₁ : Fin n → ℝ),
      vecDot (fun j => w₀ j + w₁ j) x = vecDot w₀ x + vecDot w₁ x := by
    intro w₀ w₁
    unfold vecDot
    simp_rw [add_mul, Finset.sum_add_distrib]
  let g₀ : ℝ := vecDot wg₀ x
  let u₀ : ℝ := vecDot wu₀ x
  let dg : Fin E_cnt → ℝ := fun e => vecDot (dwg e) x
  let du : Fin E_cnt → ℝ := fun e => vecDot (dwu e) x
  have hQm : Q_merge = wd * (g₀ + ∑ a : Fin E_cnt, lam a * dg a) * (u₀ + ∑ b : Fin E_cnt, lam b * du b) := by
    dsimp [Q_merge, g₀, u₀, dg, du]
    rw [hdot_add_sum wg₀ dwg, hdot_add_sum wu₀ dwu]
  have hQs : ∀ e : Fin E_cnt, Q_single e - Q_zero =
      wd * g₀ * du e + wd * dg e * u₀ + wd * dg e * du e := by
    intro e
    dsimp [Q_single, Q_zero, g₀, u₀, dg, du]
    rw [hdot_add_one wg₀ (dwg e), hdot_add_one wu₀ (dwu e)]
    ring
  have hdouble :
      wd * (∑ a : Fin E_cnt, lam a * dg a) * (∑ b : Fin E_cnt, lam b * du b) =
        (∑ a : Fin E_cnt, (lam a) ^ 2 * (wd * dg a * du a)) +
          ∑ a : Fin E_cnt, ∑ b ∈ Finset.univ.filter (fun b => b ≠ a),
            lam a * lam b * (wd * dg a * du b) := by
    rw [mul_assoc, Finset.sum_mul, Finset.mul_sum]
    have hinner : ∀ a : Fin E_cnt,
        wd * (lam a * dg a * ∑ b : Fin E_cnt, lam b * du b) =
          (lam a) ^ 2 * (wd * dg a * du a) +
            ∑ b ∈ Finset.univ.filter (fun b => b ≠ a), lam a * lam b * (wd * dg a * du b) := by
      intro a
      rw [Finset.mul_sum, Finset.mul_sum]
      have hsp := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin E_cnt))
        (fun b : Fin E_cnt => b ≠ a)
        (fun b => wd * (lam a * dg a * (lam b * du b)))).symm
      rw [hsp]
      have hnot : Finset.univ.filter (fun b : Fin E_cnt => ¬(b ≠ a)) = {a} := by
        ext b; simp
      rw [hnot, Finset.sum_singleton]
      have hd1 : wd * (lam a * dg a * (lam a * du a)) = (lam a) ^ 2 * (wd * dg a * du a) := by ring
      have hd2 : (∑ b ∈ Finset.univ.filter (fun b => b ≠ a), wd * (lam a * dg a * (lam b * du b))) =
          ∑ b ∈ Finset.univ.filter (fun b => b ≠ a), lam a * lam b * (wd * dg a * du b) :=
        Finset.sum_congr rfl fun b _ => by ring
      linarith
    simp_rw [hinner, Finset.sum_add_distrib]
  have hlin_expand :
      Q_merge = Q_zero +
        (∑ e : Fin E_cnt, lam e * (wd * g₀ * du e)) +
        (∑ e : Fin E_cnt, lam e * (wd * dg e * u₀)) +
        wd * (∑ a : Fin E_cnt, lam a * dg a) * (∑ b : Fin E_cnt, lam b * du b) := by
    rw [hQm]
    dsimp [Q_zero, g₀, u₀]
    have h1 : wd * g₀ * (∑ b : Fin E_cnt, lam b * du b) =
        ∑ e : Fin E_cnt, lam e * (wd * g₀ * du e) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun e _ => by ring
    have h2 : wd * (∑ a : Fin E_cnt, lam a * dg a) * u₀ =
        ∑ e : Fin E_cnt, lam e * (wd * dg e * u₀) := by
      rw [mul_right_comm, Finset.mul_sum]
      exact Finset.sum_congr rfl fun e _ => by ring
    linarith
  have hsingle_sum :
      (∑ e : Fin E_cnt, lam e * (Q_single e - Q_zero)) =
        (∑ e : Fin E_cnt, lam e * (wd * g₀ * du e)) +
        (∑ e : Fin E_cnt, lam e * (wd * dg e * u₀)) +
        (∑ e : Fin E_cnt, lam e * (wd * dg e * du e)) := by
    simp_rw [hQs, mul_add, Finset.sum_add_distrib]
  have hself_diff :
      (∑ e : Fin E_cnt, (lam e) ^ 2 * (wd * dg e * du e)) -
        (∑ e : Fin E_cnt, lam e * (wd * dg e * du e)) =
        ∑ e : Fin E_cnt, lam e * (lam e - 1) * (wd * dg e * du e) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun e _ => by ring
  dsimp [dg, du] at hdouble hlin_expand hsingle_sum hself_diff
  linarith

end TaskArithmeticCurvatureDefect

/-! ## Section 2: All-`λ` Exact Linear Slot-Compiled Task Algebra (`WV10_12`) -/

section SlotCompiledTaskAlgebra

/-- **All-`λ` Exact Linear Slot-Compiled Task Algebra (`WV10_12`):**
compiling `E` tasks into pairwise disjoint vacated slot blocks `S_slot e` and scaling only the
linear readout columns `Wd_m[:, i] = λ_e Wd_e[:, i]` eliminates all nonlinear self-curvature and
cross-task ghosts across **every `λ ∈ ℝ^E`** (including `λ_e = -1` surgical task negation)! -/
theorem slot_compiled_task_algebra_exact_all_real_lambda
    {E_cnt k n m : ℕ}
    (S_slot : Fin E_cnt → Finset (Fin k))
    (hdisj : ∀ a b : Fin E_cnt, a ≠ b → Disjoint (S_slot a) (S_slot b))
    (lam : Fin E_cnt → ℝ)
    (Wg₀ Wu₀ : Fin k → Fin n → ℝ) (Wd₀ : Fin m → Fin k → ℝ)
    (Wg_e Wu_e : Fin E_cnt → Fin k → Fin n → ℝ) (Wd_e : Fin E_cnt → Fin m → Fin k → ℝ)
    (Wg_m Wu_m : Fin k → Fin n → ℝ) (Wd_m : Fin m → Fin k → ℝ)
    (hkept : ∀ i : Fin k, (∀ e : Fin E_cnt, i ∉ S_slot e) →
      Wg_m i = Wg₀ i ∧ Wu_m i = Wu₀ i ∧ ∀ o : Fin m, Wd_m o i = Wd₀ o i)
    (hslot : ∀ (e : Fin E_cnt) (i : Fin k), i ∈ S_slot e →
      Wg_m i = Wg_e e i ∧ Wu_m i = Wu_e e i ∧ ∀ o : Fin m, Wd_m o i = lam e * Wd_e e o i)
    (x : Fin n → ℝ) (o : Fin m) :
    (∑ i : Fin k, Wd_m o i * (siluReal (vecDot (Wg_m i) x) * vecDot (Wu_m i) x)) =
      (∑ i ∈ Finset.univ.filter (fun i : Fin k => ∀ e : Fin E_cnt, i ∉ S_slot e),
        Wd₀ o i * (siluReal (vecDot (Wg₀ i) x) * vecDot (Wu₀ i) x)) +
      ∑ e : Fin E_cnt, lam e *
        (∑ i ∈ S_slot e, Wd_e e o i * (siluReal (vecDot (Wg_e e i) x) * vecDot (Wu_e e i) x)) := by
  let term_m : Fin k → ℝ := fun i => Wd_m o i * (siluReal (vecDot (Wg_m i) x) * vecDot (Wu_m i) x)
  have hsp := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin k))
    (fun i : Fin k => ∀ e : Fin E_cnt, i ∉ S_slot e) term_m).symm
  change ∑ i : Fin k, term_m i = _
  rw [hsp]
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    have hnot : ∀ e : Fin E_cnt, i ∉ S_slot e := (Finset.mem_filter.mp hi).2
    rcases hkept i hnot with ⟨hg, hu, hd⟩
    dsimp [term_m]
    rw [hg, hu, hd o]
  · have hbiUnion_eq :
        Finset.univ.filter (fun i : Fin k => ¬(∀ e : Fin E_cnt, i ∉ S_slot e)) =
          (Finset.univ : Finset (Fin E_cnt)).biUnion S_slot := by
      ext i
      simp
    rw [hbiUnion_eq]
    have hpw : Set.PairwiseDisjoint (↑(Finset.univ : Finset (Fin E_cnt))) S_slot :=
      fun a _ b _ hab => hdisj a b hab
    rw [Finset.sum_biUnion hpw]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    rcases hslot e i hi with ⟨hg, hu, hd⟩
    dsimp [term_m]
    rw [hg, hu, hd o]
    ring

end SlotCompiledTaskAlgebra

end AtlasWhitebox.Editing.TaskArithmeticCurvatureDefectAndSlotCompiler
