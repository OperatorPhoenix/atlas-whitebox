import Mathlib

/-!
# Exact 1-Layer ReLU Alternating-Island Width Lower Bound

Defines 1-D one-hidden-layer ReLU MLPs with linear skip (`relu1DSkip`), proves continuity and
piecewise-affine behavior on breakpoint-free intervals (`relu1DSkip_affine_of_no_breakpoint`),
proves the IVT interior-root lemma (`exists_strict_root_of_sign_change`), and proves the exact
pigeonhole width lower bound `N ≤ m + 1` for `N` alternating sign flips
(`alternating_islands_relu_width_lower_bound`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.RDTRealizabilityHierarchy

open scoped BigOperators
open Finset

section ReLUWidthLowerBound

/-- 1-D one-hidden-layer ReLU MLP with `m` hidden neurons and an arbitrary linear skip term `u * x`:
`f(x) = c + u * x + ∑_{i : Fin m} a_i * max 0 (w_i * x + b_i)`. -/
noncomputable def relu1DSkip {m : ℕ} (c u : ℝ) (a w b : Fin m → ℝ) (x : ℝ) : ℝ :=
  c + u * x + ∑ i : Fin m, a i * max 0 (w i * x + b i)

theorem relu1DSkip_continuous {m : ℕ} (c u : ℝ) (a w b : Fin m → ℝ) :
    Continuous (relu1DSkip c u a w b) :=
  (continuous_const.add (continuous_const.mul continuous_id)).add
    (continuous_finsetSum Finset.univ fun _ _ =>
      continuous_const.mul (continuous_const.max ((continuous_const.mul continuous_id).add continuous_const)))

private theorem relu_neuron_affine_of_no_breakpoint (w b p q s : ℝ)
    (hpq : p < q) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
    (hno : ¬ (w ≠ 0 ∧ -b / w ∈ Set.Ioo p q)) :
    max 0 (w * ((1 - s) * p + s * q) + b) =
      (1 - s) * max 0 (w * p + b) + s * max 0 (w * q + b) := by
  have hx_ge_p : p ≤ (1 - s) * p + s * q := by nlinarith
  have hx_le_q : (1 - s) * p + s * q ≤ q := by nlinarith
  by_cases hw0 : w = 0
  · simp only [hw0, zero_mul, zero_add]; ring
  · have hcases : -b / w ≤ p ∨ q ≤ -b / w := by
      by_contra h; push Not at h; exact hno ⟨hw0, h⟩
    have hsgn : (w * p + b ≤ 0 ∧ w * q + b ≤ 0) ∨ (0 ≤ w * p + b ∧ 0 ≤ w * q + b) := by
      rcases lt_or_gt_of_ne hw0 with hw_neg | hw_pos
      · have heq : -b / w = b / (-w) := by field_simp [hw_neg.ne]
        rcases hcases with hle | hge
        · have hp_le : w * p + b ≤ 0 := by linarith [(div_le_iff₀ (neg_pos.mpr hw_neg)).mp (heq ▸ hle)]
          exact Or.inl ⟨hp_le, by nlinarith⟩
        · have hq_ge : 0 ≤ w * q + b := by linarith [(le_div_iff₀ (neg_pos.mpr hw_neg)).mp (heq ▸ hge)]
          exact Or.inr ⟨by nlinarith, hq_ge⟩
      · rcases hcases with hle | hge
        · have hp_ge : 0 ≤ w * p + b := by linarith [(div_le_iff₀ hw_pos).mp hle]
          exact Or.inr ⟨hp_ge, by nlinarith⟩
        · have hq_le : w * q + b ≤ 0 := by linarith [(le_div_iff₀ hw_pos).mp hge]
          exact Or.inl ⟨by nlinarith, hq_le⟩
    rcases hsgn with ⟨hp_le, hq_le⟩ | ⟨hp_ge, hq_ge⟩
    · have hx_le : w * ((1 - s) * p + s * q) + b ≤ 0 := by
        have : w * ((1 - s) * p + s * q) + b = (1 - s) * (w * p + b) + s * (w * q + b) := by ring
        nlinarith
      rw [max_eq_left hx_le, max_eq_left hp_le, max_eq_left hq_le]; ring
    · have hx_ge : 0 ≤ w * ((1 - s) * p + s * q) + b := by
        have : w * ((1 - s) * p + s * q) + b = (1 - s) * (w * p + b) + s * (w * q + b) := by ring
        nlinarith
      rw [max_eq_right hx_ge, max_eq_right hp_ge, max_eq_right hq_ge]; ring

/-- If no neuron breakpoint `-b_i / w_i` (`w_i ≠ 0`) lies strictly inside `(p, q)`, then
`relu1DSkip` is **exact affine** on `[p, q]`. -/
theorem relu1DSkip_affine_of_no_breakpoint {m : ℕ} (c u : ℝ) (a w b : Fin m → ℝ)
    {p q : ℝ} (hpq : p < q)
    (hno : ∀ i : Fin m, ¬ (w i ≠ 0 ∧ -b i / w i ∈ Set.Ioo p q))
    {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    relu1DSkip c u a w b ((1 - s) * p + s * q) =
      (1 - s) * relu1DSkip c u a w b p + s * relu1DSkip c u a w b q := by
  unfold relu1DSkip
  have hsum : (∑ i : Fin m, a i * max 0 (w i * ((1 - s) * p + s * q) + b i)) =
      (1 - s) * (∑ i : Fin m, a i * max 0 (w i * p + b i)) +
      s * (∑ i : Fin m, a i * max 0 (w i * q + b i)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [relu_neuron_affine_of_no_breakpoint (w i) (b i) p q s hpq hs0 hs1 (hno i)]; ring
  rw [hsum]; ring

/-- Any continuous real function with a strict sign change `f x * f y < 0` on `x < y` has an
interior root `r ∈ (x, y)`. -/
theorem exists_strict_root_of_sign_change {f : ℝ → ℝ} (hf : Continuous f) {x y : ℝ}
    (hxy : x < y) (hsign : f x * f y < 0) :
    ∃ r ∈ Set.Ioo x y, f r = 0 := by
  have hx_ne : f x ≠ 0 := fun h0 => by rw [h0, zero_mul] at hsign; exact lt_irrefl 0 hsign
  have hy_ne : f y ≠ 0 := fun h0 => by rw [h0, mul_zero] at hsign; exact lt_irrefl 0 hsign
  rcases lt_or_gt_of_ne hx_ne with hx_neg | hx_pos
  · obtain ⟨r, hr_Icc, hfr⟩ := intermediate_value_Icc hxy.le hf.continuousOn
      ⟨hx_neg.le, (by nlinarith : 0 < f y).le⟩
    exact ⟨r, ⟨lt_of_le_of_ne hr_Icc.1 fun h => hx_ne (h ▸ hfr),
      lt_of_le_of_ne hr_Icc.2 fun h => hy_ne (h ▸ hfr)⟩, hfr⟩
  · have h0_mem : (0 : ℝ) ∈ Set.Icc (-f x) (-f y) := ⟨by linarith, by linarith [(by nlinarith : f y < 0)]⟩
    obtain ⟨r, hr_Icc, hfr⟩ := intermediate_value_Icc hxy.le hf.neg.continuousOn h0_mem
    have hfr0 : f r = 0 := by simpa [Pi.neg_apply] using hfr
    exact ⟨r, ⟨lt_of_le_of_ne hr_Icc.1 fun h => hx_ne (h ▸ hfr0),
      lt_of_le_of_ne hr_Icc.2 fun h => hy_ne (h ▸ hfr0)⟩, hfr0⟩

/-- **Exact Alternating-Island 1-Layer ReLU Width Lower Bound (`alternating_islands_relu_width_lower_bound`):**
If a 1-hidden-layer ReLU MLP with `m` hidden neurons (even with an arbitrary linear skip `u * x`!)
undergoes `N` strict sign flips along `t 0 < t 1 < ... < t N` (`f(t_k) * f(t_{k+1}) < 0`), then
`N ≤ m + 1` (equivalently `m ≥ N - 1` neurons are strictly required)! -/
theorem alternating_islands_relu_width_lower_bound {m N : ℕ} (c u : ℝ) (a w b : Fin m → ℝ)
    (t : Fin (N + 1) → ℝ) (ht : StrictMono t)
    (halt : ∀ k : Fin N,
      relu1DSkip c u a w b (t k.castSucc) * relu1DSkip c u a w b (t k.succ) < 0) :
    N ≤ m + 1 := by
  by_cases hN0 : N = 0
  · omega
  · have hroot : ∀ k : Fin N, ∃ r ∈ Set.Ioo (t k.castSucc) (t k.succ),
        relu1DSkip c u a w b r = 0 := fun k =>
      exists_strict_root_of_sign_change (relu1DSkip_continuous c u a w b)
        (ht (by show k.val < k.val + 1; omega)) (halt k)
    let r : Fin N → ℝ := fun k => Classical.choose (hroot k)
    have hr_spec : ∀ k : Fin N,
        r k ∈ Set.Ioo (t k.castSucc) (t k.succ) ∧ relu1DSkip c u a w b (r k) = 0 :=
      fun k => Classical.choose_spec (hroot k)
    have hr_mono : StrictMono r := fun k₁ k₂ hlt => by
      have h1 := (hr_spec k₁).1.2
      have h2 := ht.monotone (show k₁.succ ≤ k₂.castSucc from hlt)
      have h3 := (hr_spec k₂).1.1
      linarith
    have hbp : ∀ j : Fin (N - 1), ∃ i : Fin m,
        w i ≠ 0 ∧ -b i / w i ∈ Set.Ioo (r ⟨j.val, by omega⟩) (r ⟨j.val + 1, by omega⟩) := by
      intro j
      let kL : Fin N := ⟨j.val, by omega⟩
      let kR : Fin N := ⟨j.val + 1, by omega⟩
      have hr_lt : r kL < r kR := hr_mono (Fin.mk_lt_mk.mpr (Nat.lt_succ_self j.val))
      by_contra hnone; push Not at hnone
      let tm : ℝ := t ⟨j.val + 1, by omega⟩
      have htm_lo : r kL < tm := (hr_spec kL).1.2
      have htm_hi : tm < r kR := (hr_spec kR).1.1
      let s : ℝ := (tm - r kL) / (r kR - r kL)
      have hden : 0 < r kR - r kL := sub_pos.mpr hr_lt
      have hs0 : 0 ≤ s := div_nonneg (sub_pos.mpr htm_lo).le hden.le
      have hs1 : s ≤ 1 := (div_le_one hden).mpr (by linarith)
      have hcomb : (1 - s) * r kL + s * r kR = tm := by dsimp only [s]; field_simp [hden.ne']; ring
      have haff := relu1DSkip_affine_of_no_breakpoint c u a w b hr_lt
        (fun i hi => hnone i hi.1 hi.2) hs0 hs1
      rw [hcomb, (hr_spec kL).2, (hr_spec kR).2] at haff
      have hflip := halt kL
      change relu1DSkip c u a w b (t kL.castSucc) * relu1DSkip c u a w b tm < 0 at hflip
      rw [show relu1DSkip c u a w b tm = 0 by linarith, mul_zero] at hflip
      exact lt_irrefl 0 hflip
    let hit : Fin (N - 1) → Fin m := fun j => Classical.choose (hbp j)
    have hhit_spec : ∀ j : Fin (N - 1),
        w (hit j) ≠ 0 ∧
        -b (hit j) / w (hit j) ∈ Set.Ioo (r ⟨j.val, by omega⟩) (r ⟨j.val + 1, by omega⟩) :=
      fun j => Classical.choose_spec (hbp j)
    have hne_of_lt : ∀ {j₁ j₂ : Fin (N - 1)}, j₁.val < j₂.val → hit j₁ ≠ hit j₂ := fun {j₁ j₂} hlt heq => by
      have h1 := (hhit_spec j₁).2.2
      have h2 : r ⟨j₁.val + 1, by omega⟩ ≤ r ⟨j₂.val, by omega⟩ :=
        hr_mono.monotone (by show j₁.val + 1 ≤ j₂.val; omega)
      have h3 := (hhit_spec j₂).2.1
      rw [heq] at h1; linarith
    have hhit_inj : Function.Injective hit := fun j₁ j₂ heq => by_contra fun hne => by
      rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hlt
      · exact hne_of_lt hlt heq
      · exact hne_of_lt hlt heq.symm
    have hcard := Fintype.card_le_of_injective hit hhit_inj
    simp only [Fintype.card_fin] at hcard; omega

end ReLUWidthLowerBound

end AtlasWhitebox.RDT.RDTRealizabilityHierarchy
