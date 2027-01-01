import Mathlib
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.RDT.CertifiedCoverNerve
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
import AtlasWhitebox.RDT.RDTRealizabilityHierarchy.ReLUWidthLowerBound

/-!
# Telgarsky Width-2 Depth-`L` Tent-Map `ReLUNet` & Exponential Depth Separation

Defines the width-2 ReLU tent map `tent`, proves `2^L`-Lipschitz continuity and exact dyadic
peak–valley alternation `tent^[L] (k / 2^L) = k % 2`, constructs the explicit width-2 depth-`L`
`TropicalPiecewiseLinearRegions.ReLUNet` realization (`tentReLUNet L`), certifies `2^(L - 1)`
pairwise disconnected positive islands with `CertifiedCoverNerve` margin balls and
`DecisionTopologyNerve` IVT walls, and proves the exponential 1-layer width lower bound
`m ≥ 2^L - 1` (`telgarsky_exponential_depth_separation`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.RDTRealizabilityHierarchy

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.CertifiedCoverNerve
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

section TelgarskySeparation

/-- Width-2 ReLU tent map `tent(x) = 2 max(0, x) - 4 max(0, x - 1/2)`. -/
noncomputable def tent (x : ℝ) : ℝ :=
  2 * max 0 x - 4 * max 0 (x - (1 : ℝ) / 2)

theorem tent_eq_of_le_half {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ (1 : ℝ) / 2) :
    tent x = 2 * x := by
  unfold tent; rw [max_eq_right h0, max_eq_left (by linarith)]; ring

theorem tent_eq_of_ge_half {x : ℝ} (h1 : (1 : ℝ) / 2 ≤ x) :
    tent x = 2 - 2 * x := by
  unfold tent; rw [max_eq_right (by linarith : (0 : ℝ) ≤ x), max_eq_right (by linarith)]; ring

/-- `tent` is globally `2`-Lipschitz on `ℝ`. -/
theorem tent_lipschitz (x y : ℝ) : |tent x - tent y| ≤ 2 * |x - y| := by
  unfold tent
  rcases le_total 0 x with hx0 | hx0 <;> rcases le_total 0 y with hy0 | hy0 <;>
    rcases le_total ((1 : ℝ) / 2) x with hx1 | hx1 <;>
    rcases le_total ((1 : ℝ) / 2) y with hy1 | hy1
  all_goals
    try rw [max_eq_right hx0]
    try rw [max_eq_left hx0]
    try rw [max_eq_right hy0]
    try rw [max_eq_left hy0]
    try rw [max_eq_right (show (0 : ℝ) ≤ x - 1 / 2 by linarith)]
    try rw [max_eq_left (show x - (1 : ℝ) / 2 ≤ 0 by linarith)]
    try rw [max_eq_right (show (0 : ℝ) ≤ y - 1 / 2 by linarith)]
    try rw [max_eq_left (show y - (1 : ℝ) / 2 ≤ 0 by linarith)]
    rw [abs_le]; constructor <;> linarith [le_abs_self (x - y), neg_le_abs (x - y)]

/-- `tent^[L]` is globally `2^L`-Lipschitz on `ℝ`. -/
theorem tent_iter_lipschitz (L : ℕ) (x y : ℝ) :
    |(tent^[L]) x - (tent^[L]) y| ≤ (2 : ℝ) ^ L * |x - y| := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', pow_succ', mul_assoc]
    exact le_trans (tent_lipschitz _ _) (mul_le_mul_of_nonneg_left ih (by norm_num))

/-- **Exact Dyadic Peak–Valley Identity (Telgarsky 2016):**
For every depth `L : ℕ` and every `0 ≤ k ≤ 2^L`,
`tent^[L] (k / 2^L) = if k % 2 = 0 then 0 else 1`. -/
theorem tent_iter_dyadic (L : ℕ) :
    ∀ k : ℕ, k ≤ 2 ^ L → (tent^[L]) ((k : ℝ) / (2 : ℝ) ^ L) = if k % 2 = 0 then 0 else 1 := by
  induction L with
  | zero =>
    intro k hk; rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;> simp
  | succ L ih =>
    intro k hk
    rw [Function.iterate_succ_apply]
    have hpow_pos : (0 : ℝ) < (2 : ℝ) ^ L := by positivity
    by_cases hle : k ≤ 2 ^ L
    · have h1 : (k : ℝ) / (2 : ℝ) ^ (L + 1) ≤ (1 : ℝ) / 2 := by
        have hkR : (k : ℝ) ≤ (2 : ℝ) ^ L := by exact_mod_cast hle
        rw [pow_succ', div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
      rw [tent_eq_of_le_half (by positivity) h1,
        show 2 * ((k : ℝ) / (2 : ℝ) ^ (L + 1)) = (k : ℝ) / (2 : ℝ) ^ L by rw [pow_succ']; field_simp [hpow_pos.ne']]
      exact ih k hle
    · have h1 : (1 : ℝ) / 2 ≤ (k : ℝ) / (2 : ℝ) ^ (L + 1) := by
        have hkR : (2 : ℝ) ^ L ≤ (k : ℝ) := by exact_mod_cast (by omega : 2 ^ L ≤ k)
        rw [pow_succ', div_le_div_iff₀ (by norm_num) (by positivity)]; linarith
      let k' : ℕ := 2 ^ (L + 1) - k
      have h2 : 2 ^ (L + 1) = 2 * 2 ^ L := pow_succ' 2 L
      have hk'_cast : (k' : ℝ) = (2 : ℝ) ^ (L + 1) - (k : ℝ) := by
        dsimp only [k']; rw [Nat.cast_sub hk]; push_cast; rfl
      rw [tent_eq_of_ge_half h1,
        show 2 - 2 * ((k : ℝ) / (2 : ℝ) ^ (L + 1)) = (k' : ℝ) / (2 : ℝ) ^ L by
          rw [hk'_cast, pow_succ']; field_simp [hpow_pos.ne'],
        ih k' (by dsimp only [k']; omega),
        show k' % 2 = k % 2 by dsimp only [k']; omega]

/-- Uniform layer width `2` for the width-2 Telgarsky tent network. -/
def tentWidth (_k : ℕ) : ℕ := 2

/-- Input ReLU layer `ℝ² → ℝ²` reading coordinate `0`: `v ↦ (max(0, v 0), max(0, v 0 - 1/2))`. -/
noncomputable def tentLayer0 : ReLULayer 2 2 where
  W := { toFun := fun v _ => v 0, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  b := fun i => if i = 0 then 0 else -(1 : ℝ) / 2

/-- Recurrent hidden ReLU layer `ℝ² → ℝ²`: `(u, v) ↦ (max(0, 2u - 4v), max(0, 2u - 4v - 1/2))`. -/
noncomputable def tentLayerStep : ReLULayer 2 2 where
  W :=
    { toFun := fun v _ => 2 * v 0 - 4 * v 1
      map_add' := fun _ _ => by funext _; simp only [Pi.add_apply]; ring
      map_smul' := fun _ _ => by funext _; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; ring }
  b := fun i => if i = 0 then 0 else -(1 : ℝ) / 2

/-- Linear output readout `ℝ² → ℝ`: `(u, v) ↦ 2u - 4v`. -/
def tentReadout (v : Fin 2 → ℝ) : ℝ :=
  2 * v 0 - 4 * v 1

/-- Explicit width-2 depth-`L` feedforward ReLU network (`2 L` hidden neurons total) realizing
`tent^[L]`. -/
noncomputable def tentReLUNet (L : ℕ) : ReLUNet tentWidth L :=
  fun ℓ => if ℓ.val = 0 then tentLayer0 else tentLayerStep

private theorem tentReadout_tentLayer0 (x : ℝ) :
    tentReadout (tentLayer0.apply (fun _ => x)) = tent x := by
  simp only [tentReadout, tentLayer0, ReLULayer.apply, ReLULayer.preact, tent, Pi.add_apply]
  change 2 * max 0 (x + 0) - 4 * max 0 (x + -(1 : ℝ) / 2) = 2 * max 0 x - 4 * max 0 (x - 1 / 2)
  ring_nf

private theorem tentReadout_tentLayerStep (v : Fin 2 → ℝ) :
    tentReadout (tentLayerStep.apply v) = tent (tentReadout v) := by
  simp only [tentReadout, tentLayerStep, ReLULayer.apply, ReLULayer.preact, tent, Pi.add_apply]
  change 2 * max 0 ((2 * v 0 - 4 * v 1) + 0) - 4 * max 0 ((2 * v 0 - 4 * v 1) + -(1 : ℝ) / 2) =
    2 * max 0 (2 * v 0 - 4 * v 1) - 4 * max 0 ((2 * v 0 - 4 * v 1) - 1 / 2)
  ring_nf

/-- **Exact Depth-`L` Width-2 `ReLUNet` Realization of `tent^[L]`:**
For every `L ≥ 1` and every `x : ℝ`, reading out the `L`-th hidden layer of `tentReLUNet L`
on input `fun _ => x` yields `(tent^[L]) x` identically! -/
theorem tentReLUNet_eval_eq_tent_iter (L : ℕ) (hL : 1 ≤ L) (x : ℝ) :
    tentReadout ((tentReLUNet L).hidden L le_rfl (fun _ => x)) = (tent^[L]) x := by
  have hprefix : ∀ (k : ℕ), 1 ≤ k → ∀ (hkL : k ≤ L),
      tentReadout ((tentReLUNet L).hidden k hkL (fun _ => x)) = (tent^[k]) x := by
    intro k; induction k with
    | zero => intro hk1; omega
    | succ k ih =>
      intro _ hkL
      cases k with
      | zero => exact tentReadout_tentLayer0 x
      | succ k =>
        change tentReadout (tentLayerStep.apply ((tentReLUNet L).hidden (k + 1) (Nat.le_of_lt hkL) (fun _ => x))) = _
        rw [tentReadout_tentLayerStep, ih (by omega) (Nat.le_of_lt hkL),
          ← Function.iterate_succ_apply' tent (k + 1) x]
  exact hprefix L hL le_rfl

/-- Binary decision classifier induced by `tent^[L] x - 1/2 > 0`. -/
noncomputable def tentClassifier (L : ℕ) (x : ℝ) : Bool :=
  decide (0 < (tent^[L]) x - (1 : ℝ) / 2)

/-- The `j`-th odd dyadic peak `(2 j + 1) / 2^L` (`j : Fin (2^(L - 1))`). -/
noncomputable def tentPeak (L : ℕ) (j : Fin (2 ^ (L - 1))) : ℝ :=
  ((2 * j.val + 1 : ℕ) : ℝ) / (2 : ℝ) ^ L

/-- **Certified `2^(L - 1)` Disconnected Positive Islands (`DecisionTopologyNerve` × `CertifiedCoverNerve`):**
For every depth `L ≥ 1`:
1. Every odd peak `tentPeak L j` lies in `DecisionCell (tentClassifier L) true`;
2. Every odd peak carries an explicitly certified constant-`true` closed metric ball of radius
   `1 / (4 * 2^L)` inside `DecisionCell (tentClassifier L) true` (via `CertifiedCoverNerve`);
3. Any two distinct peaks `j₁ ≠ j₂` are strictly disconnected (`¬ CellJoined`, via
   `DecisionTopologyNerve.separation_wall_disconnection` across the intermediate even valley)! -/
theorem tentClassifier_disconnected_islands {L : ℕ} (hL : 1 ≤ L) :
    (∀ j : Fin (2 ^ (L - 1)), tentPeak L j ∈ DecisionCell (tentClassifier L) true) ∧
    (∀ j : Fin (2 ^ (L - 1)),
      Metric.closedBall (tentPeak L j) (1 / (4 * (2 : ℝ) ^ L)) ⊆
        DecisionCell (tentClassifier L) true) ∧
    (∀ j₁ j₂ : Fin (2 ^ (L - 1)), j₁ ≠ j₂ →
      ¬ CellJoined (tentClassifier L) true (tentPeak L j₁) (tentPeak L j₂)) := by
  have hpow2 : 2 ^ L = 2 * 2 ^ (L - 1) := by conv_lhs => rw [← Nat.sub_add_cancel hL, pow_succ']
  have hpow_pos : (0 : ℝ) < (2 : ℝ) ^ L := by positivity
  have hpeak_val : ∀ j : Fin (2 ^ (L - 1)), (tent^[L]) (tentPeak L j) = 1 := fun j => by
    have hdy := tent_iter_dyadic L (2 * j.val + 1) (by omega)
    have hodd : (2 * j.val + 1) % 2 ≠ 0 := by omega
    simp only [hodd, ↓reduceIte] at hdy; exact hdy
  have hsep_lt : ∀ a b : Fin (2 ^ (L - 1)), a.val < b.val →
      ¬ CellJoined (tentClassifier L) true (tentPeak L a) (tentPeak L b) := fun a b hab => by
    let v : ℝ := ((2 * a.val + 2 : ℕ) : ℝ) / (2 : ℝ) ^ L
    have hv_val : (tent^[L]) v = 0 := by
      have hdy := tent_iter_dyadic L (2 * a.val + 2) (by omega)
      have hev : (2 * a.val + 2) % 2 = 0 := by omega
      simp only [hev, ↓reduceIte] at hdy; exact hdy
    refine separation_wall_disconnection (tentClassifier L) true id continuous_id v
      (by dsimp only [id, tentPeak, v]; rw [div_lt_div_iff_of_pos_right hpow_pos]; exact_mod_cast (by omega : 2 * a.val + 1 < 2 * a.val + 2))
      (by dsimp only [id, tentPeak, v]; rw [div_lt_div_iff_of_pos_right hpow_pos]; exact_mod_cast (by omega : 2 * a.val + 2 < 2 * b.val + 1))
      fun x hx => by
        subst hx; simp only [tentClassifier, hv_val, ne_eq, decide_eq_true_eq, not_lt]; norm_num
  refine ⟨fun j => by simp only [DecisionCell, Set.mem_setOf_eq, tentClassifier, hpeak_val j, decide_eq_true_eq]; norm_num,
    fun j => lipschitz_margin_ball_const_decision hpow_pos.le
      (fun x y => by rw [Real.norm_eq_abs, sub_sub_sub_cancel_right]; exact tent_iter_lipschitz L x y)
      (fun _ hx => by simp only [tentClassifier, decide_eq_true_eq]; exact hx)
      (by rw [hpeak_val j, show (2 : ℝ) ^ L * (1 / (4 * (2 : ℝ) ^ L)) = (1 : ℝ) / 4 by field_simp [hpow_pos.ne']]; norm_num),
    fun j₁ j₂ hne => by
      rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hlt
      · exact hsep_lt j₁ j₂ hlt
      · exact fun hj => hsep_lt j₂ j₁ hlt hj.symm⟩

/-- **Telgarsky Exponential Depth Separation Theorem (`telgarsky_exponential_depth_separation`):**
While `tentReLUNet L` realizes `tent^[L]` with width `2` and depth `L` (`2 L` hidden neurons),
ANY 1-hidden-layer ReLU MLP `relu1DSkip c u a w b` (even with an arbitrary linear skip `u * x`!)
matching the strict signs of `tent^[L] x - 1/2` on the `2^L + 1` dyadic nodes `k / 2^L` requires
at least **`2^L - 1`** hidden neurons! -/
theorem telgarsky_exponential_depth_separation {L m : ℕ} (c u : ℝ) (a w b : Fin m → ℝ)
    (hmatch : ∀ k : Fin (2 ^ L + 1),
      if k.val % 2 = 0 then relu1DSkip c u a w b ((k.val : ℝ) / (2 : ℝ) ^ L) < 0
      else 0 < relu1DSkip c u a w b ((k.val : ℝ) / (2 : ℝ) ^ L)) :
    2 ^ L - 1 ≤ m := by
  let t : Fin (2 ^ L + 1) → ℝ := fun k => (k.val : ℝ) / (2 : ℝ) ^ L
  have ht : StrictMono t := fun _ _ hlt => by
    dsimp only [t]; rw [div_lt_div_iff_of_pos_right (by positivity)]; exact_mod_cast hlt
  have halt : ∀ k : Fin (2 ^ L),
      relu1DSkip c u a w b (t k.castSucc) * relu1DSkip c u a w b (t k.succ) < 0 := fun k => by
    have h1 := hmatch k.castSucc; have h2 := hmatch k.succ
    by_cases hev : k.val % 2 = 0
    · have hodd : (k.val + 1) % 2 ≠ 0 := by omega
      simp only [Fin.val_castSucc, hev, ↓reduceIte] at h1
      simp only [Fin.val_succ, hodd, ↓reduceIte] at h2
      exact mul_neg_of_neg_of_pos h1 h2
    · have hev2 : (k.val + 1) % 2 = 0 := by omega
      simp only [Fin.val_castSucc, hev, ↓reduceIte] at h1
      simp only [Fin.val_succ, hev2, ↓reduceIte] at h2
      exact mul_neg_of_pos_of_neg h1 h2
  have hbound := alternating_islands_relu_width_lower_bound c u a w b t ht halt
  omega

end TelgarskySeparation

end AtlasWhitebox.RDT.RDTRealizabilityHierarchy
