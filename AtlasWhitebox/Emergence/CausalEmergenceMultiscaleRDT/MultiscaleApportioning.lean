import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.CE2Primitives

/-!
# Causal Emergence 2.0 Multiscale RDT: Multiscale Apportioning, `EC` & Dual Lumpable Mechanisms

Incremental causal emergence gains `deltaCP`, emergent complexity `emergentComplexity`,
exact telescoping conservation `CP(S₀) + ∑ ΔCP_r = CP(S_k)`, sharp `0 ≤ EC ≤ log (k + 1)`
bounds, dual lumpable emergence mechanisms (degeneracy collapse vs. intra-block noise
absorption), and the explicit 3-scale lumpable positive-`EC` witness `Fin 8 → Fin 4 → Bool`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient

section MultiscaleApportioning

/-- Incremental causal emergence gain `ΔCP_r = CP(S_{r+1}) - CP(S_r)` along a scale path. -/
def deltaCP {k : ℕ} (cp : Fin (k + 1) → ℝ) (r : Fin k) : ℝ :=
  cp r.succ - cp r.castSucc

/-- Hoel CE 2.0 Emergent Complexity `EC(w) = H(w)` of the normalized multiscale apportionment
distribution `w : Fin (k + 1) → ℝ` (`IsProbDist w`). -/
noncomputable def emergentComplexity (k : ℕ) (w : Fin (k + 1) → ℝ) : ℝ :=
  shannonEnt w

/-- **Exact Multiscale Telescoping Conservation Law (`multiscale_cp_telescoping_conservation`):**
Along ANY scale hierarchy `S₀ → S₁ → ... → S_k`,
`CP(S₀) + ∑_{r < k} ΔCP_r = CP(S_k)`! -/
theorem multiscale_cp_telescoping_conservation {k : ℕ} (cp : Fin (k + 1) → ℝ) :
    cp 0 + ∑ r : Fin k, deltaCP cp r = cp (Fin.last k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    have hprev := ih (fun i : Fin (k + 1) => cp i.castSucc)
    change cp (0 : Fin (k + 1)).castSucc +
        ((∑ r : Fin k, deltaCP (fun i : Fin (k + 1) => cp i.castSucc) r) +
          (cp (Fin.last (k + 1)) - cp (Fin.last k).castSucc)) = cp (Fin.last (k + 1))
    linarith

/-- **Sharp Emergent Complexity Bounds (`0 ≤ EC(w) ≤ log (k + 1)`):** -/
theorem emergentComplexity_bounds {k : ℕ} {w : Fin (k + 1) → ℝ} (hw : IsProbDist w) :
    0 ≤ emergentComplexity k w ∧ emergentComplexity k w ≤ Real.log ((k + 1 : ℕ) : ℝ) := by
  unfold emergentComplexity
  have hle := shannonEnt_le_log_card hw (by simp)
  rw [Fintype.card_fin] at hle
  exact ⟨shannonEnt_nonneg hw, hle⟩

/-- Single-scale concentration (`w = δ_{i₀}`) achieves exact zero emergent complexity `EC = 0`. -/
theorem emergentComplexity_single_scale_zero {k : ℕ} (i₀ : Fin (k + 1)) :
    emergentComplexity k (fun i => if i = i₀ then (1 : ℝ) else 0) = 0 :=
  shannonEnt_dirac i₀

/-- Uniform multiscale apportionment (`w_r = 1 / (k + 1)`) achieves exact maximal `EC = log (k + 1)`. -/
theorem emergentComplexity_uniform_eq_log (k : ℕ) :
    emergentComplexity k (fun _ => (1 : ℝ) / ((k + 1 : ℕ) : ℝ)) = Real.log ((k + 1 : ℕ) : ℝ) := by
  unfold emergentComplexity
  simpa only [Fintype.card_fin] using shannonEnt_uniform (X := Fin (k + 1)) (by simp)

private lemma shannonEnt_two_half {X : Type*} [Fintype X] [DecidableEq X] (a b : X) (hab : a ≠ b)
    (p : X → ℝ) (ha : p a = (1 : ℝ) / 2) (hb : p b = (1 : ℝ) / 2)
    (h0 : ∀ x, x ≠ a → x ≠ b → p x = 0) :
    shannonEnt p = Real.log 2 := by
  unfold shannonEnt
  have hsum : ∑ x : X, p x * Real.log (p x) =
      p a * Real.log (p a) + p b * Real.log (p b) := by
    rw [← Finset.sum_subset (Finset.subset_univ {a, b})]
    · rw [Finset.sum_pair hab]
    · intro x _ hx
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hx
      rw [h0 x hx.1 hx.2, zero_mul]
  rw [hsum, ha, hb, one_div, Real.log_inv]
  ring

private lemma determinism_eq_one_of_dirac {X : Type*} [Fintype X] [DecidableEq X]
    (T : X → X → ℝ) (f : X → X) (hrow : ∀ x, T x = fun y => if y = f x then 1 else 0) :
    determinism T = 1 := by
  have hmre : meanRowEnt T = 0 := by
    unfold meanRowEnt
    rw [Finset.sum_eq_zero fun x _ => by rw [hrow x]; exact shannonEnt_dirac (f x), mul_zero]
  unfold determinism; rw [hmre, zero_div, sub_zero]

private lemma isStochasticChannel_bool_id :
    IsStochasticChannel (fun (a b : Bool) => if b = a then (1 : ℝ) else 0) := fun a =>
  ⟨fun b => by cases a <;> cases b <;> norm_num, by cases a <;> simp⟩

/-- **Dual Lumpable Emergence Mechanism A — Degeneracy Collapse (`Deg ↓`, `Det = 1` fixed, `CMD = 0`):**
Explicit 4-state deterministic chain (`0,1 ↦ 0`; `2,3 ↦ 2`) coarse-grained by `π(0)=π(1)=false`,
`π(2)=π(3)=true`:
- Strictly dynamically lumpable (`IsProbLumpable`, zero `CMD` loss);
- Micro (`Fin 4`): `Det = 1`, `Deg = 1/2`, `CP = 1/2`;
- Macro (`Bool`): `Det = 1`, `Deg = 0`, `CP = 1`;
- Exact strictly positive emergence **`ΔCP = +1/2 > 0`** driven 100% by degeneracy collapse! -/
theorem lumpable_emergence_via_degeneracy_collapse :
    let T_micro : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x.val < 2 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let T_macro : Bool → Bool → ℝ := fun a b => if b = a then 1 else 0
    IsStochasticChannel T_micro ∧
    IsStochasticChannel T_macro ∧
    IsProbLumpable π (channelComp T_micro (detGarbling π)) ∧
    (∀ x b, channelComp T_micro (detGarbling π) x b = T_macro (π x) b) ∧
    determinism T_micro = 1 ∧
    degeneracy T_micro = (1 : ℝ) / 2 ∧
    causalPrimitives T_micro = (1 : ℝ) / 2 ∧
    determinism T_macro = 1 ∧
    degeneracy T_macro = 0 ∧
    causalPrimitives T_macro = 1 ∧
    causalPrimitives T_macro - causalPrimitives T_micro = (1 : ℝ) / 2 := by
  intro T_micro π T_macro
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
  have hTm : IsStochasticChannel T_micro := fun x =>
    ⟨fun y => by dsimp only [T_micro]; split_ifs <;> norm_num, by fin_cases x <;> simp [T_micro]⟩
  have hfac : ∀ x b, channelComp T_micro (detGarbling π) x b = T_macro (π x) b := fun x b => by
    unfold channelComp detGarbling
    fin_cases x <;> cases b <;> simp [T_micro, T_macro, π, Fin.sum_univ_four]
  have hlump : IsProbLumpable π (channelComp T_micro (detGarbling π)) :=
    (lumpable_iff_continuation_factors π _).mpr ⟨T_macro, hfac⟩
  have hdet_m : determinism T_micro = 1 :=
    determinism_eq_one_of_dirac T_micro (fun x => if x.val < 2 then 0 else 2) fun x => by
      funext y; dsimp only [T_micro]; split_ifs <;> rfl
  have hdeg_m : degeneracy T_micro = (1 : ℝ) / 2 := by
    have hme_ent : shannonEnt (meanEffect T_micro) = Real.log 2 :=
      shannonEnt_two_half (0 : Fin 4) (2 : Fin 4) (by decide) (meanEffect T_micro)
        (by unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]; norm_num)
        (by unfold meanEffect; rw [Fin.sum_univ_four]; simp [T_micro]; norm_num)
        (fun x hx0 hx2 => by fin_cases x <;> simp_all [meanEffect, T_micro])
    unfold degeneracy
    rw [hme_ent, Fintype.card_fin, show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4]
    field_simp [hlog2_pos.ne']; ring
  have hcp_m : causalPrimitives T_micro = (1 : ℝ) / 2 := by unfold causalPrimitives; linarith
  have hM := causalPrimitives_eq_one_of_perm (Equiv.refl Bool) (by simp)
  have hcp_M : causalPrimitives T_macro = 1 := hM.2.2
  exact ⟨hTm, isStochasticChannel_bool_id, hlump, hfac, hdet_m, hdeg_m, hcp_m,
    hM.1, hM.2.1, hcp_M, by linarith⟩

/-- **Dual Lumpable Emergence Mechanism B — Intra-Block Noise Absorption (`Det ↑`, `Deg = 0` fixed, `CMD = 0`):**
Explicit 4-state noisy block-uniform chain (`0,1 ↦ unif{0,1}`; `2,3 ↦ unif{2,3}`) coarse-grained by
`π(0)=π(1)=false`, `π(2)=π(3)=true`:
- Strictly dynamically lumpable (`IsProbLumpable`, zero `CMD` loss);
- Micro (`Fin 4`): `Det = 1/2`, `Deg = 0`, `CP = 1/2`;
- Macro (`Bool`): `Det = 1`, `Deg = 0`, `CP = 1`;
- Exact strictly positive emergence **`ΔCP = +1/2 > 0`** driven 100% by intra-block noise absorption! -/
theorem lumpable_emergence_via_noise_absorption :
    let T_micro : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x.val < 2 then (if y.val < 2 then (1 : ℝ) / 2 else 0)
      else (if 2 ≤ y.val then (1 : ℝ) / 2 else 0)
    let π : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let T_macro : Bool → Bool → ℝ := fun a b => if b = a then 1 else 0
    IsStochasticChannel T_micro ∧
    IsStochasticChannel T_macro ∧
    IsProbLumpable π (channelComp T_micro (detGarbling π)) ∧
    (∀ x b, channelComp T_micro (detGarbling π) x b = T_macro (π x) b) ∧
    determinism T_micro = (1 : ℝ) / 2 ∧
    degeneracy T_micro = 0 ∧
    causalPrimitives T_micro = (1 : ℝ) / 2 ∧
    determinism T_macro = 1 ∧
    degeneracy T_macro = 0 ∧
    causalPrimitives T_macro = 1 ∧
    causalPrimitives T_macro - causalPrimitives T_micro = (1 : ℝ) / 2 := by
  intro T_micro π T_macro
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
  have hTm : IsStochasticChannel T_micro := fun x =>
    ⟨fun y => by fin_cases x <;> fin_cases y <;> norm_num [T_micro],
     by fin_cases x <;> (simp [T_micro, Fin.sum_univ_four]; norm_num)⟩
  have hfac : ∀ x b, channelComp T_micro (detGarbling π) x b = T_macro (π x) b := fun x b => by
    unfold channelComp detGarbling
    fin_cases x <;> cases b <;> (simp [T_micro, T_macro, π, Fin.sum_univ_four]; try norm_num)
  have hlump : IsProbLumpable π (channelComp T_micro (detGarbling π)) :=
    (lumpable_iff_continuation_factors π _).mpr ⟨T_macro, hfac⟩
  have hdet_m : determinism T_micro = (1 : ℝ) / 2 := by
    have hrow : ∀ x : Fin 4, shannonEnt (T_micro x) = Real.log 2 := fun x => by
      fin_cases x <;> (
        unfold shannonEnt; rw [Fin.sum_univ_four]; simp only [T_micro]
        norm_num; rw [one_div, Real.log_inv]; ring)
    have hmre : meanRowEnt T_micro = Real.log 2 := by
      unfold meanRowEnt
      rw [Finset.sum_congr rfl (fun x _ => hrow x), Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]; norm_num; ring
    unfold determinism
    rw [hmre, Fintype.card_fin, show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4]
    field_simp [hlog2_pos.ne']; ring
  have hdeg_m : degeneracy T_micro = 0 := by
    have hme : meanEffect T_micro = fun _ : Fin 4 => (1 : ℝ) / (Fintype.card (Fin 4) : ℝ) :=
      funext fun y => by unfold meanEffect; fin_cases y <;> (simp [T_micro, Fin.sum_univ_four]; norm_num)
    unfold degeneracy
    rw [hme, shannonEnt_uniform (by simp), Fintype.card_fin,
      show ((4 : ℕ) : ℝ) = 4 by norm_num, hlog4, div_self (by positivity), sub_self]
  have hcp_m : causalPrimitives T_micro = (1 : ℝ) / 2 := by unfold causalPrimitives; linarith
  have hM := causalPrimitives_eq_one_of_perm (Equiv.refl Bool) (by simp)
  have hcp_M : causalPrimitives T_macro = 1 := hM.2.2
  exact ⟨hTm, isStochasticChannel_bool_id, hlump, hfac, hdet_m, hdeg_m, hcp_m,
    hM.1, hM.2.1, hcp_M, by linarith⟩

/-- **Explicit 3-Scale Lumpable Positive Emergent Complexity Witness (`Fin 8 → Fin 4 → Bool`):**
Constructs the concrete 3-scale dynamically lumpable Markov hierarchy `T_8 →_{π₁} T_4 →_{π₂} T_2`
with:
1. Valid stochastic channels `T_8`, `T_4`, `T_2`;
2. Exact zero-`CMD` lumpable factorizations `channelComp T_8 (detGarbling π₁) x y = T_4 (π₁ x) y`
   and `channelComp T_4 (detGarbling π₂) x b = T_2 (π₂ x) b`;
3. Computed causal primitives `CP(T_8) = 1/3`, `CP(T_4) = 1/2`, `CP(T_2) = 1`;
4. Strictly positive multiscale apportionment `w = (1/3, 1/6, 1/2)`, exact telescoping conservation
   `1/3 + 1/6 + 1/2 = 1`, and strictly positive Emergent Complexity `0 < EC(w) ≤ log 3`! -/
theorem three_scale_positive_emergent_complexity_witness :
    let T_8 : Fin 8 → Fin 8 → ℝ := fun x y =>
      if x.val < 4 then (if y = 0 then 1 else 0) else (if y = 4 then 1 else 0)
    let π₁ : Fin 8 → Fin 4 := fun x => ⟨x.val / 2, by omega⟩
    let T_4 : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x.val < 2 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π₂ : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    let T_2 : Bool → Bool → ℝ := fun a b => if b = a then 1 else 0
    let cp : Fin 3 → ℝ := ![causalPrimitives T_8, causalPrimitives T_4, causalPrimitives T_2]
    let w : Fin 3 → ℝ := ![cp 0, deltaCP cp 0, deltaCP cp 1]
    IsStochasticChannel T_8 ∧
    IsStochasticChannel T_4 ∧
    IsStochasticChannel T_2 ∧
    IsProbLumpable π₁ (channelComp T_8 (detGarbling π₁)) ∧
    (∀ x y, channelComp T_8 (detGarbling π₁) x y = T_4 (π₁ x) y) ∧
    IsProbLumpable π₂ (channelComp T_4 (detGarbling π₂)) ∧
    (∀ x b, channelComp T_4 (detGarbling π₂) x b = T_2 (π₂ x) b) ∧
    causalPrimitives T_8 = (1 : ℝ) / 3 ∧
    causalPrimitives T_4 = (1 : ℝ) / 2 ∧
    causalPrimitives T_2 = 1 ∧
    IsProbDist w ∧
    (∀ i : Fin 3, 0 < w i) ∧
    cp 0 + ∑ r : Fin 2, deltaCP cp r = 1 ∧
    0 < emergentComplexity 2 w ∧
    emergentComplexity 2 w ≤ Real.log 3 := by
  intro T_8 π₁ T_4 π₂ T_2 cp w
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog8 : Real.log (8 : ℝ) = 3 * Real.log 2 := by
    rw [show (8 : ℝ) = 2 ^ (3 : ℕ) by norm_num, Real.log_pow]; norm_num
  have h42 := lumpable_emergence_via_degeneracy_collapse
  have hT8 : IsStochasticChannel T_8 := fun x =>
    ⟨fun y => by dsimp only [T_8]; split_ifs <;> norm_num, by fin_cases x <;> simp [T_8]⟩
  have hfac1 : ∀ x y, channelComp T_8 (detGarbling π₁) x y = T_4 (π₁ x) y := fun x y => by
    unfold channelComp detGarbling
    fin_cases x <;> fin_cases y <;> simp [T_8, T_4, π₁, Fin.sum_univ_eight]
  have hlump1 : IsProbLumpable π₁ (channelComp T_8 (detGarbling π₁)) :=
    (lumpable_iff_continuation_factors π₁ _).mpr ⟨T_4, hfac1⟩
  have hdet8 : determinism T_8 = 1 :=
    determinism_eq_one_of_dirac T_8 (fun x => if x.val < 4 then 0 else 4) fun x => by
      funext y; dsimp only [T_8]; split_ifs <;> rfl
  have hdeg8 : degeneracy T_8 = (2 : ℝ) / 3 := by
    have hme_ent : shannonEnt (meanEffect T_8) = Real.log 2 :=
      shannonEnt_two_half (0 : Fin 8) (4 : Fin 8) (by decide) (meanEffect T_8)
        (by unfold meanEffect; rw [Fin.sum_univ_eight]; simp [T_8]; norm_num)
        (by unfold meanEffect; rw [Fin.sum_univ_eight]; simp [T_8]; norm_num)
        (fun x hx0 hx4 => by fin_cases x <;> simp_all [meanEffect, T_8])
    unfold degeneracy
    rw [hme_ent, Fintype.card_fin, show ((8 : ℕ) : ℝ) = 8 by norm_num, hlog8]
    field_simp [hlog2_pos.ne']; ring
  have hcp8 : causalPrimitives T_8 = (1 : ℝ) / 3 := by unfold causalPrimitives; linarith
  have hcp4 : causalPrimitives T_4 = (1 : ℝ) / 2 := h42.2.2.2.2.2.2.1
  have hcp2 : causalPrimitives T_2 = 1 := h42.2.2.2.2.2.2.2.2.2.1
  have hw0 : w 0 = 1 / 3 := by simp [w, cp, hcp8]
  have hw1 : w 1 = 1 / 6 := by simp [w, deltaCP, cp, hcp8, hcp4]; norm_num
  have hw2 : w 2 = 1 / 2 := by simp [w, deltaCP, cp, hcp4, hcp2]; norm_num
  have hpos : ∀ i : Fin 3, 0 < w i := fun i => by
    fin_cases i
    · change 0 < w 0; rw [hw0]; norm_num
    · change 0 < w 1; rw [hw1]; norm_num
    · change 0 < w 2; rw [hw2]; norm_num
  have hprob : IsProbDist w :=
    ⟨fun i => (hpos i).le, by rw [Fin.sum_univ_three, hw0, hw1, hw2]; norm_num⟩
  have htel : cp 0 + ∑ r : Fin 2, deltaCP cp r = 1 := by
    rw [multiscale_cp_telescoping_conservation cp]; simpa [cp] using hcp2
  have hEC_pos : 0 < emergentComplexity 2 w := by
    unfold emergentComplexity shannonEnt
    rw [Fin.sum_univ_three, hw0, hw1, hw2]
    have hl1 : Real.log ((1 : ℝ) / 3) < 0 := Real.log_neg (by norm_num) (by norm_num)
    have hl2 : Real.log ((1 : ℝ) / 6) < 0 := Real.log_neg (by norm_num) (by norm_num)
    have hl3 : Real.log ((1 : ℝ) / 2) < 0 := Real.log_neg (by norm_num) (by norm_num)
    nlinarith
  exact ⟨hT8, h42.1, h42.2.1, hlump1, hfac1, h42.2.2.1, h42.2.2.2.1,
    hcp8, hcp4, hcp2, hprob, hpos, htel, hEC_pos, by simpa using (emergentComplexity_bounds hprob).2⟩

end MultiscaleApportioning

end AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
