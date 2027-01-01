import Mathlib
import FormalMathematics.RDT.BooleanThresholdDegreeAndFourierWall
import AtlasWhitebox.Superposition.DiscretePoissonAndCLWEExtractionWall

/-!
# The "No Free Trojan" Pincer: Bonami–Beckner Walsh Noise Decay vs. Low-Degree White-Box Visibility

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing an unconditional mathematical tradeoff between
**white-box low-degree moment/tensor visibility** and **robustness to input/activation noise**
for arbitrary Boolean triggers and cryptographic (`cLWE` / linear-code coset) backdoors:

1. **Spectral Walsh Noise Operator (`walshNoiseOp`, `TP1`, `TP2`):**
   - Defines `(T_ρ f)(x) = 2^{-n} ∑_S ρ^{|S|} f̂(S) χ_S(x)` on `BoolCube n` (`ρ = 1 - 2η` for
     coordinate bit-flip noise rate `η ∈ [0, 1/2]`).
   - `walshNoiseOp_walshChar` (`TP1`): every Walsh character is an exact eigenfunction
     `T_ρ (χ_S) = ρ^{|S|} χ_S`; in particular `T_ρ 1 = 1` and `∑_x (T_ρ f)(x) = ∑_x f(x)`
     (`walshNoiseOp_sum_preserved`).
   - `walshNoiseOp_parseval_energy` (`TP2`): exact smoothed Parseval identity
     `2^n ∑_x (T_ρ f(x))² = ∑_S ρ^{2|S|} f̂(S)²`, and centralized variance identity
     `walshNoiseOp_centered_energy`.
2. **The "No Free Trojan" Variance Pincer (`no_free_trojan_variance_pincer`, `TP3`):**
   - Let `degreeVisibility d f := ∑_{1 ≤ |S| ≤ d} f̂(S)²` be the Fourier energy visible to
     degree-`≤ d` polynomial/tensor white-box auditors, and `centeredWalshEnergy f := ∑_{|S| ≥ 1} f̂(S)²`.
   - For EVERY `f : BoolCube n → ℝ`, EVERY `d : ℕ`, and EVERY `ρ ∈ [0, 1]`:
     `centeredWalshEnergy (T_ρ f) ≤ degreeVisibility d f + ρ^{2(d+1)} * highDegreeEnergy d f`
     (and `≤ degreeVisibility d f + ρ^{2(d+1)} * centeredWalshEnergy f`).
3. **Exponential Noise Collapse of Cryptographically Stealthed (`cLWE`) Triggers (`TP4`):**
   - `stealthed_trigger_exponential_collapse`: if `f` has zero low-degree Fourier correlation
     (`∀ S, 1 ≤ |S| ≤ d → f̂(S) = 0`), then `centeredWalshEnergy (T_ρ f) ≤ ρ^{2(d+1)} * centeredWalshEnergy f`.
   - `clwe_coset_indicator_exponential_noise_collapse`: bridges directly to
     `DiscretePoissonAndCLWEExtractionWall.clwe_dual_distance_erases_low_degree_moments` — for ANY
     additive code `C ≤ (Fin n → ZMod 2)` whose dual code `C⊥` has minimum Hamming weight `> d`,
     the shifted coset indicator `1_{s + C}` has **zero** degree-`≤ d` visibility AND its
     `T_ρ`-smoothed centralized `L²` energy collapses by at least `ρ^{2(d+1)}`!

Literature: Bonami (*Ann. Inst. Fourier* 1970); Beckner (*Ann. of Math.* 1975); O'Donnell
(*Analysis of Boolean Functions*, Cambridge 2014); Goldwasser, Kim, Vaikuntanathan & Zamir
(*FOCS* 2022, "Planting Undetectable Backdoors in Machine Learning Models").
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.BonamiBecknerNoiseAndTrojanPincer

open scoped BigOperators
open Finset
open FormalMathematics.RDT.BooleanHadamardDiscrepancyAndMarginWalls
open FormalMathematics.RDT.BooleanThresholdDegreeAndFourierWall
open AtlasWhitebox.Superposition.DiscretePoissonAndCLWEExtractionWall

/-! ## Section 1: Walsh–Fourier Coefficients & Noise Operator `T_ρ` (`TP1`, `TP2`) -/

section WalshNoiseOperator

/-- Unnormalized Walsh–Fourier transform `f̂(S) = ∑_{y ∈ {0,1}^n} f(y) χ_S(y)`. -/
def walshCoeff {n : ℕ} (f : BoolCube n → ℝ) (S : Finset (Fin n)) : ℝ :=
  ∑ y : BoolCube n, f y * walshChar S y

/-- Boolean noise / smoothing operator `T_ρ` (`ρ = 1 - 2η`) in the Walsh–Fourier basis:
`(T_ρ f)(x) = 2^{-n} ∑_{S ⊆ [n]} ρ^{|S|} f̂(S) χ_S(x)`. -/
noncomputable def walshNoiseOp {n : ℕ} (ρ : ℝ) (f : BoolCube n → ℝ) (x : BoolCube n) : ℝ :=
  ((1 : ℝ) / (2 : ℝ) ^ n) * ∑ S : Finset (Fin n), ρ ^ S.card * walshCoeff f S * walshChar S x

/-- Walsh–Fourier transform of `(T_ρ f)` scales mode `S` exactly by `ρ^{|S|}`. -/
theorem walshCoeff_walshNoiseOp {n : ℕ} (ρ : ℝ) (f : BoolCube n → ℝ) (T : Finset (Fin n)) :
    walshCoeff (walshNoiseOp ρ f) T = ρ ^ T.card * walshCoeff f T := by
  unfold walshCoeff walshNoiseOp
  have h2n_ne : ((2 : ℝ) ^ n) ≠ 0 := pow_ne_zero n two_ne_zero
  calc (∑ y : BoolCube n, (((1 : ℝ) / (2 : ℝ) ^ n) *
          ∑ S : Finset (Fin n), ρ ^ S.card * (∑ z : BoolCube n, f z * walshChar S z) * walshChar S y) *
          walshChar T y)
      = ((1 : ℝ) / (2 : ℝ) ^ n) * ∑ S : Finset (Fin n),
          (ρ ^ S.card * (∑ z : BoolCube n, f z * walshChar S z)) *
          (∑ y : BoolCube n, walshChar S y * walshChar T y) := by
            rw [Finset.mul_sum]
            have h1 : ∀ y : BoolCube n,
                (((1 : ℝ) / (2 : ℝ) ^ n) *
                  ∑ S : Finset (Fin n), ρ ^ S.card * (∑ z : BoolCube n, f z * walshChar S z) * walshChar S y) *
                  walshChar T y =
                ∑ S : Finset (Fin n), ((1 : ℝ) / (2 : ℝ) ^ n) *
                  ((ρ ^ S.card * (∑ z : BoolCube n, f z * walshChar S z)) *
                    (walshChar S y * walshChar T y)) := by
              intro y
              rw [Finset.mul_sum, Finset.sum_mul]
              refine Finset.sum_congr rfl fun S _ => ?_
              ring
            simp_rw [h1]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun S _ => ?_
            rw [← Finset.mul_sum, ← Finset.mul_sum]
    _ = ((1 : ℝ) / (2 : ℝ) ^ n) * ∑ S : Finset (Fin n),
          if S = T then (ρ ^ S.card * (∑ z : BoolCube n, f z * walshChar S z)) * (2 : ℝ) ^ n else 0 := by
            congr 1
            refine Finset.sum_congr rfl fun S _ => ?_
            rw [walshChar_orthogonality S T]
            split_ifs <;> ring
    _ = ρ ^ T.card * (∑ z : BoolCube n, f z * walshChar T z) := by
            rw [Finset.sum_ite_eq' Finset.univ T]
            simp only [Finset.mem_univ, ↓reduceIte]
            field_simp [h2n_ne]

/-- **Eigenfunction Law (`TP1`):** every Walsh character `χ_S` satisfies `T_ρ (χ_S) = ρ^{|S|} χ_S`. -/
theorem walshNoiseOp_walshChar {n : ℕ} (ρ : ℝ) (S : Finset (Fin n)) (x : BoolCube n) :
    walshNoiseOp ρ (walshChar S) x = ρ ^ S.card * walshChar S x := by
  unfold walshNoiseOp walshCoeff
  have h2n_ne : ((2 : ℝ) ^ n) ≠ 0 := pow_ne_zero n two_ne_zero
  have hsum : (∑ T : Finset (Fin n),
      ρ ^ T.card * (∑ y : BoolCube n, walshChar S y * walshChar T y) * walshChar T x) =
      ρ ^ S.card * (2 : ℝ) ^ n * walshChar S x := by
    have hcongr : (∑ T : Finset (Fin n),
        ρ ^ T.card * (∑ y : BoolCube n, walshChar S y * walshChar T y) * walshChar T x) =
        ∑ T : Finset (Fin n), if T = S then ρ ^ T.card * (2 : ℝ) ^ n * walshChar T x else 0 := by
      refine Finset.sum_congr rfl fun T _ => ?_
      rw [walshChar_orthogonality S T]
      by_cases hTS : T = S
      · subst hTS; simp
      · have hST : S ≠ T := Ne.symm hTS
        simp [hTS, hST]
    rw [hcongr, Finset.sum_ite_eq' Finset.univ S]
    simp
  rw [hsum]
  field_simp [h2n_ne]

/-- Zero-degree mean preservation: `∑_x (T_ρ f)(x) = ∑_x f(x)` for EVERY `ρ ∈ ℝ`. -/
theorem walshNoiseOp_sum_preserved {n : ℕ} (ρ : ℝ) (f : BoolCube n → ℝ) :
    (∑ x : BoolCube n, walshNoiseOp ρ f x) = ∑ x : BoolCube n, f x := by
  have h0 := walshCoeff_walshNoiseOp ρ f ∅
  unfold walshCoeff at h0
  simpa [walshChar_empty] using h0

/-- **Smoothed Parseval Energy Law (`TP2`):**
`2^n ∑_{x ∈ {0,1}^n} (T_ρ f(x))² = ∑_{S ⊆ [n]} ρ^{2|S|} f̂(S)²`. -/
theorem walshNoiseOp_parseval_energy {n : ℕ} (ρ : ℝ) (f : BoolCube n → ℝ) :
    (2 : ℝ) ^ n * (∑ x : BoolCube n, (walshNoiseOp ρ f x) ^ 2) =
      ∑ S : Finset (Fin n), ρ ^ (2 * S.card) * (walshCoeff f S) ^ 2 := by
  have h2n_ne : ((2 : ℝ) ^ n) ≠ 0 := pow_ne_zero n two_ne_zero
  have hexpand : ∀ x : BoolCube n,
      walshNoiseOp ρ f x =
        ∑ S : Finset (Fin n), (((1 : ℝ) / (2 : ℝ) ^ n) * ρ ^ S.card * walshCoeff f S) * walshChar S x := by
    intro x
    unfold walshNoiseOp
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun S _ => ?_
    ring
  simp_rw [hexpand]
  have hpars := walshChar_parseval (n := n)
    (fun S : Finset (Fin n) => ((1 : ℝ) / (2 : ℝ) ^ n) * ρ ^ S.card * walshCoeff f S)
  rw [hpars, ← mul_assoc, Finset.mul_sum]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [pow_mul]
  field_simp [h2n_ne]
  ring

end WalshNoiseOperator

/-! ## Section 2: The "No Free Trojan" Visibility-vs-Noise Pincer (`TP3`, `TP4`) -/

section NoFreeTrojanPincer

/-- Total non-DC Walsh energy `∑_{|S| ≥ 1} f̂(S)²` (= `4^n Var(f)`). -/
def centeredWalshEnergy {n : ℕ} (f : BoolCube n → ℝ) : ℝ :=
  ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card), (walshCoeff f S) ^ 2

/-- Low-degree (`1 ≤ |S| ≤ d`) Walsh energy `V_{≤ d}(f)` visible to degree-`≤ d` polynomial /
tensor-moment auditors. -/
def degreeVisibility {n : ℕ} (d : ℕ) (f : BoolCube n → ℝ) : ℝ :=
  ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d), (walshCoeff f S) ^ 2

/-- High-degree (`|S| > d`) Walsh energy invisible to degree-`≤ d` moments. -/
def highDegreeEnergy {n : ℕ} (d : ℕ) (f : BoolCube n → ℝ) : ℝ :=
  ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => d < S.card), (walshCoeff f S) ^ 2

/-- Exact energy conservation: `centeredWalshEnergy f = degreeVisibility d f + highDegreeEnergy d f`. -/
theorem centeredWalshEnergy_split {n : ℕ} (d : ℕ) (f : BoolCube n → ℝ) :
    centeredWalshEnergy f = degreeVisibility d f + highDegreeEnergy d f := by
  unfold centeredWalshEnergy degreeVisibility highDegreeEnergy
  have hunion :
      Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card) =
        Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d) ∪
        Finset.univ.filter (fun S : Finset (Fin n) => d < S.card) := by
    ext S
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_univ, true_and]
    omega
  have hdisj : Disjoint
      (Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d))
      (Finset.univ.filter (fun S : Finset (Fin n) => d < S.card)) := by
    rw [Finset.disjoint_left]
    intro S h1 h2
    have ha := (Finset.mem_filter.mp h1).2
    have hb := (Finset.mem_filter.mp h2).2
    omega
  rw [hunion, Finset.sum_union hdisj]

/-- Centralized energy of `T_ρ f` equals `∑_{|S| ≥ 1} ρ^{2|S|} f̂(S)²`. -/
theorem centeredWalshEnergy_walshNoiseOp {n : ℕ} (ρ : ℝ) (f : BoolCube n → ℝ) :
    centeredWalshEnergy (walshNoiseOp ρ f) =
      ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card),
        ρ ^ (2 * S.card) * (walshCoeff f S) ^ 2 := by
  unfold centeredWalshEnergy
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [walshCoeff_walshNoiseOp]
  ring

/-- **Weighted Spectral Pincer Inequality (`TP3` Core):**
for any nonnegative mode weights `w(S) ≥ 0` and `0 ≤ ρ ≤ 1`,
`∑_{|S| ≥ 1} ρ^{2|S|} w(S) ≤ ∑_{1 ≤ |S| ≤ d} w(S) + ρ^{2(d+1)} ∑_{|S| > d} w(S)`. -/
theorem spectral_variance_pincer_weights {n d : ℕ} (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (w : Finset (Fin n) → ℝ) (hw : ∀ S : Finset (Fin n), 0 ≤ w S) :
    (∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card), ρ ^ (2 * S.card) * w S) ≤
      (∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d), w S) +
      ρ ^ (2 * (d + 1)) * (∑ S ∈ Finset.univ.filter (fun S : Finset (Fin n) => d < S.card), w S) := by
  have hunion :
      Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card) =
        Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d) ∪
        Finset.univ.filter (fun S : Finset (Fin n) => d < S.card) := by
    ext S
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_univ, true_and]
    omega
  have hdisj : Disjoint
      (Finset.univ.filter (fun S : Finset (Fin n) => 1 ≤ S.card ∧ S.card ≤ d))
      (Finset.univ.filter (fun S : Finset (Fin n) => d < S.card)) := by
    rw [Finset.disjoint_left]
    intro S h1 h2
    have ha := (Finset.mem_filter.mp h1).2
    have hb := (Finset.mem_filter.mp h2).2
    omega
  rw [hunion, Finset.sum_union hdisj, Finset.mul_sum]
  refine add_le_add ?_ ?_
  · refine Finset.sum_le_sum fun S _ => ?_
    have hpow_le : ρ ^ (2 * S.card) ≤ 1 := pow_le_one₀ hρ0 hρ1
    nlinarith [hw S]
  · refine Finset.sum_le_sum fun S hS => ?_
    have hgt : d < S.card := (Finset.mem_filter.mp hS).2
    have hexp : 2 * (d + 1) ≤ 2 * S.card := by omega
    have hpow : ρ ^ (2 * S.card) ≤ ρ ^ (2 * (d + 1)) :=
      pow_le_pow_of_le_one hρ0 hρ1 hexp
    exact mul_le_mul_of_nonneg_right hpow (hw S)

/-- **The "No Free Trojan" Variance Pincer (`TP3`):**
Every Boolean function `f : BoolCube n → ℝ` is caught between low-degree white-box visibility
`degreeVisibility d f` and high-order noise attenuation `ρ^{2(d+1)}`:
`centeredWalshEnergy (T_ρ f) ≤ degreeVisibility d f + ρ^{2(d+1)} * highDegreeEnergy d f`. -/
theorem no_free_trojan_variance_pincer {n d : ℕ} (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (f : BoolCube n → ℝ) :
    centeredWalshEnergy (walshNoiseOp ρ f) ≤
      degreeVisibility d f + ρ ^ (2 * (d + 1)) * highDegreeEnergy d f := by
  rw [centeredWalshEnergy_walshNoiseOp]
  exact spectral_variance_pincer_weights ρ hρ0 hρ1 (fun S => (walshCoeff f S) ^ 2)
    (fun S => sq_nonneg _)

/-- **Stealthed Trigger Exponential Collapse (`TP4`):**
if a trigger `f` evades ALL degree-`≤ d` polynomial/moment checks (`∀ S, 1 ≤ |S| ≤ d → f̂(S) = 0`),
then `centeredWalshEnergy (T_ρ f) ≤ ρ^{2(d+1)} * centeredWalshEnergy f`. -/
theorem stealthed_trigger_exponential_collapse {n d : ℕ} (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (f : BoolCube n → ℝ)
    (hstealth : ∀ S : Finset (Fin n), 1 ≤ S.card → S.card ≤ d → walshCoeff f S = 0) :
    centeredWalshEnergy (walshNoiseOp ρ f) ≤
      ρ ^ (2 * (d + 1)) * centeredWalshEnergy f := by
  have hvis0 : degreeVisibility d f = 0 := by
    unfold degreeVisibility
    refine Finset.sum_eq_zero fun S hS => ?_
    have hm := (Finset.mem_filter.mp hS).2
    rw [hstealth S hm.1 hm.2]
    norm_num
  have hpincer := no_free_trojan_variance_pincer (d := d) ρ hρ0 hρ1 f
  have hsplit := centeredWalshEnergy_split d f
  rw [hvis0, zero_add] at hpincer hsplit
  rw [hsplit]
  exact hpincer

/-! ## Section 3: Bridge to `cLWE` / Dual-Distance Coset Backdoors -/

/-- Canonical bijection between `BoolCube n = (Fin n → Fin 2)` and `Fin n → ZMod 2`. -/
def boolCubeToZMod2 {n : ℕ} (x : BoolCube n) : Fin n → ZMod 2 :=
  fun i => ((x i).val : ZMod 2)

/-- Shifted coset indicator `1_{s + C} : BoolCube n → ℝ` of an additive subgroup `C ≤ (Fin n → ZMod 2)`. -/
def cosetIndicator {n : ℕ} (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    (s : Fin n → ZMod 2) (x : BoolCube n) : ℝ :=
  if boolCubeToZMod2 x - s ∈ C then 1 else 0

/-- **End-to-End `cLWE` / Dual-Distance Backdoor Exponential Noise Collapse:**
Let `C ≤ (Fin n → ZMod 2)` be any binary linear code whose dual code `codeAnnihilator C` has
minimum Hamming weight `> d` (so `1_{s + C}` is 100% indistinguishable from uniform on all
moments of degree `1 ≤ |S| ≤ d` by `clwe_dual_distance_erases_low_degree_moments`).
Then for EVERY shift `s` and EVERY noise correlation `ρ ∈ [0, 1]`, the coset indicator `1_{s + C}`
has `degreeVisibility d (cosetIndicator C s) = 0` AND its noise-smoothed variance collapses
exponentially:
`centeredWalshEnergy (walshNoiseOp ρ (cosetIndicator C s)) ≤ ρ^{2(d+1)} * centeredWalshEnergy (cosetIndicator C s)`. -/
theorem clwe_coset_indicator_exponential_noise_collapse {n d : ℕ}
    (C : AddSubgroup (Fin n → ZMod 2)) [DecidablePred (· ∈ C)]
    (hdist : ∀ u ∈ codeAnnihilator C, u ≠ 0 →
      d < (Finset.univ.filter (fun i : Fin n => u i ≠ 0)).card)
    (s : Fin n → ZMod 2) (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    degreeVisibility d (cosetIndicator C s) = 0 ∧
    centeredWalshEnergy (walshNoiseOp ρ (cosetIndicator C s)) ≤
      ρ ^ (2 * (d + 1)) * centeredWalshEnergy (cosetIndicator C s) := by
  let eCoord : Fin 2 ≃ ZMod 2 :=
    { toFun := fun b => (b.val : ZMod 2)
      invFun := fun z => ⟨z.val, z.val_lt⟩
      left_inv := fun b => by fin_cases b <;> rfl
      right_inv := fun z => by fin_cases z <;> rfl }
  let eVec : BoolCube n ≃ (Fin n → ZMod 2) := Equiv.piCongrRight fun _ => eCoord
  have hval_eq : ∀ b : Fin 2, ((eCoord b).val : ℕ) = b.val := fun b => by
    fin_cases b <;> rfl
  have hstealth : ∀ S : Finset (Fin n), 1 ≤ S.card → S.card ≤ d →
      walshCoeff (cosetIndicator C s) S = 0 := by
    intro S h1 hle
    unfold walshCoeff cosetIndicator walshChar
    have hbij :
        (∑ y : BoolCube n, (if boolCubeToZMod2 y - s ∈ C then (1 : ℝ) else 0) *
            ∏ i ∈ S, (-1 : ℝ) ^ (y i).val) =
        ∑ z : Fin n → ZMod 2, (if z - s ∈ C then (1 : ℝ) else 0) *
            ∏ i ∈ S, (-1 : ℝ) ^ (z i).val := by
      refine Fintype.sum_equiv eVec _ _ fun y => ?_
      have hbc : boolCubeToZMod2 y = eVec y := rfl
      have hprod : (∏ i ∈ S, (-1 : ℝ) ^ (y i).val) = ∏ i ∈ S, (-1 : ℝ) ^ (eVec y i).val := by
        refine Finset.prod_congr rfl fun i _ => ?_
        rw [show eVec y i = eCoord (y i) from rfl, hval_eq]
      rw [hbc, hprod]
    rw [hbij]
    exact clwe_dual_distance_erases_low_degree_moments C hdist s S ⟨h1, hle⟩
  have hvis0 : degreeVisibility d (cosetIndicator C s) = 0 := by
    unfold degreeVisibility
    refine Finset.sum_eq_zero fun S hS => ?_
    have hm := (Finset.mem_filter.mp hS).2
    rw [hstealth S hm.1 hm.2]
    norm_num
  exact ⟨hvis0, stealthed_trigger_exponential_collapse ρ hρ0 hρ1 _ hstealth⟩

end NoFreeTrojanPincer

end AtlasWhitebox.Superposition.BonamiBecknerNoiseAndTrojanPincer
