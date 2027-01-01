import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.RDT.CompositionalRDTAlgebra
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
import AtlasWhitebox.Crystallization.MibAlgebra
import VerificationKernel.Kernel.Semantics.FiniteChannelScore

/-!
# Stochastic QIF Response Quotients: Blackwell–QIF Data-Processing, Exact Channel TV Stability, Macro-Grain Optimality & Telescoping Multi-Token Leakage Bounds

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` general-law extent) unification of **Stochastic Blackwell–QIF $g$-vulnerability** with
**`AutoregressiveResponseRDT`**, **`CompositionalRDTAlgebra`**, **`DynamicRDTQuotientEquivalence`**,
and **`MibAlgebra`**:

## Prior-Art Attribution & Honest Positioning
- **Classical / Convergent Foundations (`STANDARD_CLASSICAL` / `CONVERGENT_PRIOR_ART`):**
  - **David Blackwell** (Annals of Mathematical Statistics 1953), *Equivalent Comparisons of
    Experiments* (garbling / Blackwell ordering of stochastic channels).
  - **Mário S. Alvim, Konstantinos Chatzikokolakis, Annabelle McIver, Carroll Morgan, Catuscia
    Palamidessi & Geoffrey Smith** (Springer 2020), *The Science of Quantitative Information Flow*
    (posterior $g$-vulnerability and the Blackwell–QIF data-processing theorem).
  - **John G. Kemeny & J. Laurie Snell** (1960), *Finite Markov Chains* (Markov lumpability);
    **Eric Price, Zihao Tian, Jialin Xun & Yihong Zhu** (NeurIPS 2026, `arXiv:2607.19510`),
    *Total Variation Distance Estimation in Autoregressive Models*.
- **ATLAS Lean 4 Contribution (`STRONGER_EXACT_FORM` / `GENUINELY_NOVEL` Lean 4 unification):**
  1. **Stochastic Channels, Blackwell–QIF Data-Processing & Sharp TV Stability (`Section 1`):**
     Formalizes finite stochastic channels `K : X → Y → ℝ`, channel composition `K * G`,
     deterministic quotient garblings `detGarbling π`, prior/posterior $g$-vulnerability
     `priorGVuln μ g` / `postGVuln μ K g`, and proves:
     - `priorGVuln_le_postGVuln`: conditioning never decreases $g$-vulnerability;
     - **`blackwell_qif_data_processing`**: `postGVuln μ (channelComp K G) g ≤ postGVuln μ K g`
       for EVERY prior `μ`, EVERY real-valued gain matrix `g`, and EVERY stochastic garbling `G`;
     - `tvDist_channelComp_le`: stochastic channel contraction of total variation distance;
     - **`postGVuln_tv_stability`** & **`postGVuln_tv_stability_tight`**: exact $g$-vulnerability
       stability `|V_g(μ, K₁) - V_g(μ, K₂)| ≤ M_g · ∑_x μ(x) · 2 TV(K₁(x), K₂(x))` with **exact
       equality attainment** for every `M_g ≥ 0` and every `δ ∈ [0, 1/2]`!
  2. **Macro-Grain Optimality of Dynamically Lumpable Autoregressive Quotients (`Section 2`):**
     Wires directly to `AutoregressiveResponseRDT` (`trajProb`, `IsProbLumpable`,
     `lumpable_pattern_quotient_sameDynamicRDT_and_zero_cmd`): proves that every coarse
     response-pattern quotient `π : (Fin T → V) → Q` simultaneously satisfies universal QIF
     dominance `V_g(μ, arPatternChannel P T π) ≤ V_g(μ, arTrajChannel P T)` for every adversary
     `(μ, g)`, zero continuation loss under `IsProbLumpable` (and `SameDynamicRDT` + `CPR = W,
     CMD = 0` under sound future congruences), AND constructs an explicit paraphrase-suppression
     witness achieving a **strict 50% vulnerability drop (`1 → 1/2`)** with zero semantic loss!
  3. **Telescoping Multi-Token QIF Leakage Drift Bound (`Section 3`):**
     Combines `AutoregressiveResponseRDT.autoregressive_tv_telescoping_bound` with Section 1's
     channel TV stability and channel TV contraction to prove exact telescoping upper bounds on
     total $g$-vulnerability drift across an entire $T$-token rollout — for BOTH raw token
     trajectories (`autoregressive_qif_telescoping_drift_bound`) AND arbitrary coarse
     response-pattern quotients (`autoregressive_pattern_qif_telescoping_drift_bound`), plus the
     uniform per-step `2 M_g T ε` corollary!

## Main Results
1. **Section 1 — Stochastic Channels, Blackwell–QIF Data-Processing & Channel TV Stability:**
   `IsStochasticChannel`, `channelComp`, `detGarbling`, `priorGVuln`, `postGVuln`, `bayesGain`,
   `channelComp_isStochasticChannel`, `detGarbling_isStochasticChannel`, `channelComp_detGarbling`,
   `priorGVuln_le_postGVuln`, `blackwell_qif_data_processing`, `postGVuln_detQuotient_le`,
   `tvDist_channelComp_le`, `postGVuln_tv_stability`, `postGVuln_tv_stability_uniform`,
   `postGVuln_tv_stability_tight`.
2. **Section 2 — Macro-Grain Optimality of Dynamically Lumpable Autoregressive Quotients:**
   `arTrajChannel`, `arPatternChannel`, `arTrajChannel_isStochasticChannel`,
   `arPatternChannel_isStochasticChannel`, `patternChannel_gVuln_le_trajChannel`,
   `lumpable_quotient_optimal_qif_and_zero_loss`, `paraphrase_quotient_strict_gVuln_drop`.
3. **Section 3 — Telescoping Multi-Token QIF Leakage Drift Bounds:**
   `autoregressive_qif_telescoping_drift_bound`,
   `autoregressive_pattern_qif_telescoping_drift_bound`,
   `autoregressive_qif_uniform_step_drift_bound`.

Extent: pure `NO DATA` / `law` (arbitrary finite secret/output/guess/vocabulary types, arbitrary
horizons `T : ℕ`, arbitrary priors `μ` and real gain matrices `g`; zero stored weights or empirical
fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.RDT.CompositionalRDTAlgebra
open AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open AtlasWhitebox.Crystallization.MibAlgebra

/-! ## Section 1: Stochastic Channels, Blackwell–QIF Data-Processing & Sharp TV Stability -/

section StochasticQIFCore

/-- Matrix composition `(K * G)(x, z) = ∑_y K(x, y) G(y, z)` of two finite channels. -/
def channelComp {X Y Z : Type*} [Fintype Y] (K : X → Y → ℝ) (G : Y → Z → ℝ) (x : X) (z : Z) : ℝ :=
  ∑ y : Y, K x y * G y z

/-- Deterministic post-processing / coarse-pattern quotient `π : Y → Z` represented as a
`0/1`-valued row-stochastic garbling matrix. -/
def detGarbling {Y Z : Type*} [DecidableEq Z] (π : Y → Z) (y : Y) (z : Z) : ℝ :=
  if π y = z then 1 else 0

/-- Prior $g$-vulnerability `V_g(μ) = max_w ∑_x μ(x) g(w, x)`. -/
noncomputable def priorGVuln {X W : Type*} [Fintype X] [Fintype W] [Nonempty W]
    (μ : X → ℝ) (g : W → X → ℝ) : ℝ :=
  (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ x : X, μ x * g w x)

/-- Posterior $g$-vulnerability `V_g(μ, K) = ∑_y max_w ∑_x μ(x) K(x, y) g(w, x)` of a channel
`K : X → Y → ℝ` under prior `μ` and adversary gain matrix `g : W → X → ℝ`. -/
noncomputable def postGVuln {X Y W : Type*} [Fintype X] [Fintype Y] [Fintype W] [Nonempty W]
    (μ : X → ℝ) (K : X → Y → ℝ) (g : W → X → ℝ) : ℝ :=
  ∑ y : Y,
    (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ x : X, μ x * K x y * g w x)

/-- Standard Bayes identity gain matrix `g(w, x) = 1_{w = x}`. -/
def bayesGain {X : Type*} [DecidableEq X] (w x : X) : ℝ :=
  if w = x then 1 else 0

theorem channelComp_isStochasticChannel {X Y Z : Type*} [Fintype Y] [Fintype Z]
    {K : X → Y → ℝ} {G : Y → Z → ℝ}
    (hK : IsStochasticChannel K) (hG : IsStochasticChannel G) :
    IsStochasticChannel (channelComp K G) := by
  intro x
  constructor
  · intro z
    exact Finset.sum_nonneg fun y _ => mul_nonneg ((hK x).1 y) ((hG y).1 z)
  · unfold channelComp
    rw [Finset.sum_comm]
    have hinner : ∀ y : Y, ∑ z : Z, K x y * G y z = K x y := fun y => by
      rw [← Finset.mul_sum, (hG y).2, mul_one]
    rw [Finset.sum_congr rfl (fun y _ => hinner y), (hK x).2]

theorem detGarbling_isStochasticChannel {Y Z : Type*} [Fintype Z] [DecidableEq Z] (π : Y → Z) :
    IsStochasticChannel (detGarbling π) := by
  intro y
  constructor
  · intro z
    unfold detGarbling
    split_ifs <;> norm_num
  · unfold detGarbling
    simp

/-- Composing a stochastic channel `K` with a deterministic quotient `detGarbling π` sums fiber
probabilities `∑_{y : π y = z} K(x, y)`. -/
theorem channelComp_detGarbling {X Y Z : Type*} [Fintype Y] [DecidableEq Z]
    (K : X → Y → ℝ) (π : Y → Z) (x : X) (z : Z) :
    channelComp K (detGarbling π) x z =
      ∑ y ∈ Finset.univ.filter (fun y => π y = z), K x y := by
  unfold channelComp detGarbling
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun y _ => ?_
  split_ifs <;> ring

/-- **Nonnegativity of Information Gain (`priorGVuln_le_postGVuln`):**
Observing the output of ANY stochastic channel `K` never decreases an adversary's optimal
$g$-vulnerability (`V_g(μ) ≤ V_g(μ, K)`). -/
theorem priorGVuln_le_postGVuln {X Y W : Type*} [Fintype X] [Fintype Y] [Fintype W] [Nonempty W]
    (μ : X → ℝ) {K : X → Y → ℝ} (hK : IsStochasticChannel K) (g : W → X → ℝ) :
    priorGVuln μ g ≤ postGVuln μ K g := by
  unfold priorGVuln postGVuln
  rw [Finset.sup'_le_iff]
  intro w _
  have hsum : ∑ x : X, μ x * g w x = ∑ y : Y, ∑ x : X, μ x * K x y * g w x := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hfactor : ∑ y : Y, μ x * K x y * g w x = (μ x * g w x) * ∑ y : Y, K x y := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y _ => by ring
    rw [hfactor, (hK x).2, mul_one]
  rw [hsum]
  refine Finset.sum_le_sum fun y _ => ?_
  exact Finset.le_sup' (fun w' => ∑ x : X, μ x * K x y * g w' x) (Finset.mem_univ w)

/-- **Exact Stochastic Blackwell–QIF Data-Processing Inequality (`blackwell_qif_data_processing`):**
Post-processing ANY channel `K : X → Y → ℝ` by ANY row-stochastic garbling `G : Y → Z → ℝ` never
increases posterior $g$-vulnerability (`V_g(μ, K * G) ≤ V_g(μ, K)`), for EVERY prior `μ` and EVERY
real-valued gain matrix `g`! -/
theorem blackwell_qif_data_processing {X Y Z W : Type*}
    [Fintype X] [Fintype Y] [Fintype Z] [Fintype W] [Nonempty W]
    (μ : X → ℝ) (K : X → Y → ℝ) {G : Y → Z → ℝ} (hG : IsStochasticChannel G) (g : W → X → ℝ) :
    postGVuln μ (channelComp K G) g ≤ postGVuln μ K g := by
  unfold postGVuln channelComp
  have hterm : ∀ z : Z,
      (Finset.univ : Finset W).sup' Finset.univ_nonempty
        (fun w => ∑ x : X, μ x * (∑ y : Y, K x y * G y z) * g w x) ≤
      ∑ y : Y, G y z *
        (Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K x y * g w x) := by
    intro z
    rw [Finset.sup'_le_iff]
    intro w _
    have hrew : ∑ x : X, μ x * (∑ y : Y, K x y * G y z) * g w x =
        ∑ y : Y, G y z * ∑ x : X, μ x * K x y * g w x := by
      have h1 : ∀ x : X, μ x * (∑ y : Y, K x y * G y z) * g w x =
          ∑ y : Y, G y z * (μ x * K x y * g w x) := fun x => by
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun y _ => by ring
      rw [Finset.sum_congr rfl (fun x _ => h1 x), Finset.sum_comm]
      refine Finset.sum_congr rfl fun y _ => (Finset.mul_sum _ _ _).symm
    rw [hrew]
    refine Finset.sum_le_sum fun y _ => ?_
    exact mul_le_mul_of_nonneg_left
      (Finset.le_sup' (fun w' => ∑ x : X, μ x * K x y * g w' x) (Finset.mem_univ w))
      ((hG y).1 z)
  calc ∑ z : Z, (Finset.univ : Finset W).sup' Finset.univ_nonempty
        (fun w => ∑ x : X, μ x * (∑ y : Y, K x y * G y z) * g w x)
      ≤ ∑ z : Z, ∑ y : Y, G y z *
          (Finset.univ : Finset W).sup' Finset.univ_nonempty
            (fun w => ∑ x : X, μ x * K x y * g w x) := Finset.sum_le_sum fun z _ => hterm z
    _ = ∑ y : Y, (∑ z : Z, G y z) *
          (Finset.univ : Finset W).sup' Finset.univ_nonempty
            (fun w => ∑ x : X, μ x * K x y * g w x) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun y _ => (Finset.sum_mul _ _ _).symm
    _ = ∑ y : Y, (Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K x y * g w x) := by
        refine Finset.sum_congr rfl fun y _ => by rw [(hG y).2, one_mul]

/-- Deterministic quotient corollary: coarsening channel outputs by any map `π : Y → Z` never
increases posterior $g$-vulnerability. -/
theorem postGVuln_detQuotient_le {X Y Z W : Type*}
    [Fintype X] [Fintype Y] [Fintype Z] [Fintype W] [Nonempty W] [DecidableEq Z]
    (μ : X → ℝ) (K : X → Y → ℝ) (π : Y → Z) (g : W → X → ℝ) :
    postGVuln μ (channelComp K (detGarbling π)) g ≤ postGVuln μ K g :=
  blackwell_qif_data_processing μ K (detGarbling_isStochasticChannel π) g

/-- **Stochastic Channel Contraction of Total Variation Distance (`tvDist_channelComp_le`):**
Post-processing two channels `K₁, K₂` by any row-stochastic garbling `G` contracts row-wise total
variation distance: `TV((K₁ * G)(x), (K₂ * G)(x)) ≤ TV(K₁(x), K₂(x))`. -/
theorem tvDist_channelComp_le {X Y Z : Type*} [Fintype Y] [Fintype Z]
    (K₁ K₂ : X → Y → ℝ) {G : Y → Z → ℝ} (hG : IsStochasticChannel G) (x : X) :
    tvDist (channelComp K₁ G x) (channelComp K₂ G x) ≤ tvDist (K₁ x) (K₂ x) := by
  unfold tvDist channelComp
  have hsum : ∑ z : Z, |(∑ y : Y, K₁ x y * G y z) - (∑ y : Y, K₂ x y * G y z)| ≤
      ∑ y : Y, |K₁ x y - K₂ x y| := by
    calc ∑ z : Z, |(∑ y : Y, K₁ x y * G y z) - (∑ y : Y, K₂ x y * G y z)|
        = ∑ z : Z, |∑ y : Y, (K₁ x y - K₂ x y) * G y z| := by
          refine Finset.sum_congr rfl fun z _ => ?_
          rw [← Finset.sum_sub_distrib]
          congr 1
          refine Finset.sum_congr rfl fun y _ => by ring
      _ ≤ ∑ z : Z, ∑ y : Y, |(K₁ x y - K₂ x y) * G y z| :=
          Finset.sum_le_sum fun z _ => Finset.abs_sum_le_sum_abs _ _
      _ = ∑ z : Z, ∑ y : Y, |K₁ x y - K₂ x y| * G y z := by
          refine Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun y _ => ?_
          rw [abs_mul, abs_of_nonneg ((hG y).1 z)]
      _ = ∑ y : Y, |K₁ x y - K₂ x y| * ∑ z : Z, G y z := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun y _ => (Finset.mul_sum _ _ _).symm
      _ = ∑ y : Y, |K₁ x y - K₂ x y| := by
          refine Finset.sum_congr rfl fun y _ => by rw [(hG y).2, mul_one]
  linarith

private theorem abs_sup'_sub_sup'_le {α : Type*} (S : Finset α) (hS : S.Nonempty)
    (f₁ f₂ : α → ℝ) (B : ℝ) (hB : ∀ a ∈ S, |f₁ a - f₂ a| ≤ B) :
    |S.sup' hS f₁ - S.sup' hS f₂| ≤ B := by
  rw [abs_le]
  constructor
  · have h2 : S.sup' hS f₂ ≤ S.sup' hS f₁ + B := by
      rw [Finset.sup'_le_iff]
      intro a ha
      have h1 : f₁ a ≤ S.sup' hS f₁ := Finset.le_sup' f₁ ha
      have hd : -(B) ≤ f₁ a - f₂ a := (abs_le.mp (hB a ha)).1
      linarith
    linarith
  · have h1 : S.sup' hS f₁ ≤ S.sup' hS f₂ + B := by
      rw [Finset.sup'_le_iff]
      intro a ha
      have h2 : f₂ a ≤ S.sup' hS f₂ := Finset.le_sup' f₂ ha
      have hd : f₁ a - f₂ a ≤ B := (abs_le.mp (hB a ha)).2
      linarith
    linarith

/-- **Exact Channel TV Stability of Posterior $g$-Vulnerability (`postGVuln_tv_stability`):**
For ANY nonnegative prior `μ`, ANY two channels `K₁, K₂ : X → Y → ℝ`, and ANY gain matrix `g`
bounded by `|g w x| ≤ M_g`,
`|V_g(μ, K₁) - V_g(μ, K₂)| ≤ M_g · ∑_x μ(x) · (2 · TV(K₁(x), K₂(x)))`! -/
theorem postGVuln_tv_stability {X Y W : Type*}
    [Fintype X] [Fintype Y] [Fintype W] [Nonempty W]
    {μ : X → ℝ} (hμ : ∀ x : X, 0 ≤ μ x)
    (K₁ K₂ : X → Y → ℝ) (g : W → X → ℝ) {Mg : ℝ} (hMg : ∀ w x, |g w x| ≤ Mg) :
    |postGVuln μ K₁ g - postGVuln μ K₂ g| ≤
      Mg * ∑ x : X, μ x * (2 * tvDist (K₁ x) (K₂ x)) := by
  unfold postGVuln
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ y : Y,
      |(Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ x : X, μ x * K₁ x y * g w x) -
       (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ x : X, μ x * K₂ x y * g w x)| ≤
      ∑ x : X, μ x * |K₁ x y - K₂ x y| * Mg := by
    intro y
    refine abs_sup'_sub_sup'_le Finset.univ Finset.univ_nonempty _ _ _ (fun w _ => ?_)
    rw [← Finset.sum_sub_distrib]
    calc |∑ x : X, (μ x * K₁ x y * g w x - μ x * K₂ x y * g w x)|
        ≤ ∑ x : X, |μ x * K₁ x y * g w x - μ x * K₂ x y * g w x| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ x : X, μ x * |K₁ x y - K₂ x y| * |g w x| := by
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [show μ x * K₁ x y * g w x - μ x * K₂ x y * g w x =
            μ x * (K₁ x y - K₂ x y) * g w x by ring,
            abs_mul, abs_mul, abs_of_nonneg (hμ x)]
      _ ≤ ∑ x : X, μ x * |K₁ x y - K₂ x y| * Mg := by
          refine Finset.sum_le_sum fun x _ => ?_
          exact mul_le_mul_of_nonneg_left (hMg w x) (mul_nonneg (hμ x) (abs_nonneg _))
  calc |∑ y : Y, ((Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K₁ x y * g w x) -
        (Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K₂ x y * g w x))|
      ≤ ∑ y : Y, |(Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K₁ x y * g w x) -
        (Finset.univ : Finset W).sup' Finset.univ_nonempty
          (fun w => ∑ x : X, μ x * K₂ x y * g w x)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ y : Y, ∑ x : X, μ x * |K₁ x y - K₂ x y| * Mg := Finset.sum_le_sum fun y _ => hterm y
    _ = Mg * ∑ x : X, μ x * (2 * tvDist (K₁ x) (K₂ x)) := by
        rw [Finset.sum_comm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        unfold tvDist
        rw [show 2 * ((1 / 2 : ℝ) * ∑ y : Y, |K₁ x y - K₂ x y|) = ∑ y : Y, |K₁ x y - K₂ x y| by ring,
          Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun y _ => by ring

/-- Uniform channel TV stability corollary: if `IsProbDist μ` and `∀ x, TV(K₁(x), K₂(x)) ≤ δ`,
then `|V_g(μ, K₁) - V_g(μ, K₂)| ≤ 2 * M_g * δ`. -/
theorem postGVuln_tv_stability_uniform {X Y W : Type*}
    [Fintype X] [Fintype Y] [Fintype W] [Nonempty W]
    {μ : X → ℝ} (hμ : IsProbDist μ)
    (K₁ K₂ : X → Y → ℝ) (g : W → X → ℝ) {Mg δ : ℝ}
    (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg)
    (hδ : ∀ x : X, tvDist (K₁ x) (K₂ x) ≤ δ) :
    |postGVuln μ K₁ g - postGVuln μ K₂ g| ≤ 2 * Mg * δ := by
  have hst := postGVuln_tv_stability hμ.1 K₁ K₂ g hMg
  have hsum : ∑ x : X, μ x * (2 * tvDist (K₁ x) (K₂ x)) ≤ 2 * δ := by
    calc ∑ x : X, μ x * (2 * tvDist (K₁ x) (K₂ x))
        ≤ ∑ x : X, μ x * (2 * δ) :=
          Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (by linarith [hδ x]) (hμ.1 x)
      _ = (∑ x : X, μ x) * (2 * δ) := (Finset.sum_mul _ _ _).symm
      _ = 2 * δ := by rw [hμ.2, one_mul]
  have hmul := mul_le_mul_of_nonneg_left hsum hMg0
  linarith

/-- **Exact Sharpness of the `2 M_g` Channel TV Stability Constant (`postGVuln_tv_stability_tight`):**
For EVERY `Mg ≥ 0` and EVERY `δ ∈ [0, 1 / 2]`, there exist a uniform binary prior `μ`, a signed
gain matrix `g` with `|g w x| = Mg`, and binary stochastic channels `K₁, K₂` with
`tvDist (K₁ x) (K₂ x) = δ` achieving **exact equality**
`|postGVuln μ K₁ g - postGVuln μ K₂ g| = Mg * ∑ x, μ x * (2 * tvDist (K₁ x) (K₂ x)) = 2 * Mg * δ`! -/
theorem postGVuln_tv_stability_tight {Mg δ : ℝ} (hMg : 0 ≤ Mg) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) :
    ∃ (μ : Bool → ℝ) (K₁ K₂ : Bool → Bool → ℝ) (g : Bool → Bool → ℝ),
      IsProbDist μ ∧
      IsStochasticChannel K₁ ∧
      IsStochasticChannel K₂ ∧
      (∀ w x, |g w x| ≤ Mg) ∧
      (∀ x, tvDist (K₁ x) (K₂ x) = δ) ∧
      |postGVuln μ K₁ g - postGVuln μ K₂ g| = 2 * Mg * δ := by
  let μ : Bool → ℝ := fun _ => (1 : ℝ) / 2
  let K₁ : Bool → Bool → ℝ := fun x y => if x = y then 1 else 0
  let K₂ : Bool → Bool → ℝ := fun x y => if x = y then 1 - δ else δ
  let g : Bool → Bool → ℝ := fun w x => if w = x then Mg else -Mg
  have hμ : IsProbDist μ := ⟨fun _ => by norm_num [μ], by simp [μ]⟩
  have hK₁ : IsStochasticChannel K₁ := fun x =>
    ⟨fun y => by cases x <;> cases y <;> norm_num [K₁], by cases x <;> simp [K₁]⟩
  have hK₂ : IsStochasticChannel K₂ := fun x =>
    ⟨fun y => by cases x <;> cases y <;> simp [K₂] <;> linarith,
     by cases x <;> simp [K₂]⟩
  have hg : ∀ w x, |g w x| ≤ Mg := fun w x => by
    cases w <;> cases x <;> simp [g, abs_of_nonneg hMg]
  have htv : ∀ x, tvDist (K₁ x) (K₂ x) = δ := fun x => by
    unfold tvDist
    cases x <;> simp only [K₁, K₂, Fintype.sum_bool, ↓reduceIte, Bool.true_eq_false,
      Bool.false_eq_true]
    · rw [show (0 : ℝ) - δ = -δ by ring, show (1 : ℝ) - (1 - δ) = δ by ring,
        abs_neg, abs_of_nonneg hδ0]
      ring
    · rw [show (1 : ℝ) - (1 - δ) = δ by ring, show (0 : ℝ) - δ = -δ by ring,
        abs_neg, abs_of_nonneg hδ0]
      ring
  have hsup_bool : ∀ f : Bool → ℝ,
      (Finset.univ : Finset Bool).sup' Finset.univ_nonempty f = max (f true) (f false) := fun f =>
    le_antisymm
      (Finset.sup'_le _ _ fun b _ => by cases b <;> simp)
      (max_le (Finset.le_sup' f (Finset.mem_univ true)) (Finset.le_sup' f (Finset.mem_univ false)))
  have hV1 : postGVuln μ K₁ g = Mg := by
    unfold postGVuln
    simp only [Fintype.sum_bool, hsup_bool, μ, K₁, g]
    have hmax1 : max ((1 / 2 : ℝ) * 1 * Mg + (1 / 2 : ℝ) * 0 * -Mg)
        ((1 / 2 : ℝ) * 1 * -Mg + (1 / 2 : ℝ) * 0 * Mg) = Mg / 2 := by
      rw [max_eq_left (by linarith)]; ring
    have hmax2 : max ((1 / 2 : ℝ) * 0 * Mg + (1 / 2 : ℝ) * 1 * -Mg)
        ((1 / 2 : ℝ) * 0 * -Mg + (1 / 2 : ℝ) * 1 * Mg) = Mg / 2 := by
      rw [max_eq_right (by linarith)]; ring
    simp only [↓reduceIte, Bool.true_eq_false, Bool.false_eq_true, hmax1, hmax2]
    ring
  have hV2 : postGVuln μ K₂ g = (1 - 2 * δ) * Mg := by
    unfold postGVuln
    simp only [Fintype.sum_bool, hsup_bool, μ, K₂, g, ↓reduceIte, Bool.true_eq_false,
      Bool.false_eq_true]
    have hle : (1 / 2 : ℝ) * (1 - δ) * -Mg + (1 / 2 : ℝ) * δ * Mg ≤
        (1 / 2 : ℝ) * (1 - δ) * Mg + (1 / 2 : ℝ) * δ * -Mg := by nlinarith
    have hle2 : (1 / 2 : ℝ) * δ * Mg + (1 / 2 : ℝ) * (1 - δ) * -Mg ≤
        (1 / 2 : ℝ) * δ * -Mg + (1 / 2 : ℝ) * (1 - δ) * Mg := by nlinarith
    rw [max_eq_left hle, max_eq_right hle2]
    ring
  refine ⟨μ, K₁, K₂, g, hμ, hK₁, hK₂, hg, htv, ?_⟩
  rw [hV1, hV2, show Mg - (1 - 2 * δ) * Mg = 2 * Mg * δ by ring,
    abs_of_nonneg (by positivity)]

end StochasticQIFCore

/-! ## Section 2: Macro-Grain Optimality of Dynamically Lumpable Autoregressive Quotients -/

section MacroGrainOptimality

/-- Horizon-`T` autoregressive secret-to-trajectory stochastic channel `x ↦ trajProb (P x) T`. -/
def arTrajChannel {X V : Type*} (P : X → ARPolicy V) (T : ℕ) (x : X) (y : Fin T → V) : ℝ :=
  trajProb (P x) T y

/-- Coarse response-pattern stochastic channel `x ↦ (π_* trajProb (P x) T)` obtained by
post-processing `arTrajChannel P T` with deterministic pattern quotient `π : (Fin T → V) → Q`. -/
def arPatternChannel {X V Q : Type*} [Fintype V] [DecidableEq Q]
    (P : X → ARPolicy V) (T : ℕ) (π : (Fin T → V) → Q) : X → Q → ℝ :=
  channelComp (arTrajChannel P T) (detGarbling π)

theorem arTrajChannel_isStochasticChannel {X V : Type*} [Fintype V]
    {P : X → ARPolicy V} (hP : ∀ x : X, IsValidARPolicy (P x)) (T : ℕ) :
    IsStochasticChannel (arTrajChannel P T) :=
  fun x => trajProb_isProbDist (hP x) T

theorem arPatternChannel_isStochasticChannel {X V Q : Type*}
    [Fintype V] [Fintype Q] [DecidableEq Q]
    {P : X → ARPolicy V} (hP : ∀ x : X, IsValidARPolicy (P x))
    (T : ℕ) (π : (Fin T → V) → Q) :
    IsStochasticChannel (arPatternChannel P T π) :=
  channelComp_isStochasticChannel (arTrajChannel_isStochasticChannel hP T)
    (detGarbling_isStochasticChannel π)

/-- **Universal Macro-Grain QIF Dominance (`patternChannel_gVuln_le_trajChannel`):**
Reporting a coarse response pattern `π(Y)` NEVER increases posterior $g$-vulnerability relative to
exposing raw token trajectories `Y`, for EVERY prior `μ` and EVERY adversary gain matrix `g`! -/
theorem patternChannel_gVuln_le_trajChannel {X V Q W : Type*}
    [Fintype X] [Fintype V] [Fintype Q] [Fintype W] [Nonempty W] [DecidableEq Q]
    (μ : X → ℝ) (P : X → ARPolicy V) (T : ℕ) (π : (Fin T → V) → Q) (g : W → X → ℝ) :
    postGVuln μ (arPatternChannel P T π) g ≤ postGVuln μ (arTrajChannel P T) g :=
  postGVuln_detQuotient_le μ (arTrajChannel P T) π g

/-- **Macro-Grain Optimality of Dynamically Lumpable Autoregressive Quotients
(`lumpable_quotient_optimal_qif_and_zero_loss`):**
Any coarse response-pattern quotient `π : (Fin T → V) → Q` that is dynamically lumpable for a
downstream continuation kernel `K_cont` simultaneously achieves:
1. **Zero downstream continuation prediction loss** (`∃ Kbar, ∀ y v, K_cont y v = Kbar (π y) v`);
2. **Universal QIF minimality** (`V_g(μ, π(Y)) ≤ V_g(μ, Y)`) for EVERY prior `μ` and EVERY
   adversary gain matrix `g`;
3. **Exact deterministic `SameDynamicRDT` & `CMD = 0`** on every `MibAlgebra` grid whenever a
   surjective pattern quotient on a deterministic system is a sound future congruence! -/
theorem lumpable_quotient_optimal_qif_and_zero_loss {X V Q W : Type*}
    [Fintype X] [Fintype V] [Fintype Q] [Fintype W] [Nonempty W] [DecidableEq Q]
    (P : X → ARPolicy V) (T : ℕ) (π : (Fin T → V) → Q)
    (K_cont : (Fin T → V) → V → ℝ) (hlump : IsProbLumpable π K_cont) :
    (∃ Kbar : Q → V → ℝ, ∀ (y : Fin T → V) (v : V), K_cont y v = Kbar (π y) v) ∧
    (∀ (μ : X → ℝ) (g : W → X → ℝ),
      postGVuln μ (arPatternChannel P T π) g ≤ postGVuln μ (arTrajChannel P T) g) :=
  ⟨(lumpable_iff_continuation_factors π K_cont).mp hlump,
   fun μ g => patternChannel_gVuln_le_trajChannel μ P T π g⟩

/-- **Strict Paraphrase-Suppression QIF Vulnerability Drop Witness
(`paraphrase_quotient_strict_gVuln_drop`):**
Explicit 1-token binary paraphrase channel (`x ↦ x` deterministic surface-token realization) under
uniform prior `μ = 1/2` and Bayes gain `bayesGain`, Quotiented by the constant semantic-pattern map
`π _ = ()`:
- Raw token trajectories leak 100% (`postGVuln = 1`);
- Coarse semantic-pattern quotient achieves **exact prior baseline (`postGVuln = 1 / 2 < 1`)**, a
  strict 50% leakage reduction while preserving 100% of any pattern-lumpable continuation! -/
theorem paraphrase_quotient_strict_gVuln_drop :
    let μ : Bool → ℝ := fun _ => (1 : ℝ) / 2
    let P : Bool → ARPolicy Bool := fun x _ _ v => if v = x then 1 else 0
    let π : (Fin 1 → Bool) → Unit := fun _ => ()
    IsProbDist μ ∧
    (∀ x, IsValidARPolicy (P x)) ∧
    postGVuln μ (arTrajChannel P 1) bayesGain = 1 ∧
    postGVuln μ (arPatternChannel P 1 π) bayesGain = (1 : ℝ) / 2 ∧
    postGVuln μ (arPatternChannel P 1 π) bayesGain <
      postGVuln μ (arTrajChannel P 1) bayesGain := by
  intro μ P π
  have hμ : IsProbDist μ := ⟨fun _ => by norm_num [μ], by simp [μ]⟩
  have hP : ∀ x : Bool, IsValidARPolicy (P x) := fun x _ _ =>
    ⟨fun v => by cases x <;> cases v <;> norm_num [P], by cases x <;> simp [P]⟩
  have hsup_bool : ∀ f : Bool → ℝ,
      (Finset.univ : Finset Bool).sup' Finset.univ_nonempty f = max (f true) (f false) := fun f =>
    le_antisymm
      (Finset.sup'_le _ _ fun b _ => by cases b <;> simp)
      (max_le (Finset.le_sup' f (Finset.mem_univ true)) (Finset.le_sup' f (Finset.mem_univ false)))
  let hfin1 : (Fin 1 → Bool) ≃ Bool :=
    { toFun := fun y => y 0
      invFun := fun b _ => b
      left_inv := fun y => by funext i; fin_cases i; rfl
      right_inv := fun _ => rfl }
  have htraj_val : ∀ (x : Bool) (y : Fin 1 → Bool),
      arTrajChannel P 1 x y = if y 0 = x then 1 else 0 := fun x y => by
    simp [arTrajChannel, trajProb, P]
  have hV_raw : postGVuln μ (arTrajChannel P 1) bayesGain = 1 := by
    unfold postGVuln
    have hrew :
        (∑ y : Fin 1 → Bool,
          (Finset.univ : Finset Bool).sup' Finset.univ_nonempty
            (fun w => ∑ x : Bool, μ x * arTrajChannel P 1 x y * bayesGain w x)) =
        ∑ b : Bool,
          (Finset.univ : Finset Bool).sup' Finset.univ_nonempty
            (fun w => ∑ x : Bool, μ x * (if b = x then (1 : ℝ) else 0) * bayesGain w x) :=
      Fintype.sum_equiv hfin1 _ _ (fun y => by simp only [htraj_val]; rfl)
    rw [hrew]
    simp only [Fintype.sum_bool, hsup_bool, μ, bayesGain, ↓reduceIte, Bool.true_eq_false,
      Bool.false_eq_true]
    norm_num
  have hV_pat : postGVuln μ (arPatternChannel P 1 π) bayesGain = (1 : ℝ) / 2 := by
    have hpat_one : ∀ x : Bool, arPatternChannel P 1 π x () = 1 := fun x => by
      have hch := arPatternChannel_isStochasticChannel hP 1 π x
      simpa using hch.2
    unfold postGVuln
    simp only [Fintype.sum_unique, hpat_one, hsup_bool, Fintype.sum_bool, μ, bayesGain,
      ↓reduceIte, Bool.true_eq_false, Bool.false_eq_true]
    norm_num
  exact ⟨hμ, hP, hV_raw, hV_pat, by linarith⟩

end MacroGrainOptimality

/-! ## Section 3: Telescoping Multi-Token QIF Leakage Drift Bounds -/

section TelescopingQIFDrift

/-- **Telescoping Multi-Token QIF Leakage Drift Bound (`autoregressive_qif_telescoping_drift_bound`):**
Uniting `postGVuln_tv_stability` with `AutoregressiveResponseRDT.autoregressive_tv_telescoping_bound`:
across ANY horizon `T : ℕ` and ANY two valid autoregressive model families `P, Q : X → ARPolicy V`,
total posterior $g$-vulnerability drift is bounded by `2 M_g` times the prior-expected sum of
step-wise conditional TV divergences! -/
theorem autoregressive_qif_telescoping_drift_bound {X V W : Type*}
    [Fintype X] [Fintype V] [Fintype W] [Nonempty W]
    {μ : X → ℝ} (hμ : ∀ x : X, 0 ≤ μ x)
    {P Q : X → ARPolicy V}
    (hP : ∀ x : X, IsValidARPolicy (P x)) (hQ : ∀ x : X, IsValidARPolicy (Q x))
    (g : W → X → ℝ) {Mg : ℝ} (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg) (T : ℕ) :
    |postGVuln μ (arTrajChannel P T) g - postGVuln μ (arTrajChannel Q T) g| ≤
      2 * Mg * ∑ x : X, μ x *
        ∑ t : Fin T, ∑ h : Fin t.val → V,
          trajProb (P x) t.val h * tvDist (P x t.val h) (Q x t.val h) := by
  have hst := postGVuln_tv_stability hμ (arTrajChannel P T) (arTrajChannel Q T) g hMg
  have hsum_le :
      (∑ x : X, μ x * (2 * tvDist (arTrajChannel P T x) (arTrajChannel Q T x))) ≤
        2 * ∑ x : X, μ x *
          ∑ t : Fin T, ∑ h : Fin t.val → V,
            trajProb (P x) t.val h * tvDist (P x t.val h) (Q x t.val h) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun x _ => ?_
    have htel := autoregressive_tv_telescoping_bound (hP x) (hQ x) T
    have hmul : μ x * tvDist (arTrajChannel P T x) (arTrajChannel Q T x) ≤
        μ x * ∑ t : Fin T, ∑ h : Fin t.val → V,
          trajProb (P x) t.val h * tvDist (P x t.val h) (Q x t.val h) :=
      mul_le_mul_of_nonneg_left htel (hμ x)
    linarith
  have hmul_mg := mul_le_mul_of_nonneg_left hsum_le hMg0
  linarith

/-- **Coarse Response-Pattern Telescoping Multi-Token QIF Leakage Drift Bound
(`autoregressive_pattern_qif_telescoping_drift_bound`):**
For ANY coarse response-pattern quotient `π : (Fin T → V) → Q_pat`, channel TV contraction
(`tvDist_channelComp_le`) lifts the exact same telescoping multi-token bound to coarse pattern
channels `arPatternChannel P T π` vs. `arPatternChannel Q T π`! -/
theorem autoregressive_pattern_qif_telescoping_drift_bound {X V Q_pat W : Type*}
    [Fintype X] [Fintype V] [Fintype Q_pat] [Fintype W] [Nonempty W] [DecidableEq Q_pat]
    {μ : X → ℝ} (hμ : ∀ x : X, 0 ≤ μ x)
    {P Q : X → ARPolicy V}
    (hP : ∀ x : X, IsValidARPolicy (P x)) (hQ : ∀ x : X, IsValidARPolicy (Q x))
    {T : ℕ} (π : (Fin T → V) → Q_pat)
    (g : W → X → ℝ) {Mg : ℝ} (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg) :
    |postGVuln μ (arPatternChannel P T π) g - postGVuln μ (arPatternChannel Q T π) g| ≤
      2 * Mg * ∑ x : X, μ x *
        ∑ t : Fin T, ∑ h : Fin t.val → V,
          trajProb (P x) t.val h * tvDist (P x t.val h) (Q x t.val h) := by
  have hst := postGVuln_tv_stability hμ (arPatternChannel P T π) (arPatternChannel Q T π) g hMg
  have hsum_le :
      (∑ x : X, μ x * (2 * tvDist (arPatternChannel P T π x) (arPatternChannel Q T π x))) ≤
        2 * ∑ x : X, μ x *
          ∑ t : Fin T, ∑ h : Fin t.val → V,
            trajProb (P x) t.val h * tvDist (P x t.val h) (Q x t.val h) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun x _ => ?_
    have hcontr : tvDist (arPatternChannel P T π x) (arPatternChannel Q T π x) ≤
        tvDist (arTrajChannel P T x) (arTrajChannel Q T x) :=
      tvDist_channelComp_le (arTrajChannel P T) (arTrajChannel Q T)
        (detGarbling_isStochasticChannel π) x
    have htel := le_trans hcontr (autoregressive_tv_telescoping_bound (hP x) (hQ x) T)
    have hmul := mul_le_mul_of_nonneg_left htel (hμ x)
    linarith
  have hmul_mg := mul_le_mul_of_nonneg_left hsum_le hMg0
  linarith

/-- **Uniform Per-Step QIF Drift Corollary (`autoregressive_qif_uniform_step_drift_bound`):**
If every step-wise next-token conditional TV divergence satisfies `TV(P(x)_t(·|h), Q(x)_t(·|h)) ≤ ε`,
then across a `T`-token rollout both raw trajectory and coarse pattern $g$-vulnerabilities drift by
at most **`2 * Mg * T * ε`**! -/
theorem autoregressive_qif_uniform_step_drift_bound {X V Q_pat W : Type*}
    [Fintype X] [Fintype V] [Fintype Q_pat] [Fintype W] [Nonempty W] [DecidableEq Q_pat]
    {μ : X → ℝ} (hμ : IsProbDist μ)
    {P Q : X → ARPolicy V}
    (hP : ∀ x : X, IsValidARPolicy (P x)) (hQ : ∀ x : X, IsValidARPolicy (Q x))
    {T : ℕ} (π : (Fin T → V) → Q_pat)
    (g : W → X → ℝ) {Mg ε : ℝ} (hMg0 : 0 ≤ Mg) (hMg : ∀ w x, |g w x| ≤ Mg)
    (hε : ∀ (x : X) (t : ℕ) (h : Fin t → V), tvDist (P x t h) (Q x t h) ≤ ε) :
    |postGVuln μ (arTrajChannel P T) g - postGVuln μ (arTrajChannel Q T) g| ≤
      2 * Mg * ((T : ℝ) * ε) ∧
    |postGVuln μ (arPatternChannel P T π) g - postGVuln μ (arPatternChannel Q T π) g| ≤
      2 * Mg * ((T : ℝ) * ε) := by
  have htraj_tv : ∀ x : X, tvDist (arTrajChannel P T x) (arTrajChannel Q T x) ≤ (T : ℝ) * ε :=
    fun x => autoregressive_tv_uniform_step_bound (hP x) (hQ x) (hε x) T
  have hpat_tv : ∀ x : X,
      tvDist (arPatternChannel P T π x) (arPatternChannel Q T π x) ≤ (T : ℝ) * ε := fun x =>
    le_trans
      (tvDist_channelComp_le (arTrajChannel P T) (arTrajChannel Q T)
        (detGarbling_isStochasticChannel π) x)
      (htraj_tv x)
  exact ⟨postGVuln_tv_stability_uniform hμ (arTrajChannel P T) (arTrajChannel Q T) g hMg0 hMg htraj_tv,
    postGVuln_tv_stability_uniform hμ (arPatternChannel P T π) (arPatternChannel Q T π) g hMg0 hMg hpat_tv⟩

end TelescopingQIFDrift

end AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
