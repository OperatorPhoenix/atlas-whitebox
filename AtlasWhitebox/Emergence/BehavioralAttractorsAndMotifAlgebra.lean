import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.PearceOperatorAndMatrix
import Mathlib
import EconomicNetworks.Hodge.DiscreteHodge
import AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
import SequenceOptim.Editing.LoRAMergedCircuitInvariance

/-!
# Behavioral Attractors, Multi-Turn Context-Edit Hodge Curl & Motif Grain-Lifting Algebra

Machine-checked, `0 sorry` Round 5 Frontier #5 formalization (`#469`) uniting `DiscreteHodge`,
`HigherHomologyRDTBettiWall`, `DynamicRDTQuotientEquivalence`, and `LoRAMergedCircuitInvariance`
at the macro response-pattern and multi-turn behavioral grain:

1. **Section 1 — Multi-Turn Context-Edit Non-Commutativity & Macro 2-Face Hodge Curl:**
   - `editCommutator P Ea Eb s := P (Eb (Ea s)) - P (Ea (Eb s))` and the 4-cycle state-square
     1-cochain `turnOrderCochain P Ea Eb s : Fin 4 → ℝ` on `HigherHomologyRDTBettiWall.cycleGraph 4`.
   - `turnOrderCochain_sum_eq_commutator`: exact discrete holonomy `∑ e, ω e = editCommutator P Ea Eb s`.
   - `turnOrderCochain_exact_iff_commute`: `IsExact (cycleGraph 4 _) ω ↔ P (Eb (Ea s)) = P (Ea (Eb s))`.
   - `turnOrderCochain_harmonic_energy_floor` & `turnOrderCochain_harmonic_energy_pos`: exact
     irreducible `DiscreteHodge` `L²` floor `(editCommutator P Ea Eb s)² / 4` (`> 0` whenever
     order-dependent!) and exact uniform-harmonic projection via `cycle_h1_harmonic_projection`.
   - `turnOrderCochain_linf_floor`: every potential `φ` incurs worst-edge error `≥ |comm| / 4`.
   - `no_bag_of_turns_additive_model`: rules out EVERY order-independent / bag-of-turns surrogate
     `M` (`M (Eb (Ea s)) = M (Ea (Eb s))`), with sharp minimax error floor `≥ |comm| / 2 > 0`.
   - `multiTurn_cycle_obstruction_general`: general `n`-turn loop holonomy `R = ∑ e : Fin n, ω e ≠ 0`
     forces irreducible `L²` floor `R² / n > 0` and `L∞` floor `|R| / n > 0`.

2. **Section 2 — Behavioral Basin Attractors, Contractive Snap-Back Law & Separatrix Flip:**
   - `IsContractiveBasin F x₀ r ρ` on any metric / pseudometric space `(X, dist)` of pattern
     probabilities or behavioral states.
   - `basin_self_invariant`, `exponential_basin_snapback` (`dist (F^[t] x) x₀ ≤ ρ^t * dist x x₀`),
     `basin_tendsto_attractor` (`F^[t] x → x₀`), and `basin_unique_fixed_point`.
   - `transient_vs_persistent_1d_motif`: sharp 1-D autoregressive motif-probability contrast —
     a step-1 transient nudge inside the basin snaps back exponentially (`γ^t |p₀ - p*| → 0`),
     whereas persistent steering shift `η` moves the asymptotic fixed point permanently by
     `η / (1 - γ)` (`p_t → p* + η / (1 - γ)`).
   - `two_basin_separatrix_flip`: crossing from basin `(x₀, r₀, ρ₀)` into disjoint basin
     `(x₁, r₁, ρ₁)` (`x₀ ≠ x₁`) permanently flips the asymptotic attractor, with an explicit finite
     horizon `T` after which trajectories stay separated by at least `dist x₀ x₁ / 2 > 0`.
   - `monotone_separatrix_dichotomy`: concrete 1-D motif-probability separatrix map on `ℝ`
     (`p₀ < s* < p₁`) proving the sharp basin boundary `p ≤ s* → p₀` vs. `s* < p → p₁`.

3. **Section 3 — Motif Equivalence Crystal & Micro-to-Macro Firewall Lifting:**
   - `IsDynamicallyLumpable`, `motifSystem`, `motifCausalAbstraction`: lifts any surjective
     dynamically lumpable motif quotient `π : X ↠ M` directly into `DeterministicSystem` and
     `SurjectiveCausalAbstraction`.
   - `lumpable_motif_sameDynamicRDT`: certifies `SameDynamicRDT X (motifSystem ...)` and identical
     complete-signature ranges via `DynamicRDTQuotientEquivalence.surjective_causalAbstraction_sameDynamicRDT`.
   - `micro_preservation_lifts_to_macro_sameDynamicRDT`: any two micro-grain systems `X, Y`
     admitting lumpable quotients onto the same macro motif system `M` satisfy `SameDynamicRDT X Y`
     and preserve every multi-turn intervention decision identically!
   - `gluReadoutSystem` & `lora_firewall_lifts_to_motif_crystal`: explicit bridge to
     `LoRAMergedCircuitInvariance.pearceMatrix_loraWd_firewall` — proving that a rank-`r` `W_down`
     LoRA with `Bᵀ *ᵥ v = 0` preserves BOTH the micro-grain Pearce bilinear circuit AND every
     dynamically lumpable macro motif transition graph (`SameDynamicRDT base adapted`) identically!

## Literature Attribution (`#469`, `#470`)

- **Prompt-order sensitivity & multi-turn behavioral attractors in LLMs:** Lu et al. (ACL 2022,
  `arXiv:2104.08786`, *Fantastically Ordered Prompts and Where to Find Them*), **Ko & Geiping**
  (Jun 2026, `arXiv:2606.30571`, *Attractor States Emerge in Multi-Turn LLM Conversations*).
- **Contractive dynamics, Markov lumpability & probabilistic bisimulation:** Banach contraction
  principle (`STANDARD_CLASSICAL`), Kemeny & Snell (1960), Larsen & Skou (1991).
- **Discrete Hodge path-dependence & LoRA/Pearce circuit invariance:** `DiscreteHodge`,
  `HigherHomologyRDTBettiWall`, `DynamicRDTQuotientEquivalence`, `LoRAMergedCircuitInvariance`.
- **ATLAS Lean 4 Contribution (`CONVERGENT_PRIOR_ART` → `GENUINELY_NOVEL` in Lean 4):**
  Self-contained `0 sorry` Lean 4 unification linking multi-turn context-edit non-commutativity to
  `DiscreteHodge` 4-cycle harmonic energy floors, contractive behavioral basin snap-back vs.
  separatrix flips, and micro-to-macro LoRA firewall lifting onto `SameDynamicRDT`.

Extent: pure `NO DATA` / `law` (arbitrary behavioral state spaces, arbitrary metric spaces,
arbitrary deterministic doctrines/systems, arbitrary matrix dimensions, and symbolic parameters;
zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.BehavioralAttractorsAndMotifAlgebra

open scoped BigOperators
open Finset Filter Topology Matrix
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open EconomicNetworks.Hodge.DiscreteHodge
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
open AtlasWhitebox.Descent.MechanicsInhabitant
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open SequenceOptim.Editing.LoRAMergedCircuitInvariance

noncomputable section

/-! ## Section 1: Multi-Turn Context-Edit Non-Commutativity & Macro 2-Face Hodge Curl -/

section MultiTurnHodgeCurl

/-- Order-dependence commutator `P(E_b(E_a(s))) - P(E_a(E_b(s)))` of two context-edit operators
`E_a, E_b` measured by pattern-probability readout `P : S → ℝ` at state `s`. -/
def editCommutator {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S) : ℝ :=
  P (Eb (Ea s)) - P (Ea (Eb s))

/-- The 4-edge behavioral state-square 1-cochain on `cycleGraph 4` tracking incremental readout
shifts around `s → E_a(s) → E_b(E_a(s)) || E_a(E_b(s)) → E_b(s) → s`. -/
def turnOrderCochain {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S) : Fin 4 → ℝ :=
  ![P (Ea s) - P s, P (Eb (Ea s)) - P (Ea s), P (Eb s) - P (Ea (Eb s)), P s - P (Eb s)]

/-- **Exact 4-Cycle Holonomy Identity:**
the cycle sum of `turnOrderCochain` equals `editCommutator P Ea Eb s` identically! -/
theorem turnOrderCochain_sum_eq_commutator {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S) :
    ∑ e : Fin 4, turnOrderCochain P Ea Eb s e = editCommutator P Ea Eb s := by
  rw [Fin.sum_univ_four]
  simp [turnOrderCochain, editCommutator]
  ring

/-- **Exactness-iff-Commutativity Theorem (`HigherHomologyRDTBettiWall` Bridge):**
`turnOrderCochain P Ea Eb s` is an exact coboundary on `cycleGraph 4` **if and only if**
the context edits commute on readout `P` (`P(E_b(E_a(s))) = P(E_a(E_b(s)))`)! -/
theorem turnOrderCochain_exact_iff_commute {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S) :
    IsExact (cycleGraph 4 (by omega)) (turnOrderCochain P Ea Eb s) ↔
      P (Eb (Ea s)) = P (Ea (Eb s)) := by
  rw [cycle_h1_exact_iff_sum_zero (by omega), turnOrderCochain_sum_eq_commutator]
  unfold editCommutator
  exact sub_eq_zero

/-- **Irreducible Macro 2-Face `L²` Hodge Energy Floor (`DiscreteHodge` Bridge):**
for EVERY 0-cochain potential `φ : Fin 4 → ℝ`,
`(editCommutator P Ea Eb s)² / 4 ≤ ∑ e, (turnOrderCochain P Ea Eb s e - d0 φ e)²`,
strictly positive whenever `P(E_b(E_a(s))) ≠ P(E_a(E_b(s)))`, and attained exactly by the uniform
harmonic projection! -/
theorem turnOrderCochain_harmonic_energy_floor {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S) :
    (∀ φ : Fin 4 → ℝ,
      (editCommutator P Ea Eb s) ^ 2 / 4 ≤
        ∑ e : Fin 4, (turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e) ^ 2) ∧
      ∃ φ : Fin 4 → ℝ,
        ∑ e : Fin 4, (turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e) ^ 2 =
          (editCommutator P Ea Eb s) ^ 2 / 4 := by
  constructor
  · intro φ
    have h := cycle_h1_harmonic_energy_floor (by omega : 0 < 4) (turnOrderCochain P Ea Eb s) φ
    rw [turnOrderCochain_sum_eq_commutator] at h
    norm_num at h
    exact h
  · obtain ⟨φ, _, heq⟩ := cycle_h1_harmonic_projection (by omega : 0 < 4) (turnOrderCochain P Ea Eb s)
    rw [turnOrderCochain_sum_eq_commutator] at heq
    norm_num at heq
    exact ⟨φ, heq⟩

/-- **Strict Positivity of Macro Hodge Obstruction Under Order-Dependence:** -/
theorem turnOrderCochain_harmonic_energy_pos {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S)
    (hnc : P (Eb (Ea s)) ≠ P (Ea (Eb s))) (φ : Fin 4 → ℝ) :
    0 < ∑ e : Fin 4, (turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e) ^ 2 := by
  have hfl := (turnOrderCochain_harmonic_energy_floor P Ea Eb s).1 φ
  have hcomm_ne : editCommutator P Ea Eb s ≠ 0 := sub_ne_zero.mpr hnc
  have hpos : 0 < (editCommutator P Ea Eb s) ^ 2 / 4 := by positivity
  linarith

/-- **Worst-Edge `L∞` Macro Hodge Floor (`|comm| / 4`):**
for every 0-cochain potential `φ`, some edge of the state square has residual at least
`|editCommutator P Ea Eb s| / 4`! -/
theorem turnOrderCochain_linf_floor {S : Type*} (P : S → ℝ) (Ea Eb : S → S) (s : S)
    (φ : Fin 4 → ℝ) :
    ∃ e : Fin 4,
      |editCommutator P Ea Eb s| / 4 ≤
        |turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e| := by
  by_contra hall
  have hlt : ∀ e : Fin 4,
      |turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e| <
        |editCommutator P Ea Eb s| / 4 := fun e =>
    lt_of_not_ge fun hge => hall ⟨e, hge⟩
  have hsum : ∑ e : Fin 4, (turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e) =
      editCommutator P Ea Eb s := by
    rw [Finset.sum_sub_distrib, turnOrderCochain_sum_eq_commutator,
      cycle_d0_sum_zero (by omega : 0 < 4) φ, sub_zero]
  have habs_le : |editCommutator P Ea Eb s| ≤
      ∑ e : Fin 4, |turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e| := by
    rw [← hsum]
    exact Finset.abs_sum_le_sum_abs _ _
  have hstrict :
      ∑ e : Fin 4, |turnOrderCochain P Ea Eb s e - d0 (cycleGraph 4 (by omega)) φ e| <
        ∑ _ : Fin 4, |editCommutator P Ea Eb s| / 4 :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun e _ => hlt e
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hstrict
  linarith

/-- **No Order-Independent / Bag-of-Turns Additive Model:**
if `P(E_b(E_a(s))) ≠ P(E_a(E_b(s)))`, then EVERY order-independent surrogate `M : S → ℝ`
(`M(E_b(E_a(s))) = M(E_a(E_b(s)))`, including every bag-of-turns additive model
`M(E_k(x)) = M(x) + δ_k`) incurs worst-case error at least `|editCommutator P Ea Eb s| / 2 > 0`! -/
theorem no_bag_of_turns_additive_model {S : Type*} (P M : S → ℝ) (Ea Eb : S → S) (s : S)
    (hcommM : M (Eb (Ea s)) = M (Ea (Eb s))) :
    |editCommutator P Ea Eb s| / 2 ≤
      max |P (Eb (Ea s)) - M (Eb (Ea s))| |P (Ea (Eb s)) - M (Ea (Eb s))| := by
  have htri : |editCommutator P Ea Eb s| ≤
      |P (Eb (Ea s)) - M (Eb (Ea s))| + |P (Ea (Eb s)) - M (Ea (Eb s))| := by
    unfold editCommutator
    have hrew : P (Eb (Ea s)) - P (Ea (Eb s)) =
        (P (Eb (Ea s)) - M (Eb (Ea s))) - (P (Ea (Eb s)) - M (Ea (Eb s))) := by
      rw [hcommM]; ring
    rw [hrew]
    exact abs_sub _ _
  have h1 := le_max_left |P (Eb (Ea s)) - M (Eb (Ea s))| |P (Ea (Eb s)) - M (Ea (Eb s))|
  have h2 := le_max_right |P (Eb (Ea s)) - M (Eb (Ea s))| |P (Ea (Eb s)) - M (Ea (Eb s))|
  linarith

/-- **General `n`-Turn Loop Holonomy Obstruction (`DiscreteHodge` × `HigherHomologyRDTBettiWall`):**
any `n`-step cyclic edit sequence (`n ≥ 1`) with nonzero path holonomy `R = ∑ e : Fin n, ω e`
cannot be exact (`¬ IsExact`) and pays irreducible `L²` floor `R² / n` and `L∞` floor `|R| / n`! -/
theorem multiTurn_cycle_obstruction_general {n : ℕ} (hn : 0 < n) (ω : Fin n → ℝ)
    (hR : ∑ e : Fin n, ω e ≠ 0) :
    ¬ IsExact (cycleGraph n hn) ω ∧
      (∀ φ : Fin n → ℝ,
        0 < (∑ e : Fin n, ω e) ^ 2 / (n : ℝ) ∧
        (∑ e : Fin n, ω e) ^ 2 / (n : ℝ) ≤
          ∑ e : Fin n, (ω e - d0 (cycleGraph n hn) φ e) ^ 2 ∧
        ∃ e : Fin n, |∑ j : Fin n, ω j| / (n : ℝ) ≤ |ω e - d0 (cycleGraph n hn) φ e|) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  refine ⟨mt (cycle_h1_exact_iff_sum_zero hn ω).mp hR, fun φ => ?_⟩
  refine ⟨by positivity, cycle_h1_harmonic_energy_floor hn ω φ, ?_⟩
  by_contra hall
  have hlt : ∀ e : Fin n, |ω e - d0 (cycleGraph n hn) φ e| < |∑ j : Fin n, ω j| / (n : ℝ) :=
    fun e => lt_of_not_ge fun hge => hall ⟨e, hge⟩
  have hsum : ∑ e : Fin n, (ω e - d0 (cycleGraph n hn) φ e) = ∑ j : Fin n, ω j := by
    rw [Finset.sum_sub_distrib, cycle_d0_sum_zero hn φ, sub_zero]
  have habs_le : |∑ j : Fin n, ω j| ≤ ∑ e : Fin n, |ω e - d0 (cycleGraph n hn) φ e| := by
    rw [← hsum]
    exact Finset.abs_sum_le_sum_abs _ _
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  have hstrict : ∑ e : Fin n, |ω e - d0 (cycleGraph n hn) φ e| <
      ∑ _ : Fin n, |∑ j : Fin n, ω j| / (n : ℝ) :=
    Finset.sum_lt_sum_of_nonempty hne fun e _ => hlt e
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hstrict
  rw [mul_div_cancel₀ _ hn_pos.ne'] at hstrict
  linarith

end MultiTurnHodgeCurl

/-! ## Section 2: Behavioral Basin Attractors, Contractive Snap-Back Law & Separatrix Flip -/

section BehavioralBasinAttractors

/-- A contractive behavioral basin around fixed-point motif `x₀` of radius `r > 0` and contraction
rate `0 ≤ ρ < 1` on a metric / pseudometric space `(X, dist)`. -/
structure IsContractiveBasin {X : Type*} [PseudoMetricSpace X] (F : X → X) (x₀ : X) (r ρ : ℝ) :
    Prop where
  fix : F x₀ = x₀
  r_pos : 0 < r
  rho_nonneg : 0 ≤ ρ
  rho_lt_one : ρ < 1
  contr : ∀ x : X, dist x x₀ ≤ r → dist (F x) x₀ ≤ ρ * dist x x₀

/-- **Basin Self-Invariance:**
every trajectory initialized inside the closed basin ball `dist x x₀ ≤ r` remains inside it for
all future steps `t : ℕ`! -/
theorem basin_self_invariant {X : Type*} [PseudoMetricSpace X] {F : X → X} {x₀ : X} {r ρ : ℝ}
    (hb : IsContractiveBasin F x₀ r ρ) {x : X} (hx : dist x x₀ ≤ r) (t : ℕ) :
    dist (F^[t] x) x₀ ≤ r := by
  induction t with
  | zero => simpa using hx
  | succ t ih =>
    rw [Function.iterate_succ_apply']
    have h1 := hb.contr (F^[t] x) ih
    have h2 : ρ * dist (F^[t] x) x₀ ≤ 1 * dist (F^[t] x) x₀ :=
      mul_le_mul_of_nonneg_right hb.rho_lt_one.le dist_nonneg
    linarith

/-- **Exact Exponential Basin Snap-Back Law:**
for EVERY initial perturbation `x` within basin radius `r` and EVERY step `t : ℕ`,
`dist (F^[t] x) x₀ ≤ ρ ^ t * dist x x₀`! -/
theorem exponential_basin_snapback {X : Type*} [PseudoMetricSpace X] {F : X → X} {x₀ : X}
    {r ρ : ℝ} (hb : IsContractiveBasin F x₀ r ρ) {x : X} (hx : dist x x₀ ≤ r) (t : ℕ) :
    dist (F^[t] x) x₀ ≤ ρ ^ t * dist x x₀ := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Function.iterate_succ_apply', pow_succ']
    have hstay := basin_self_invariant hb hx t
    have hstep := hb.contr (F^[t] x) hstay
    have hmul := mul_le_mul_of_nonneg_left ih hb.rho_nonneg
    linarith

/-- **Asymptotic Basin Snap-Back Convergence (`F^[t] x → x₀`):** -/
theorem basin_tendsto_attractor {X : Type*} [PseudoMetricSpace X] {F : X → X} {x₀ : X} {r ρ : ℝ}
    (hb : IsContractiveBasin F x₀ r ρ) {x : X} (hx : dist x x₀ ≤ r) :
    Filter.Tendsto (fun t : ℕ => F^[t] x) Filter.atTop (nhds x₀) := by
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun _ => dist_nonneg) (exponential_basin_snapback hb hx) ?_
  have hpow : Filter.Tendsto (fun t : ℕ => ρ ^ t) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hb.rho_nonneg hb.rho_lt_one
  simpa using hpow.mul_const (dist x x₀)

/-- **Uniqueness of the Attractor Fixed Point Inside Its Basin:** -/
theorem basin_unique_fixed_point {X : Type*} [MetricSpace X] {F : X → X} {x₀ : X} {r ρ : ℝ}
    (hb : IsContractiveBasin F x₀ r ρ) {y : X} (hy : dist y x₀ ≤ r) (hfix : F y = y) :
    y = x₀ := by
  have hstep := hb.contr y hy
  rw [hfix] at hstep
  have hle : (1 - ρ) * dist y x₀ ≤ 0 := by linarith
  have h1ρ : 0 < 1 - ρ := sub_pos.mpr hb.rho_lt_one
  have hd0 : dist y x₀ ≤ 0 := nonpos_of_mul_nonpos_right hle h1ρ
  exact dist_le_zero.mp hd0

/-- **Two-Basin Separatrix Crossing Permanently Flips the Asymptotic Attractor:**
if `F` has two contractive basins around distinct attractors `x₀ ≠ x₁`, then any state `x` inside
basin 0 snaps back to `x₀` while any state `x'` pushed across the separatrix into basin 1 snaps
to `x₁` — and there exists a finite horizon `T` after which `dist (F^[t] x) (F^[t] x') ≥ dist x₀ x₁ / 2 > 0`
for ALL `t ≥ T`! -/
theorem two_basin_separatrix_flip {X : Type*} [MetricSpace X] {F : X → X}
    {x₀ x₁ : X} {r₀ r₁ ρ₀ ρ₁ : ℝ} (hne : x₀ ≠ x₁)
    (hb₀ : IsContractiveBasin F x₀ r₀ ρ₀) (hb₁ : IsContractiveBasin F x₁ r₁ ρ₁)
    {x x' : X} (hx : dist x x₀ ≤ r₀) (hx' : dist x' x₁ ≤ r₁) :
    Filter.Tendsto (fun t : ℕ => F^[t] x) Filter.atTop (nhds x₀) ∧
      Filter.Tendsto (fun t : ℕ => F^[t] x') Filter.atTop (nhds x₁) ∧
      ∃ T : ℕ, ∀ t ≥ T, dist x₀ x₁ / 2 ≤ dist (F^[t] x) (F^[t] x') := by
  have ht₀ := basin_tendsto_attractor hb₀ hx
  have ht₁ := basin_tendsto_attractor hb₁ hx'
  refine ⟨ht₀, ht₁, ?_⟩
  have hd_pos : 0 < dist x₀ x₁ := dist_pos.mpr hne
  have hε : 0 < dist x₀ x₁ / 4 := by linarith
  have h0_ev := (Metric.tendsto_atTop.mp ht₀) (dist x₀ x₁ / 4) hε
  have h1_ev := (Metric.tendsto_atTop.mp ht₁) (dist x₀ x₁ / 4) hε
  obtain ⟨T₀, hT₀⟩ := h0_ev
  obtain ⟨T₁, hT₁⟩ := h1_ev
  refine ⟨max T₀ T₁, fun t ht => ?_⟩
  have h0t : dist (F^[t] x) x₀ < dist x₀ x₁ / 4 := hT₀ t (le_trans (le_max_left _ _) ht)
  have h1t : dist (F^[t] x') x₁ < dist x₀ x₁ / 4 := hT₁ t (le_trans (le_max_right _ _) ht)
  have htri1 : dist x₀ x₁ ≤ dist x₀ (F^[t] x) + dist (F^[t] x) x₁ := dist_triangle _ _ _
  have htri2 : dist (F^[t] x) x₁ ≤ dist (F^[t] x) (F^[t] x') + dist (F^[t] x') x₁ :=
    dist_triangle _ _ _
  rw [dist_comm x₀ (F^[t] x)] at htri1
  linarith

/-- 1-D affine autoregressive motif self-conditioning dynamics `p_{t+1} = (1 - γ) p* + γ p_t + η`
with persistence `γ ∈ [0, 1)` and persistent steering drive `η`. -/
def affineMotifStep (pStar γ η : ℝ) (p : ℝ) : ℝ :=
  (1 - γ) * pStar + γ * p + η

/-- **Exact Closed-Form Trajectory of 1-D Motif Dynamics (Transient Nudge vs. Persistent Shift):**
for `0 ≤ γ < 1`, starting from any `p₀`:
1. With `η = 0` (step-1 transient nudge only), `p_t - p* = γ^t (p₀ - p*) → 0` (exponential snap-back!);
2. With persistent steering `η`, the asymptotic attractor shifts permanently to
   `p_∞(η) = p* + η / (1 - γ)`, with exact decay `p_t - p_∞(η) = γ^t (p₀ - p_∞(η)) → 0`! -/
theorem transient_vs_persistent_1d_motif (pStar γ η p₀ : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) :
    let pInf := pStar + η / (1 - γ)
    (∀ t : ℕ, (affineMotifStep pStar γ η)^[t] p₀ - pInf = γ ^ t * (p₀ - pInf)) ∧
      Filter.Tendsto (fun t : ℕ => (affineMotifStep pStar γ η)^[t] p₀) Filter.atTop (nhds pInf) ∧
      Filter.Tendsto (fun t : ℕ => (affineMotifStep pStar γ 0)^[t] p₀) Filter.atTop (nhds pStar) := by
  intro pInf
  have h1γ : 1 - γ ≠ 0 := (sub_pos.mpr hγ1).ne'
  have hiter : ∀ t : ℕ, (affineMotifStep pStar γ η)^[t] p₀ - pInf = γ ^ t * (p₀ - pInf) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      rw [Function.iterate_succ_apply', pow_succ']
      change (1 - γ) * pStar + γ * (affineMotifStep pStar γ η)^[t] p₀ + η - pInf =
        γ * γ ^ t * (p₀ - pInf)
      have hstep :
          (1 - γ) * pStar + γ * (affineMotifStep pStar γ η)^[t] p₀ + η - pInf =
            γ * ((affineMotifStep pStar γ η)^[t] p₀ - pInf) := by
        dsimp only [pInf]
        field_simp [h1γ]
        ring
      rw [hstep, ih, mul_assoc]
  have htend : Filter.Tendsto (fun t : ℕ => (affineMotifStep pStar γ η)^[t] p₀)
      Filter.atTop (nhds pInf) := by
    rw [tendsto_iff_dist_tendsto_zero]
    have hdist : ∀ t : ℕ, dist ((affineMotifStep pStar γ η)^[t] p₀) pInf =
        γ ^ t * |p₀ - pInf| := fun t => by
      rw [Real.dist_eq, hiter t, abs_mul, abs_pow, abs_of_nonneg hγ0]
    simp_rw [hdist]
    have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hγ0 hγ1
    simpa using hpow.mul_const |p₀ - pInf|
  have htend0 : Filter.Tendsto (fun t : ℕ => (affineMotifStep pStar γ 0)^[t] p₀)
      Filter.atTop (nhds pStar) := by
    have hiter0 : ∀ t : ℕ, (affineMotifStep pStar γ 0)^[t] p₀ - pStar = γ ^ t * (p₀ - pStar) := by
      intro t
      induction t with
      | zero => simp
      | succ t ih =>
        rw [Function.iterate_succ_apply', pow_succ']
        change (1 - γ) * pStar + γ * (affineMotifStep pStar γ 0)^[t] p₀ + 0 - pStar =
          γ * γ ^ t * (p₀ - pStar)
        have hstep : (1 - γ) * pStar + γ * (affineMotifStep pStar γ 0)^[t] p₀ + 0 - pStar =
            γ * ((affineMotifStep pStar γ 0)^[t] p₀ - pStar) := by ring
        rw [hstep, ih, mul_assoc]
    rw [tendsto_iff_dist_tendsto_zero]
    have hdist : ∀ t : ℕ, dist ((affineMotifStep pStar γ 0)^[t] p₀) pStar =
        γ ^ t * |p₀ - pStar| := fun t => by
      rw [Real.dist_eq, hiter0 t, abs_mul, abs_pow, abs_of_nonneg hγ0]
    simp_rw [hdist]
    have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one hγ0 hγ1
    simpa using hpow.mul_const |p₀ - pStar|
  exact ⟨hiter, htend, htend0⟩

/-- Concrete 1-D two-basin separatrix map `F_sep` splitting `ℝ` sharply at separatrix `s*` between
motifs `p₀ < s* < p₁` with contraction rate `0 ≤ ρ < 1`. -/
def separatrixMotifMap (p₀ sStar p₁ ρ : ℝ) (p : ℝ) : ℝ :=
  if p ≤ sStar then p₀ + ρ * (p - p₀) else p₁ + ρ * (p - p₁)

/-- **Sharp 1-D Separatrix Basin Dichotomy:**
for ANY `p₀ < s* < p₁` and `0 ≤ ρ < 1`:
- EVERY `p ≤ s*` stays `≤ s*` and snaps back exponentially to `p₀`;
- EVERY `s* < p` stays `> s*` and snaps exponentially to `p₁`! -/
theorem monotone_separatrix_dichotomy {p₀ sStar p₁ ρ : ℝ}
    (h0 : p₀ < sStar) (h1 : sStar < p₁) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) :
    (∀ p : ℝ, p ≤ sStar →
      Filter.Tendsto (fun t : ℕ => (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p)
        Filter.atTop (nhds p₀)) ∧
    (∀ p : ℝ, sStar < p →
      Filter.Tendsto (fun t : ℕ => (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p)
        Filter.atTop (nhds p₁)) := by
  constructor
  · intro p hp
    have hstay : ∀ t : ℕ, (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p ≤ sStar ∧
        (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p - p₀ = ρ ^ t * (p - p₀) := by
      intro t
      induction t with
      | zero => exact ⟨hp, by simp⟩
      | succ t ih =>
        rw [Function.iterate_succ_apply', separatrixMotifMap, if_pos ih.1]
        refine ⟨by nlinarith, ?_⟩
        rw [pow_succ', ih.2]; ring
    rw [tendsto_iff_dist_tendsto_zero]
    have hdist : ∀ t : ℕ, dist ((separatrixMotifMap p₀ sStar p₁ ρ)^[t] p) p₀ =
        ρ ^ t * |p - p₀| := fun t => by
      rw [Real.dist_eq, (hstay t).2, abs_mul, abs_pow, abs_of_nonneg hρ0]
    simp_rw [hdist]
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1).mul_const |p - p₀|
  · intro p hp
    have hstay : ∀ t : ℕ, sStar < (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p ∧
        (separatrixMotifMap p₀ sStar p₁ ρ)^[t] p - p₁ = ρ ^ t * (p - p₁) := by
      intro t
      induction t with
      | zero => exact ⟨hp, by simp⟩
      | succ t ih =>
        rw [Function.iterate_succ_apply', separatrixMotifMap, if_neg (not_le.mpr ih.1)]
        refine ⟨by nlinarith, ?_⟩
        rw [pow_succ', ih.2]; ring
    rw [tendsto_iff_dist_tendsto_zero]
    have hdist : ∀ t : ℕ, dist ((separatrixMotifMap p₀ sStar p₁ ρ)^[t] p) p₁ =
        ρ ^ t * |p - p₁| := fun t => by
      rw [Real.dist_eq, (hstay t).2, abs_mul, abs_pow, abs_of_nonneg hρ0]
    simp_rw [hdist]
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ1).mul_const |p - p₁|

end BehavioralBasinAttractors

/-! ## Section 3: Motif Equivalence Crystal & Micro-to-Macro Firewall Lifting -/

section MotifCrystalAndFirewallLifting

universe uSem uS uS' uM

/-- A colorwise surjective map `π : X.State → M` is **dynamically lumpable** onto motif readout
`obs_M` and motif transition operator `eval_M` when both immediate observations and every admitted
intervention transition factor cleanly through `π`. -/
structure IsDynamicallyLumpable
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (M : D.Color → Type uM)
    (π : ∀ c : D.Color, X.State c → M c)
    (obsM : ∀ {c : D.Color} (i : O.Name c), M c → O.Value i)
    (evalM : ∀ {c : D.Color} (a : G.Generator c), M c → D.Outcome M a.1) : Prop where
  surjective : ∀ c : D.Color, Function.Surjective (π c)
  obs_factors : ∀ {c : D.Color} (i : O.Name c) (x : X.State c), X.observe i x = obsM i (π c x)
  eval_factors : ∀ {c : D.Color} (a : G.Generator c) (x : X.State c),
    OutcomeDoctrine.Outcome.map π (X.evaluate a x) = evalM a (π c x)

/-- The macro motif `DeterministicSystem` induced by motif readout `obsM` and transition `evalM`. -/
def motifSystem
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (M : D.Color → Type uM)
    (obsM : ∀ {c : D.Color} (i : O.Name c), M c → O.Value i)
    (evalM : ∀ {c : D.Color} (a : G.Generator c), M c → D.Outcome M a.1) :
    DeterministicSystem.{uSem, uM, uSem} D G O where
  State := M
  observe := fun i m => obsM i m
  evaluate := fun a m => evalM a m

/-- Every dynamically lumpable motif quotient `π : X ↠ M` defines a `SurjectiveCausalAbstraction`
from `X` onto `motifSystem M obsM evalM`. -/
def motifCausalAbstraction
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {M : D.Color → Type uM} {π : ∀ c : D.Color, X.State c → M c}
    {obsM : ∀ {c : D.Color} (i : O.Name c), M c → O.Value i}
    {evalM : ∀ {c : D.Color} (a : G.Generator c), M c → D.Outcome M a.1}
    (hlump : IsDynamicallyLumpable X M π obsM evalM) :
    SurjectiveCausalAbstraction X (motifSystem M obsM evalM) where
  align := π
  obs_faithful := fun i x => (hlump.obs_factors i x).symm
  interchange_commute := fun a x => hlump.eval_factors a x
  surjective := hlump.surjective

/-- **Dynamical Lumpability Certifies Macro Motif `SameDynamicRDT`:**
for every dynamically lumpable motif quotient `π : X ↠ M`, `X` and `motifSystem M obsM evalM`
have canonically isomorphic Dynamical RDT crystals and identical complete-signature ranges! -/
theorem lumpable_motif_sameDynamicRDT
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {M : D.Color → Type uM} {π : ∀ c : D.Color, X.State c → M c}
    {obsM : ∀ {c : D.Color} (i : O.Name c), M c → O.Value i}
    {evalM : ∀ {c : D.Color} (a : G.Generator c), M c → D.Outcome M a.1}
    (hlump : IsDynamicallyLumpable X M π obsM evalM) :
    SameDynamicRDT X (motifSystem M obsM evalM) ∧
      ∀ c : D.Color,
        Set.range (completeSignature X c) =
          Set.range (completeSignature (motifSystem M obsM evalM) c) :=
  surjective_causalAbstraction_sameDynamicRDT (motifCausalAbstraction hlump)

/-- **Micro-to-Macro Preservation Lifting Theorem (`SameDynamicRDT` Lifting):**
if a base system `X` and an adapted/steered system `Y` BOTH factor via dynamically lumpable
quotients onto the same macro motif transition graph `M`, then:
1. `SameDynamicRDT X Y` (canonical crystal isomorphism between `X` and `Y`);
2. Identical complete `𝒢`-intervention signature ranges across `X`, `Y`, and `M`! -/
theorem micro_preservation_lifts_to_macro_sameDynamicRDT
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    {X : DeterministicSystem.{uSem, uS, uSem} D G O}
    {Y : DeterministicSystem.{uSem, uS', uSem} D G O}
    {M : D.Color → Type uM}
    {πX : ∀ c : D.Color, X.State c → M c} {πY : ∀ c : D.Color, Y.State c → M c}
    {obsM : ∀ {c : D.Color} (i : O.Name c), M c → O.Value i}
    {evalM : ∀ {c : D.Color} (a : G.Generator c), M c → D.Outcome M a.1}
    (hlX : IsDynamicallyLumpable X M πX obsM evalM)
    (hlY : IsDynamicallyLumpable Y M πY obsM evalM) :
    SameDynamicRDT X Y ∧
      ∀ c : D.Color, Set.range (completeSignature X c) = Set.range (completeSignature Y c) := by
  have hXM := lumpable_motif_sameDynamicRDT hlX
  have hYM := lumpable_motif_sameDynamicRDT hlY
  refine ⟨sameDynamicRDT_trans hXM.1 (sameDynamicRDT_symm hYM.1), fun c => ?_⟩
  exact (hXM.2 c).trans (hYM.2 c).symm

/-- Concrete single-color GLU readout deterministic system on `Fin n → ℝ` under additive residual
context edits `x ↦ x + δ` and binary threshold observation `τ < v ⬝ᵥ gluMatrix ψ Wg Wu Wd x`. -/
def gluReadoutSystem {m n p : ℕ} (ψ : ℝ → ℝ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (τ : ℝ) :
    DeterministicSystem (residualDoctrine (Fin n → ℝ))
      (allWritesRoster (Fin n → ℝ)) (signObservation (Fin n → ℝ)) where
  State := fun _ => Fin n → ℝ
  observe := fun _ x =>
    @decide (τ < dotProduct v (gluMatrix ψ Wg Wu Wd x)) (Classical.propDecidable _)
  evaluate := fun {_} a x =>
    let δ : Fin n → ℝ := a.1
    OutcomeDoctrine.Outcome.live () () (x + δ)

/-- **White-Box LoRA Firewall Lifts to Macro Motif Equivalence Crystal (`LoRAMergedCircuitInvariance` ×
`DynamicRDTQuotientEquivalence` Bridge):**
for ANY rank-`r` `W_down` LoRA `(scale, B, A)` satisfying the White-Box LoRA Firewall
`Bᵀ *ᵥ v = 0`:
1. The symmetric Pearce bilinear operator `pearceMatrix` is identically preserved;
2. Every dynamically lumpable motif quotient `π` of the base GLU system remains dynamically
   lumpable onto the EXACT same macro motif system `M` after LoRA merging;
3. The base and LoRA-merged systems satisfy **`SameDynamicRDT baseSystem adaptedSystem`** and
   realize identical complete multi-turn intervention signature ranges! -/
theorem lora_firewall_lifts_to_motif_crystal {m n p r : ℕ}
    (ψ : ℝ → ℝ) (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) (τ : ℝ)
    {M : (residualDoctrine (Fin n → ℝ)).Color → Type}
    {π : ∀ c, (gluReadoutSystem ψ Wg Wu Wd v τ).State c → M c}
    {obsM : ∀ {c} (i : (signObservation (Fin n → ℝ)).Name c),
      M c → (signObservation (Fin n → ℝ)).Value i}
    {evalM : ∀ {c} (a : (allWritesRoster (Fin n → ℝ)).Generator c),
      M c → (residualDoctrine (Fin n → ℝ)).Outcome M a.1}
    (hlump : IsDynamicallyLumpable (gluReadoutSystem ψ Wg Wu Wd v τ) M π obsM evalM) :
    let baseSys := gluReadoutSystem ψ Wg Wu Wd v τ
    let adaptedSys := gluReadoutSystem ψ Wg Wu (loraMerged Wd scale B A) v τ
    pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v ∧
      IsDynamicallyLumpable adaptedSys M π obsM evalM ∧
      SameDynamicRDT baseSys adaptedSys ∧
      (∀ c, Set.range (completeSignature baseSys c) = Set.range (completeSignature adaptedSys c)) := by
  intro baseSys adaptedSys
  have hfw := pearceMatrix_loraWd_firewall Wg Wu Wd scale B A hker
  have hlump_adapted : IsDynamicallyLumpable adaptedSys M π obsM evalM := {
    surjective := hlump.surjective
    obs_factors := fun {c} i x => by
      have hread : dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x) =
          dotProduct v (gluMatrix ψ Wg Wu Wd x) := hfw.2.1 ψ x
      have hobs_eq : adaptedSys.observe i x = baseSys.observe i x := by
        dsimp only [adaptedSys, baseSys, gluReadoutSystem]
        simp only [hread]
      rw [hobs_eq]
      exact hlump.obs_factors i x
    eval_factors := fun {c} a x => hlump.eval_factors a x
  }
  have hlift := micro_preservation_lifts_to_macro_sameDynamicRDT hlump hlump_adapted
  exact ⟨hfw.1, hlump_adapted, hlift.1, hlift.2⟩

end MotifCrystalAndFirewallLifting

end

end AtlasWhitebox.Emergence.BehavioralAttractorsAndMotifAlgebra
