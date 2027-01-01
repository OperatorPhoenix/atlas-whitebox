import Mathlib
import EconomicNetworks.Hodge.DiscreteHodge.WeightedHodgeDecomposition
import AtlasWhitebox.RDT.SubcomplexExcisionAccessibilityAndNerveDiscrepancy

/-!
# Pulse-Wave Grain Duality, Concurrent-Stream Interference, Frustration & Hodge Cycle Holonomy

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization reconciling single-pulse (`N = 1`), concurrent-stream
(`N ≥ 2`), and coarse-grained wave views on a chart/transition complex as exact grain pushforwards
of one object:

1. **Micro-to-Macro Pulse-Wave Pushforward & Interference (`PW1`):**
   - `aggregateWave` (`∑ i ∈ S, π i`) and `totalPulseLoad` (`∑ i ∈ S, ‖π i‖`).
   - `aligned_pulses_constructive_load_eq`: aligned nonnegative pulses satisfy exact constructive
     equality `‖aggregateWave S π‖ = totalPulseLoad S π` (no internal cancellation).
   - `paralysis_vs_calm_same_zero_wave_opposite_load`: opposing pulses `(M • v, (-M) • v)` and
     calm zero pulses `(0, 0)` produce the identical zero net wave `0`, yet strictly diverge in
     total load (`0 < 2 * M`), budget consumption, and breach of any threshold `T < 2 * M`.
2. **Cross-Stream Shared-Budget Contention (`PW2`):**
   - `budgetAvailableEdge`: edges affordable within `B - B_halt`.
   - `shared_budget_contention_shrinks_available`: spending `ΔB > 0` on one stream strictly shrinks
     `budgetAvailableEdge` for concurrent streams even on completely disjoint edges.
3. **Joint-vs-Pairwise Stream Coherence Split at `N = 2` vs. `N ≥ 3` (`PW3`):**
   - `two_stream_pairwise_implies_joint`: on `Fin 2`, pairwise consistency implies joint global
     consistency.
   - `three_stream_pairwise_consistent_globally_frustrated`: on `Fin 3`, symmetric inequality is
     pairwise satisfiable on every edge yet admits zero global Boolean assignments (`H¹` frustration).
4. **Weighted Hodge Wave Decomposition & Gauge-Invariant Cycle Holonomy (`PW4`):**
   - `pulse_ensemble_hodge_wave_split`: composes with `WeightedHodgeDecomposition.hodge_decomposition`
     to split any `N`-pulse aggregate 1-cochain wave `∑ π_i` orthogonally into gradient discharge
     `d0 G φ` plus divergence-free circulating wave `h` with exact Pythagorean energy split.
   - `cost_potential_telescopes_on_closed_cycle` & `nonneg_dissipation_implies_cyclic_budget_bound`:
     under `C(a, b) = D_diss(a, b) - (Φ a - Φ b)`, potential differences telescope identically to
     `0` on every closed cycle, proving gauge-invariance of loop holonomy `∑ C = ∑ D_diss` and the
     Cyclic Budget Bound (`0 ≤ D_diss ⇒ 0 ≤ ∑ C`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.PulseWaveGrainDualityAndInterference

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.DiscreteHodge

/-! ## Section 1: Micro-to-Macro Pulse-Wave Pushforward & Interference (`PW1`) -/

/-- Coarse-grained aggregate wave field produced by a finite ensemble `S` of concurrent pulses. -/
def aggregateWave {ι E : Type*} [AddCommMonoid E] (S : Finset ι) (π : ι → E) : E :=
  ∑ i ∈ S, π i

/-- Total pulse load (sum of individual pulse magnitudes / budget demand) of ensemble `S`. -/
def totalPulseLoad {ι E : Type*} [NormedAddCommGroup E] (S : Finset ι) (π : ι → E) : ℝ :=
  ∑ i ∈ S, ‖π i‖

/-- Net wave magnitude never exceeds total pulse load (credits Mathlib `norm_sum_le`). -/
theorem aggregateWave_norm_le_totalPulseLoad {ι E : Type*} [NormedAddCommGroup E]
    (S : Finset ι) (π : ι → E) :
    ‖aggregateWave S π‖ ≤ totalPulseLoad S π :=
  norm_sum_le S π

/-- **Constructive Wave Alignment Equality (`PW1a`):**
    When all pulses in `S` point along one direction `v` with nonnegative amplitudes `a i ≥ 0`,
    net wave magnitude equals total pulse load with zero cancellation. -/
theorem aligned_pulses_constructive_load_eq {ι E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (S : Finset ι) (a : ι → ℝ) (ha : ∀ i ∈ S, 0 ≤ a i) (v : E) :
    ‖aggregateWave S (fun i => a i • v)‖ = totalPulseLoad S (fun i => a i • v) := by
  unfold aggregateWave totalPulseLoad
  rw [← Finset.sum_smul, norm_smul, Real.norm_of_nonneg (Finset.sum_nonneg ha), Finset.sum_mul]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [norm_smul, Real.norm_of_nonneg (ha i hi)]

/-- **Paralysis vs. Calm Separation (`PW1b`):**
    For any unit vector `v` (`‖v‖ = 1`) and `M > 0`, two opposing pulses `(M • v, (-M) • v)`
    and two calm zero pulses `(0, 0)` produce the exact same zero net wave `0`, yet opposing
    pulses carry strictly larger total load (`2 * M > 0`) and breach any finite load threshold
    `T < 2 * M` while calm stays at `0`. -/
theorem paralysis_vs_calm_same_zero_wave_opposite_load {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (v : E) (hv : ‖v‖ = 1) (M T : ℝ) (hM : 0 < M) (hT : 0 < T) (hbreach : T < 2 * M) :
    let calm : Fin 2 → E := fun _ => 0
    let paral : Fin 2 → E := fun i => if i = 0 then M • v else (-M) • v
    (aggregateWave Finset.univ calm = 0) ∧
    (aggregateWave Finset.univ paral = 0) ∧
    (totalPulseLoad Finset.univ calm = 0) ∧
    (totalPulseLoad Finset.univ paral = 2 * M) ∧
    (totalPulseLoad Finset.univ calm < T) ∧
    (T < totalPulseLoad Finset.univ paral) := by
  intro calm paral
  have hc_w : aggregateWave Finset.univ calm = 0 := by
    simp [aggregateWave, calm]
  have hp_w : aggregateWave Finset.univ paral = 0 := by
    simp [aggregateWave, paral, Fin.sum_univ_two]
  have hc_l : totalPulseLoad Finset.univ calm = 0 := by
    simp [totalPulseLoad, calm]
  have hp_l : totalPulseLoad Finset.univ paral = 2 * M := by
    simp only [totalPulseLoad, paral, Fin.sum_univ_two, ↓reduceIte,
      show (1 : Fin 2) ≠ 0 by decide, norm_smul, hv, mul_one, Real.norm_eq_abs,
      abs_neg, abs_of_pos hM]
    ring
  exact ⟨hc_w, hp_w, hc_l, hp_l, by linarith, by linarith⟩

/-! ## Section 2: Cross-Stream Shared-Budget Contention (`PW2`) -/

/-- Edge affordability under current budget `B` and halt threshold `B_halt`. -/
def budgetAvailableEdge {E : Type*} (cost : E → ℝ) (B B_halt : ℝ) (e : E) : Prop :=
  cost e ≤ B - B_halt

/-- **Shared-Budget Contention Shrinks Reachable Subcomplex (`PW2`):**
    If one pulse stream spends `ΔB > 0` from shared budget `B`, then every edge available after
    spending was available before, and any edge with `B - ΔB - B_halt < cost e ≤ B - B_halt` is
    excised from the reachable subcomplex for all concurrent streams. -/
theorem shared_budget_contention_shrinks_available {E : Type*}
    (cost : E → ℝ) (B ΔB B_halt : ℝ) (hspend : 0 < ΔB) (e : E)
    (hwas : budgetAvailableEdge cost B B_halt e)
    (hdrop : B - ΔB - B_halt < cost e) :
    (∀ e', budgetAvailableEdge cost (B - ΔB) B_halt e' → budgetAvailableEdge cost B B_halt e') ∧
    budgetAvailableEdge cost B B_halt e ∧
    ¬ budgetAvailableEdge cost (B - ΔB) B_halt e := by
  refine ⟨fun e' he' => ?_, hwas, ?_⟩
  · unfold budgetAvailableEdge at he' ⊢; linarith
  · unfold budgetAvailableEdge; linarith

/-! ## Section 3: Joint-vs-Pairwise Stream Coherence Split at `N = 2` vs. `N = 3` (`PW3`) -/

/-- **At `N = 2`, Pairwise Coherence Equals Joint Coherence (`PW3a`):**
    Any single symmetric compatibility witness `(a, b)` for the sole distinct pair `(0, 1)` on
    `Fin 2` yields a globally coherent assignment `s : Fin 2 → α`. -/
theorem two_stream_pairwise_implies_joint {α : Type*}
    (R : Fin 2 → Fin 2 → α → α → Prop)
    (hsym : ∀ i j x y, R i j x y → R j i y x)
    (h01 : ∃ a b, R 0 1 a b) :
    ∃ s : Fin 2 → α, ∀ i j : Fin 2, i ≠ j → R i j (s i) (s j) := by
  rcases h01 with ⟨a, b, hab⟩
  refine ⟨fun i => if i = 0 then a else b, ?_⟩
  intro i j hij
  fin_cases i <;> fin_cases j
  · exact absurd rfl hij
  · simpa using hab
  · simpa using hsym 0 1 a b hab
  · exact absurd rfl hij

/-- **At `N = 3`, Pairwise Coherence Does Not Imply Joint Coherence (`PW3b`):**
    On three streams (`Fin 3`) with binary states (`Bool`) and pairwise distinctness `a ≠ b`,
    every distinct pair `(i, j)` is locally satisfiable, yet NO global assignment `s : Fin 3 → Bool`
    satisfies all three pairs simultaneously. -/
theorem three_stream_pairwise_consistent_globally_frustrated :
    ∃ (R : Fin 3 → Fin 3 → Bool → Bool → Prop),
      (∀ i j : Fin 3, i ≠ j → ∃ a b, R i j a b) ∧
      ¬ ∃ s : Fin 3 → Bool, ∀ i j : Fin 3, i ≠ j → R i j (s i) (s j) := by
  refine ⟨fun _ _ a b => a ≠ b, ?_, ?_⟩
  · intro _ _ _; exact ⟨false, true, Bool.false_ne_true⟩
  · rintro ⟨s, hs⟩
    have h01 : s 0 ≠ s 1 := hs 0 1 (by decide)
    have h12 : s 1 ≠ s 2 := hs 1 2 (by decide)
    have h02 : s 0 ≠ s 2 := hs 0 2 (by decide)
    cases h0 : s 0 <;> cases h1 : s 1 <;> cases h2 : s 2 <;> simp_all

/-! ## Section 4: Weighted Hodge Wave Split & Gauge-Invariant Cycle Holonomy (`PW4`) -/

/-- **Pulse-Ensemble Weighted Hodge Wave Split (`PW4a`):**
    For any finite ensemble `S` of 1-cochain pulses `π i : E → ℝ` on a directed graph `G` with
    positive weights `W`, the coarse-grained aggregate flux wave `ω = ∑ i ∈ S, π i` decomposes
    orthogonally into exact gradient discharge `d0 G φ` plus divergence-free harmonic wave `h`,
    satisfying `energy W ω = energy W (d0 G φ) + energy W h` (credits `hodge_decomposition`). -/
theorem pulse_ensemble_hodge_wave_split {V E ι : Type*}
    [DecidableEq V] [Fintype V] [Fintype E]
    (G : DirGraph V E) (W : E → ℝ) (hW : ∀ e, 0 < W e)
    (S : Finset ι) (π : ι → E → ℝ) :
    let ω : E → ℝ := aggregateWave S π
    ∃ (φ : V → ℝ) (h : E → ℝ),
      ω = d0 G φ + h ∧
      IsHarmonic G W h ∧
      inner1 W (d0 G φ) h = 0 ∧
      energy W ω = energy W (d0 G φ) + energy W h :=
  hodge_decomposition G W hW (aggregateWave S π)

/-- **Potential Gauge Cancellation & Loop Holonomy Invariance (`PW4b`):**
    Under the conservative–dissipative decomposition `C(a, b) = D_diss(a, b) - (Φ a - Φ b)`,
    potential differences telescope identically to `0` around every closed cycle `v : Fin n → ι`,
    so loop cost holonomy equals loop dissipation identically (`∑ C = ∑ D_diss`). -/
theorem cost_potential_telescopes_on_closed_cycle {ι : Type*}
    (n : ℕ) (hn : 0 < n) (v : Fin n → ι)
    (Φ : ι → ℝ) (D_diss C : ι → ι → ℝ)
    (hdec : ∀ a b, C a b = D_diss a b - (Φ a - Φ b)) :
    ∑ k : Fin n, C (v k) (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩) =
    ∑ k : Fin n, D_diss (v k) (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩) := by
  have hrew :
      ∑ k : Fin n, C (v k) (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩) =
      (∑ k : Fin n, D_diss (v k) (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩)) -
      ((∑ k : Fin n, Φ (v k)) -
        ∑ k : Fin n, Φ (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩)) := by
    simp only [hdec, Finset.sum_sub_distrib]
  let σ : Equiv.Perm (Fin n) :=
    { toFun := fun k => ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩
      invFun := fun k => ⟨(k.1 + (n - 1)) % n, Nat.mod_lt _ hn⟩
      left_inv := fun k => by
        ext
        simp only [Nat.mod_add_mod]
        have hk : k.1 < n := k.2
        have h1 : k.1 + 1 + (n - 1) = k.1 + n := by omega
        rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hk]
      right_inv := fun k => by
        ext
        simp only [Nat.mod_add_mod]
        have hk : k.1 < n := k.2
        have h1 : k.1 + (n - 1) + 1 = k.1 + n := by omega
        rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hk] }
  have hperm :
      ∑ k : Fin n, Φ (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩) = ∑ k : Fin n, Φ (v k) :=
    Equiv.sum_comp σ (fun k => Φ (v k))
  rw [hrew, hperm, sub_self, sub_zero]

/-- **Cyclic Budget Bound (`PW4c`):**
    Whenever per-edge dissipation `D_diss` is nonnegative, every closed cycle has nonnegative
    total signed cost `0 ≤ ∑ C` (forbidding self-amplifying negative-cost loops). -/
theorem nonneg_dissipation_implies_cyclic_budget_bound {ι : Type*}
    (n : ℕ) (hn : 0 < n) (v : Fin n → ι)
    (Φ : ι → ℝ) (D_diss C : ι → ι → ℝ)
    (hdec : ∀ a b, C a b = D_diss a b - (Φ a - Φ b))
    (hdiss : ∀ a b, 0 ≤ D_diss a b) :
    0 ≤ ∑ k : Fin n, C (v k) (v ⟨(k.1 + 1) % n, Nat.mod_lt _ hn⟩) := by
  rw [cost_potential_telescopes_on_closed_cycle n hn v Φ D_diss C hdec]
  exact Finset.sum_nonneg fun _ _ => hdiss _ _

end AtlasWhitebox.RDT.PulseWaveGrainDualityAndInterference
