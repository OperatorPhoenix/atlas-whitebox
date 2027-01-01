import Mathlib
import AtlasWhitebox.RDT.PulseWaveGrainDualityAndInterference
import AtlasWhitebox.RDT.RuptureHysteresisScarsAndRecovery

/-!
# Harmonic Resonance Rupture, 4-Way `Δβ = 1` Taxonomy & Internal Observer Back-Action

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization closing the dynamical loop between circulating waves,
structural rupture, and observation cost:

1. **Sub-Threshold Harmonic Resonance Rupture vs. Containment (`HR1`):**
   - For a driven damped circulating mode `E (t + 1) = γ * E t + p` (`E 0 = 0`, `0 ≤ γ < 1`):
     - `resonant_mode_closed_form`: exact geometric accumulation `E n = p * (1 - γ^n) / (1 - γ)`.
     - `subthreshold_resonance_containment`: when `p < (1 - γ) * T_eff`, `∀ n, E n < T_eff`.
     - `subthreshold_resonance_rupture`: when `(1 - γ) * T_eff < p` — even while every single pulse
       is individually strictly sub-threshold (`p < T_eff`) — there exists finite `N` with `T_eff < E N`!
     - `undamped_cycle_ruptures_for_any_positive_pulse`: at zero dissipation (`γ = 1`), any `p > 0`
       breaches any finite threshold `T_eff` in finite steps.
2. **Four-Way `Δβ = 1` Topological Rupture Taxonomy (`HR2`):**
   - Classifies elementary simplex attachment/excision (`Δβ = 1`, crediting
     `SimplexAttachmentBetti.simplex_attachment_spectrum_distance_one`) across `(dim, sign)`:
     - `β₀` integration (1-simplex bridge, `Δχ = -1`, `Δβ₀ = -1`),
     - `β₀` fragmentation (1-simplex excision, `Δχ = +1`, `Δβ₀ = +1`),
     - `β₁` resonator birth (closing a 1-cycle `∂Δ²`, `Δχ = -1`, `Δβ₁ = +1`),
     - `β₁` cycle resolution (filling a 2-simplex `Δ²`, `Δχ = +1`, `Δβ₁ = -1`).
   - `triangle_cycle_birth_and_fill_betti_jump_one`: concrete `Fin 3` complexes certifying exact
     `ℓ¹` Betti spectrum jump `= 1` for both closing `∂Δ²` (resonator birth) and attaching the
     2-simplex `{0, 1, 2}` (constructive cycle resolution).
3. **Internal Observer / Introspection Back-Action (`HR3`):**
   - `external_read_zero_back_action_preserves_available`: an external reader outside budget `B`
     leaves `budgetAvailableEdge cost B B_halt` invariant for every edge.
   - `introspection_back_action_collapse_window`: in the strict window `b_act ≤ B - B_halt < b_check + b_act`,
     an uninspected / externally read system keeps its action affordable, whereas an internal
     self-checking observer paying `b_check > 0` out of the same `B` excises its own action!
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HarmonicResonanceRuptureAndObserverBackAction

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
open AtlasWhitebox.RDT.SimplexAttachmentBetti
open AtlasWhitebox.RDT.PulseWaveGrainDualityAndInterference

/-! ## Section 1: Sub-Threshold Harmonic Resonance Rupture vs. Containment (`HR1`) -/

/-- **Closed Form of Driven Damped Circulating Mode (`HR1a`):**
    For `E 0 = 0`, `E (t + 1) = γ * E t + p`, and `γ ≠ 1`, we have
    `E n = p * (1 - γ ^ n) / (1 - γ)` for all `n : ℕ`. -/
theorem resonant_mode_closed_form (γ p : ℝ) (hγ : γ ≠ 1) (E : ℕ → ℝ)
    (h0 : E 0 = 0) (hstep : ∀ t, E (t + 1) = γ * E t + p) :
    ∀ n : ℕ, E n = p * (1 - γ ^ n) / (1 - γ) := by
  have hden : 1 - γ ≠ 0 := sub_ne_zero.mpr hγ.symm
  intro n
  induction n with
  | zero => simp [h0]
  | succ n ih =>
    rw [hstep n, ih]
    field_simp [hden]
    ring

/-- **Resonance Containment Regime (`HR1b`):**
    When per-pulse drive satisfies `p < (1 - γ) * T_eff` (`0 ≤ γ < 1`, `0 ≤ p`, `0 < T_eff`),
    even an infinite periodic pulse train never reaches `T_eff` (`∀ n, E n < T_eff`). -/
theorem subthreshold_resonance_containment (γ p T : ℝ)
    (hγ0 : 0 ≤ γ) (hγ1 : γ < 1) (hp : 0 ≤ p) (_hT : 0 < T)
    (hsafe : p < (1 - γ) * T) (E : ℕ → ℝ) (h0 : E 0 = 0)
    (hstep : ∀ t, E (t + 1) = γ * E t + p) :
    ∀ n : ℕ, E n < T := by
  intro n
  rw [resonant_mode_closed_form γ p (ne_of_lt hγ1) E h0 hstep n]
  have hden : 0 < 1 - γ := by linarith
  rw [div_lt_iff₀ hden]
  have hpow : 0 ≤ γ ^ n := pow_nonneg hγ0 n
  have hmul : p * (1 - γ ^ n) ≤ p := by nlinarith
  linarith

/-- **Sub-Threshold Harmonic Resonance Rupture (`HR1c`):**
    When `(1 - γ) * T_eff < p` (`0 < γ < 1`, `0 < p`, `0 < T_eff`) — even while every single pulse
    is individually strictly safe (`p < T_eff`) — finite periodic pumping drives the circulating
    mode strictly past `T_eff` (`∃ N, T_eff < E N`). -/
theorem subthreshold_resonance_rupture (γ p T : ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ < 1) (hp : 0 < p) (_hT : 0 < T)
    (_hsub : p < T) (hres : (1 - γ) * T < p) (E : ℕ → ℝ) (h0 : E 0 = 0)
    (hstep : ∀ t, E (t + 1) = γ * E t + p) :
    ∃ N : ℕ, T < E N := by
  have hden : 0 < 1 - γ := by linarith
  set ε : ℝ := (p - (1 - γ) * T) / p with hε_def
  have hε : 0 < ε := div_pos (by linarith) hp
  have hlim : Filter.Tendsto (fun n : ℕ => γ ^ n) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hγ0.le hγ1
  obtain ⟨N, hN⟩ := (Metric.tendsto_atTop.mp hlim) ε hε
  refine ⟨N, ?_⟩
  rw [resonant_mode_closed_form γ p (ne_of_lt hγ1) E h0 hstep N, lt_div_iff₀ hden]
  have hdist := hN N le_rfl
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (pow_nonneg hγ0.le N)] at hdist
  have hmul : p * γ ^ N < p - (1 - γ) * T := by
    have h1 := mul_lt_mul_of_pos_left hdist hp
    rw [hε_def, mul_div_cancel₀ _ (ne_of_gt hp)] at h1
    exact h1
  linarith

/-- **Undamped Cycle Ruptures Under Any Positive Pulse (`HR1d`):**
    At zero dissipation (`γ = 1`), any positive periodic pulse `p > 0` breaches any finite
    threshold `T` in finitely many cycles. -/
theorem undamped_cycle_ruptures_for_any_positive_pulse (p T : ℝ) (hp : 0 < p)
    (E : ℕ → ℝ) (h0 : E 0 = 0) (hstep : ∀ t, E (t + 1) = E t + p) :
    ∃ N : ℕ, T < E N := by
  have hlin : ∀ n : ℕ, E n = (n : ℝ) * p := by
    intro n
    induction n with
    | zero => simp [h0]
    | succ n ih => rw [hstep n, ih]; push_cast; ring
  obtain ⟨N, hN⟩ := exists_nat_gt (T / p)
  refine ⟨N, ?_⟩
  rw [hlin N]
  exact (div_lt_iff₀ hp).mp hN

/-! ## Section 2: Four-Way `Δβ = 1` Topological Rupture Taxonomy (`HR2`) -/

/-- The four elementary `Δβ = 1` topological transition classes across `(β₀, β₁)`. -/
inductive FourWayBettiTransition where
  | beta0BridgeIntegration
  | beta0ExcisionFragmentation
  | beta1CycleResonatorBirth
  | beta1SimplexFillResolution
  deriving DecidableEq, Repr

/-- Euler characteristic `χ = V - E + F` of a 2-dimensional simplicial complex. -/
def eulerChar2 (V E F : ℤ) : ℤ := V - E + F

/-- **Four-Way Euler–Betti Transition Signatures (`HR2a`):**
    Separates all four elementary transitions across `(V, E, F) ↦ χ = β₀ - β₁`:
    - `β₀` bridge integration: `(2,0,0) → (2,1,0)`, `χ: 2 → 1` (`Δβ₀ = -1`);
    - `β₀` excision fragmentation: `(2,1,0) → (2,0,0)`, `χ: 1 → 2` (`Δβ₀ = +1`);
    - `β₁` resonator birth (closing `∂Δ²`): `(3,2,0) → (3,3,0)`, `χ: 1 → 0` (`Δβ₁ = +1`);
    - `β₁` cycle resolution (filling `Δ²`): `(3,3,0) → (3,3,1)`, `χ: 0 → 1` (`Δβ₁ = -1`). -/
theorem four_way_euler_betti_signatures :
    (eulerChar2 2 0 0 = 2 ∧ eulerChar2 2 1 0 = 1) ∧
    (eulerChar2 3 2 0 = 1 ∧ eulerChar2 3 3 0 = 0) ∧
    (eulerChar2 3 3 0 = 0 ∧ eulerChar2 3 3 1 = 1) := by
  unfold eulerChar2
  norm_num

/-- **Concrete `Fin 3` Resonator Birth & 2-Simplex Cycle Resolution `Δβ = 1` Certificate (`HR2b`):**
    On `Fin 3`:
    - Attaching the closing edge `{0, 2}` to the open 3-path `K_path` (`∂Δ²` resonator birth)
      shifts the ℓ¹ simplicial Betti spectrum by exact `1`;
    - Attaching the 2-simplex `{0, 1, 2}` to `∂Δ²` (constructive cycle resolution) shifts the ℓ¹
      simplicial Betti spectrum by exact `1` (both crediting `simplex_attachment_spectrum_distance_one`). -/
theorem triangle_cycle_birth_and_fill_betti_jump_one :
    let K_path : Finset (Finset (Fin 3)) := {{0}, {1}, {2}, {0, 1}, {1, 2}}
    let K_cyc  : Finset (Finset (Fin 3)) := insert ({0, 2} : Finset (Fin 3)) K_path
    let K_fill : Finset (Finset (Fin 3)) := insert ({0, 1, 2} : Finset (Fin 3)) K_cyc
    ∃ (hP : IsSimplicialComplex K_path) (hC : IsSimplicialComplex K_cyc)
      (hF : IsSimplicialComplex K_fill),
      (∑ q ∈ Finset.range 3,
        Nat.dist (simplicialBetti K_path hP q) (simplicialBetti K_cyc hC q)) = 1 ∧
      (∑ q ∈ Finset.range 3,
        Nat.dist (simplicialBetti K_cyc hC q) (simplicialBetti K_fill hF q)) = 1 := by
  intro K_path K_cyc K_fill
  have hP : IsSimplicialComplex K_path := ⟨by decide, by decide⟩
  have hC : IsSimplicialComplex K_cyc := ⟨by decide, by decide⟩
  have hF : IsSimplicialComplex K_fill := ⟨by decide, by decide⟩
  have h1 := simplex_attachment_spectrum_distance_one ({0, 2} : Finset (Fin 3)) 0 hP hC
    (by decide) (by decide)
  have h2 := simplex_attachment_spectrum_distance_one ({0, 1, 2} : Finset (Fin 3)) 1 hC hF
    (by decide) (by decide)
  exact ⟨hP, hC, hF, by simpa using h1, by simpa using h2⟩

/-! ## Section 3: Internal Observer / Introspection Back-Action (`HR3`) -/

/-- **External Zero-Back-Action Observation Preserves Reachable Subcomplex (`HR3a`):**
    Reading the system from outside its budget (`ΔB = 0`) leaves `budgetAvailableEdge` identically
    unchanged on every edge. -/
theorem external_read_zero_back_action_preserves_available {E : Type*}
    (cost : E → ℝ) (B B_halt : ℝ) (e : E) :
    budgetAvailableEdge cost (B - 0) B_halt e ↔ budgetAvailableEdge cost B B_halt e := by
  simp [budgetAvailableEdge]

/-- **Internal Introspection Back-Action Collapse Window (`HR3b`):**
    Whenever `0 < b_check` and `cost e_act ≤ B - B_halt < b_check + cost e_act`, an uninspected
    (or externally read) system keeps `e_act` accessible, whereas paying `b_check` for internal
    self-verification excises `e_act` from `K_avail(B - b_check)`! -/
theorem introspection_back_action_collapse_window {E : Type*}
    (cost : E → ℝ) (B B_halt b_check : ℝ) (e_act : E)
    (_hchk : 0 < b_check)
    (hcan : budgetAvailableEdge cost B B_halt e_act)
    (hcoll : B - B_halt < b_check + cost e_act) :
    budgetAvailableEdge cost B B_halt e_act ∧
    ¬ budgetAvailableEdge cost (B - b_check) B_halt e_act := by
  refine ⟨hcan, ?_⟩
  unfold budgetAvailableEdge
  linarith

end AtlasWhitebox.RDT.HarmonicResonanceRuptureAndObserverBackAction
